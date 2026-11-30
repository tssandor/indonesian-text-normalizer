"""Step 3a: Stream clean permissive Indonesian & English sentences from FineWeb-2 / FineWeb-Edu.

Sources (100% ODC-By 1.0):
  - HuggingFaceFW/fineweb-2 (config='ind_Latn', split='train'): clean Indonesian sentences
  - HuggingFaceFW/fineweb-edu (config='sample-10BT', split='train'): clean English sentences
    for pure-English identity twins (<1.0% false-edit rate on English).

Outputs:
  - data/fineweb_id_clean.jsonl (~40,000 clean Indonesian sentences with domain hash)
  - data/fineweb_en_clean.jsonl (~4,000 clean English sentences with domain hash)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# High-frequency Indonesian function words to ensure genuine Indonesian prose
ID_MARKER_WORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "pada", "dalam", "ini",
    "itu", "tidak", "bisa", "dapat", "akan", "sudah", "telah", "juga", "atau",
    "karena", "sebagai", "adalah", "tersebut", "oleh", "kami", "kita", "saya",
    "anda", "mereka", "lebih", "sangat", "hanya", "masih", "belum", "jika",
    "apabila", "namun", "tetapi", "seperti", "harus", "saat", "ketika", "tahun",
    "hari", "orang", "waktu", "rumah", "kerja", "baru", "besar", "kecil",
}

EN_MARKER_WORDS = {
    "the", "and", "to", "of", "in", "that", "for", "with", "on", "is", "are",
    "was", "were", "this", "from", "have", "has", "will", "would", "can", "you",
    "they", "their", "about", "which", "when", "there", "been", "more", "some",
}

# Patterns indicating messy/already-informal/web-junk lines to reject from clean pool
JUNK_RE = re.compile(
    r"(https?://|www\.|@|#|copyright|all rights reserved|klik disini|klik di sini|"
    r"baca juga|lihat juga|share to|subscribe|cookie|privacy policy|login|register|"
    r"\b(?:yg|gk|ga|gak|tdk|bgt|udh|blm|krn|dgn|utk|bsk|skrg|kmrn|gmn|wkwk|hehe)\b|"
    r"[|{}<>\[\]~`^*_=]{2,})",
    re.IGNORECASE,
)

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“'])")
WORD_RE = re.compile(r"[A-Za-z]+")


def clean_sentence(sent: str) -> str:
    sent = unicodedata.normalize("NFC", sent)
    sent = sent.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    sent = re.sub(r"\s+", " ", sent).strip()
    return sent


def domain_of(url: str) -> str:
    if not url:
        return "unknown"
    try:
        host = urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return "unknown"


def is_clean_indonesian(sent: str) -> bool:
    if not (28 <= len(sent) <= 210):
        return False
    if JUNK_RE.search(sent):
        return False
    # Reject non-Latin scripts, weird control chars, excessive digits or uppercase
    if any(ord(c) > 0x024F and c not in "–—…•" for c in sent):
        return False
    letters = [c for c in sent if c.isalpha()]
    if len(letters) < 20:
        return False
    upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
    if upper_ratio > 0.25:
        return False
    digit_ratio = sum(1 for c in sent if c.isdigit()) / len(sent)
    if digit_ratio > 0.12:
        return False
    words = [w.lower() for w in WORD_RE.findall(sent)]
    if not (6 <= len(words) <= 34):
        return False
    id_hits = sum(1 for w in words if w in ID_MARKER_WORDS)
    en_hits = sum(1 for w in words if w in EN_MARKER_WORDS)
    if id_hits < 2 or id_hits / len(words) < 0.14:
        return False
    if en_hits > id_hits:
        return False
    # Prefer proper sentence start and clean ending
    if not (sent[0].isupper() and sent[-1] in ".!?"):
        return False
    # Reject lines with unmatched quotes/parens
    if sent.count('"') % 2 != 0 or sent.count("(") != sent.count(")"):
        return False
    return True


def is_clean_english(sent: str) -> bool:
    if not (25 <= len(sent) <= 200):
        return False
    if JUNK_RE.search(sent):
        return False
    if any(ord(c) > 0x007F and c not in "–—’‘“”…" for c in sent):
        return False
    words = [w.lower() for w in WORD_RE.findall(sent)]
    if not (6 <= len(words) <= 32):
        return False
    en_hits = sum(1 for w in words if w in EN_MARKER_WORDS)
    if en_hits < 2 or en_hits / len(words) < 0.15:
        return False
    if not (sent[0].isupper() and sent[-1] in ".!?"):
        return False
    if sent.count('"') % 2 != 0 or sent.count("(") != sent.count(")"):
        return False
    return True


def load_eval_blocked_hashes() -> set[str]:
    blocked: set[str] = set()
    eval_dir = DATA_DIR / "eval"
    if not eval_dir.exists():
        return blocked
    for p in eval_dir.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for key in ("source", "target"):
                val = re.sub(r"\s+", " ", (r.get(key) or "").strip().lower())
                if val:
                    blocked.add(hashlib.sha1(val.encode("utf-8")).hexdigest())
    return blocked


def harvest_stream(
    dataset_name: str,
    config_name: str,
    target_count: int,
    out_path: Path,
    validator,
    lang: str,
    max_per_doc: int = 3,
    max_per_domain: int = 60,
    skip_docs: int = 0,
    extra_blocked_path: Path | None = None,
) -> int:
    from datasets import load_dataset

    blocked = load_eval_blocked_hashes()
    if extra_blocked_path and extra_blocked_path.exists():
        for line in extra_blocked_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            val = re.sub(r"\s+", " ", (r.get("text") or "").strip().lower())
            if val:
                blocked.add(hashlib.sha1(val.encode("utf-8")).hexdigest())
    seen_hashes: set[str] = set(blocked)
    domain_counts: dict[str, int] = {}

    ds = load_dataset(dataset_name, name=config_name, split="train", streaming=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    docs_seen = 0

    with out_path.open("w", encoding="utf-8") as f:
        for doc in ds:
            docs_seen += 1
            if docs_seen <= skip_docs:
                continue
            dom = domain_of(doc.get("url", ""))
            if domain_counts.get(dom, 0) >= max_per_domain:
                continue
            text = doc.get("text", "")
            if not text:
                continue
            taken_doc = 0
            for para in text.splitlines():
                para = para.strip()
                if len(para) < 30:
                    continue
                for raw_sent in SENT_SPLIT_RE.split(para):
                    sent = clean_sentence(raw_sent)
                    if not validator(sent):
                        continue
                    h = hashlib.sha1(sent.lower().encode("utf-8")).hexdigest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    rec = {
                        "id": f"fw_{lang}_{kept:06d}",
                        "text": sent,
                        "domain": dom,
                        "url": doc.get("url", ""),
                        "doc_id": doc.get("id", ""),
                        "lang": lang,
                        "dataset": f"{dataset_name}:{config_name}",
                        # ODC-By 1.0 covers the FineWeb database compilation (subject to Common Crawl
                        # Terms of Use and underlying content rights per ODC-By §2.4).
                        "database_license": "ODC-By-1.0",
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
                    taken_doc += 1
                    domain_counts[dom] = domain_counts.get(dom, 0) + 1
                    if taken_doc >= max_per_doc or kept >= target_count:
                        break
                if taken_doc >= max_per_doc or kept >= target_count:
                    break
            if docs_seen % 5000 == 0:
                print(f"[{lang}] docs={docs_seen} kept={kept}/{target_count} unique_domains={len(domain_counts)}")
            if kept >= target_count:
                break

    print(f"[{lang}] DONE: docs={docs_seen} kept={kept} unique_domains={len(domain_counts)} -> {out_path}")
    return kept


def main() -> None:
    import os

    p = argparse.ArgumentParser()
    p.add_argument("--id-count", type=int, default=40000)
    p.add_argument("--en-count", type=int, default=4000)
    p.add_argument("--skip-en", action="store_true")
    p.add_argument("--skip-docs", type=int, default=0)
    p.add_argument("--id-out", type=Path, default=DATA_DIR / "fineweb_id_clean.jsonl")
    p.add_argument("--exclude-jsonl", type=Path, default=None)
    args = p.parse_args()

    harvest_stream(
        "HuggingFaceFW/fineweb-2",
        "ind_Latn",
        args.id_count,
        args.id_out,
        is_clean_indonesian,
        lang="id",
        skip_docs=args.skip_docs,
        extra_blocked_path=args.exclude_jsonl,
    )
    if not args.skip_en and args.en_count > 0:
        harvest_stream(
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            args.en_count,
            DATA_DIR / "fineweb_en_clean.jsonl",
            is_clean_english,
            lang="en",
            max_per_doc=2,
            max_per_domain=30,
        )
    # datasets streaming aiohttp connector can linger at interpreter teardown after files are flushed
    os._exit(0)


if __name__ == "__main__":
    main()

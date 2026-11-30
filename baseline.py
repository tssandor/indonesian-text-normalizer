"""Step 2: Deterministic Regex + MIT IndoCollex / STIF-train Unigram Normalizer Baseline.

Builds a transparent, fast deterministic baseline strictly from MIT-licensed seeds:
  - haryoa/indo-collex (MIT): dict.tsv + full.csv
  - haryoa/stif-indonesia train split (MIT): unigram alignment frequencies

Applies:
  1. Protected span masking (URLs, emails, @handles, order IDs, Rp prices, phone numbers, numbers)
  2. Indonesian `2`-reduplication expansion (`org2` -> `orang-orang`, `hati2` -> `hati-hati`, `bisa2nya` -> `bisa-bisanya`)
  3. Elongation collapse (`makasiiihh` -> `makasih`, `bgttt` -> `bgt`)
  4. Most-frequent unigram lexical lookup learned from MIT IndoCollex + STIF-train
     (with mode-aware filter: `<norm>` keeps casual pronouns/tone like `gue/aku/banget/lagi/sama`,
      while `<formal>` applies full STIF-style formalization).

Evaluates on all 4 frozen eval slices and writes `runs/baseline_results.json`.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from metrics import evaluate_predictions, extract_entities

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
EVAL_DIR = ROOT / "data" / "eval"

# Casual words intentionally preserved in <norm> mode (only formalized in <formal>)
CASUAL_KEEP_IN_NORM = {
    "gw", "gue", "gua", "aku", "ak", "aq", "lu", "lo", "elu", "elo",
    "banget", "bgt", "lagi", "lg", "sama", "sm", "udah", "udh", "dah",
    "gimana", "gmn", "kayak", "kyk", "gitu", "gt", "gini", "nih", "sih",
    "dong", "deh", "kok", "yuk", "ya", "yaa", "kak", "mas", "mbak", "bro",
    "bang", "sis", "wkwk", "haha", "hehe", "nggak", "enggak", "gak", "ga",
    "buat", "cuma", "doang", "aja", "ajah", "emang", "emg", "bikin", "bilang",
    "kasih", "tau", "tahu", "kerjaan", "temen", "bales", "mampir", "nyampe",
}

# Casual expansions specifically for <norm> (expand consonant shorthand to clean casual word)
NORM_CASUAL_OVERRIDES = {
    "gw": "gue",
    "gua": "gue",
    "gwe": "gue",
    "lo": "lu",
    "elo": "lu",
    "bgt": "banget",
    "bgtt": "banget",
    "lg": "lagi",
    "sm": "sama",
    "udh": "udah",
    "sdh": "sudah",
    "blm": "belum",
    "gmn": "gimana",
    "gmna": "gimana",
    "kyk": "kayak",
    "gt": "gitu",
    "emg": "emang",
    "mgkn": "mungkin",
    "mngkn": "mungkin",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "tdk": "tidak",
    "gatau": "tidak tahu",
    "gabisa": "tidak bisa",
    "gbs": "tidak bisa",
    "bs": "bisa",
    "bsk": "besok",
    "krn": "karena",
    "karna": "karena",
    "dtg": "datang",
    "org": "orang",
    "tmn": "teman",
    "tlg": "tolong",
    "skrg": "sekarang",
    "kmrn": "kemarin",
    "kpn": "kapan",
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "jd": "jadi",
    "jg": "juga",
    "tp": "tapi",
    "tpi": "tapi",
    "kl": "kalau",
    "klo": "kalau",
    "klu": "kalau",
    "sy": "saya",
    "d": "di",
    "k": "ke",
    "dr": "dari",
    "bkn": "bukan",
    "blg": "bilang",
    "msh": "masih",
    "aja": "aja",
    "aj": "aja",
    "yaa": "ya",
    "makasih": "makasih",
    "mksh": "makasih",
    "thx": "terima kasih",
    "thanks": "thanks",
    "otw": "otw",
    "dirumah": "di rumah",
    "dikantor": "di kantor",
    "dijalan": "di jalan",
    "disini": "di sini",
    "disana": "di sana",
}

# Common words that MUST NEVER be overwritten by noisy unigram mappings
STOP_DO_NOT_REWRITE = {
    "di", "ke", "dari", "yang", "dan", "atau", "untuk", "dengan", "pada", "dalam",
    "ini", "itu", "ada", "tidak", "bisa", "akan", "sudah", "belum", "juga", "saya",
    "kami", "kita", "anda", "mereka", "dia", "ibu", "bapak", "pak", "bu", "hari",
    "jam", "tahun", "bulan", "minggu", "pagi", "siang", "sore", "malam", "rumah",
    "kantor", "jalan", "mobil", "motor", "paket", "order", "nomor", "nama", "alamat",
    "transfer", "bayar", "harga", "total", "terima", "kasih", "mohon", "maaf", "tolong",
    "selamat", "halo", "hai", "ya", "ok", "oke", "baik", "siap", "lebih", "kurang",
    "sangat", "sedang", "karena", "tetapi", "namun", "jika", "kalau", "seperti",
    # Common English words that collide with Indo abbreviations
    "the", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and",
    "or", "not", "no", "yes", "it", "be", "we", "you", "my", "our", "your", "this",
    "that", "with", "from", "have", "has", "had", "do", "does", "did", "can", "will",
    "just", "so", "but", "if", "as", "by", "an", "a", "all", "one", "get", "go",
    "see", "time", "meeting", "deadline", "stuck", "traffic", "literally", "update",
    "report", "team", "client", "project", "budget", "review", "confirm", "schedule",
    "please", "sorry", "thanks", "thank", "send", "sent", "check", "call", "email",
    "link", "file", "invoice", "payment", "delivery", "order", "ready", "stock",
    "min", "max", "pm", "am", "id", "rp", "wib", "wita", "wit", "bca", "bri", "bni",
}

_PROTECTED_RE = re.compile(
    r"(https?://[^\s<>\"']+|www\.[^\s<>\"']+"
    r"|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|(?<!\w)@[A-Za-z0-9_.-]{2,}"
    r"|\b(?:INV|ORD|TRX|RESI|AWB|JNE|JNT|SPX|TKP|SHP)[-/#: ]?[A-Z0-9]{4,}\b"
    r"|#[A-Z0-9-]{4,}\b"
    r"|(?<!\d)(?:\+62|62|08)[\d-]{8,14}\d(?!\d)"
    r"|\bRp\.?\s*\d+(?:[.,]\d+)*(?:\s*(?:rb|ribu|jt|juta|k))?\b"
    r"|xxx[a-z]+xxx)",
    re.IGNORECASE,
)

_REDUPL_RE = re.compile(r"\b([a-zA-Z]{2,})2([a-zA-Z]{0,5})\b")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def detokenize_moses(text: str) -> str:
    """Clean Moses-style spacing around punctuation (e.g., STIF-Indonesia raw text)."""
    s = re.sub(r"\s+([.,!?;:])", r"\1", text)
    s = re.sub(r"([A-Za-z])\s*-\s*([A-Za-z])", r"\1-\2", s)
    s = re.sub(r'"\s+([^"]+?)\s+"', r'"\1"', s)
    s = re.sub(r"\(\s+([^)]+?)\s+\)", r"(\1)", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def collapse_elongation(word: str) -> str:
    """Collapse repeated letters >=3 (e.g. makasiiihhh -> makasih, bgttt -> bgt)."""
    # Keep 1 copy when a character repeats >=3 times; preserve valid doubles like 'saat', 'maaf'
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1", word)


def collapse_double_tail(word: str) -> str:
    """For words still unknown after >=3 collapse, also try collapsing 2+ repeats."""
    return re.sub(r"([a-zA-Z])\1+", r"\1", word)


def _match_case(src: str, dst: str) -> str:
    if src.isupper() and len(src) > 1:
        return dst.upper()
    if src and src[0].isupper():
        return dst[0].upper() + dst[1:]
    return dst


class DeterministicNormalizer:
    """MIT-seed deterministic dictionary + regex Indonesian normalizer."""

    def __init__(self, formal_map: dict[str, str], norm_map: dict[str, str]):
        self.formal_map = formal_map
        self.norm_map = norm_map

    @classmethod
    def from_mit_seeds(
        cls,
        indocollex_path: Path = DATA_DIR / "indocollex_mappings.json",
        stif_train_path: Path = DATA_DIR / "stif_train.jsonl",
    ) -> "DeterministicNormalizer":
        ic = json.loads(indocollex_path.read_text(encoding="utf-8"))

        # 1. Learn empirical unigram alignment frequencies from STIF-Indonesia train (MIT)
        stif_counts: dict[str, Counter[str]] = defaultdict(Counter)
        stif_identity_counts: Counter[str] = Counter()
        with stif_train_path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                src_toks = rec["source"].lower().split()
                tgt_toks = rec["target"].lower().split()
                sm = SequenceMatcher(None, src_toks, tgt_toks, autojunk=False)
                for tag, i1, i2, j1, j2 in sm.get_opcodes():
                    if tag == "equal":
                        for w in src_toks[i1:i2]:
                            stif_identity_counts[w] += 1
                    elif tag == "replace" and (i2 - i1) == 1 and (j2 - j1) in (1, 2):
                        sw = src_toks[i1]
                        tw = " ".join(tgt_toks[j1:j2])
                        if sw.isalpha() and not sw.startswith("xxx"):
                            stif_counts[sw][tw] += 1

        # Build formal_map: start with IndoCollex morph + dict, then let frequent STIF-train counts break ties
        formal_map: dict[str, str] = {}

        for inf_w, targets in ic["inf_to_for_morph_resolved"].items():
            if not targets or inf_w in STOP_DO_NOT_REWRITE or not inf_w.isalpha():
                continue
            formal_map[inf_w] = targets[0]

        for inf_w, targets in ic["inf_to_for_dict"].items():
            if not targets or inf_w in STOP_DO_NOT_REWRITE:
                continue
            # Skip numeric-unit dictionary entries like 100k -> 100 ribu to preserve numeric fidelity
            if any(ch.isdigit() for ch in inf_w):
                continue
            if inf_w.isalpha():
                formal_map[inf_w] = targets[0]

        # Override/augment with STIF-train aligned unigrams when observed >= 2 times and more often changed than kept
        for sw, counter in stif_counts.items():
            if sw in STOP_DO_NOT_REWRITE:
                continue
            top_tgt, top_cnt = counter.most_common(1)[0]
            if top_cnt >= 2 and top_cnt > stif_identity_counts[sw]:
                formal_map[sw] = top_tgt

        # Common STIF-train abbreviations explicitly observed
        for k, v in {
            "yg": "yang", "gk": "tidak", "ga": "tidak", "gak": "tidak", "tdk": "tidak",
            "bs": "bisa", "bsk": "besok", "krn": "karena", "karna": "karena", "dgn": "dengan",
            "utk": "untuk", "udh": "sudah", "sdh": "sudah", "blm": "belum", "bgt": "sangat",
            "lg": "sedang", "sm": "sama", "jd": "jadi", "jg": "juga", "tp": "tetapi",
            "tpi": "tetapi", "kl": "kalau", "klo": "kalau", "sy": "saya", "gw": "saya",
            "gua": "saya", "gue": "saya", "aku": "saya", "lu": "anda", "lo": "anda",
            "org": "orang", "tmn": "teman", "tlg": "tolong", "skrg": "sekarang",
            "kmrn": "kemarin", "dtg": "datang", "bkn": "bukan", "blg": "bilang",
            "gatau": "tidak tahu", "gabisa": "tidak bisa", "gbs": "tidak bisa",
            "msh": "masih", "dr": "dari", "d": "di", "k": "ke", "gmn": "bagaimana",
            "gmna": "bagaimana", "gimana": "bagaimana", "knp": "kenapa", "kpn": "kapan",
            "bnyak": "banyak", "byk": "banyak", "dpt": "dapat", "brg": "barang",
            "tgl": "tanggal", "mkn": "makan", "kt": "kita", "hr": "hari", "km": "kamu",
            "slm": "salam", "bnt": "bantu", "ms": "masih", "bg": "bang",
            "dirumah": "di rumah", "dikantor": "di kantor", "dijalan": "di jalan",
            "disini": "di sini", "disana": "di sana",
        }.items():
            formal_map.setdefault(k, v)

        # Build norm_map: expand shorthand/typos, keep casual tone
        norm_map: dict[str, str] = {}
        for k, v in formal_map.items():
            if k in CASUAL_KEEP_IN_NORM:
                continue
            norm_map[k] = v
        norm_map.update(NORM_CASUAL_OVERRIDES)

        return cls(formal_map=formal_map, norm_map=norm_map)

    def _lookup(self, word: str, mode: str) -> str:
        table = self.formal_map if mode == "formal" else self.norm_map
        low = word.lower()
        if low in STOP_DO_NOT_REWRITE:
            return word

        # Handle laughter elongations (wkwkwkwk -> wkwk)
        if re.fullmatch(r"(?:wk){2,}w?", low):
            return "" if mode == "formal" else _match_case(word, "wkwk")
        if re.fullmatch(r"(?:ha){3,}h?", low):
            return "" if mode == "formal" else _match_case(word, "haha")

        if low in table:
            return _match_case(word, table[low])

        # Try elongation collapse (e.g. bgttt -> bgt -> sangat/banget, makasiiih -> makasih)
        c1 = collapse_elongation(low)
        if c1 != low:
            if c1 in table:
                return _match_case(word, table[c1])
            return _match_case(word, c1)

        c2 = collapse_double_tail(low)
        if c2 != low and c2 in table and len(low) >= 4:
            return _match_case(word, table[c2])

        return word

    def normalize(self, text: str, mode: str = "formal") -> str:
        if mode not in ("norm", "formal"):
            raise ValueError(f"Unknown mode: {mode}")

        # 1. Mask protected entities so URLs, emails, prices, order IDs, phones stay 100% untouched
        placeholders: list[str] = []

        def _mask(match: re.Match[str]) -> str:
            idx = len(placeholders)
            placeholders.append(match.group(0))
            return f"__ENT{idx}__"

        masked = _PROTECTED_RE.sub(_mask, text)

        # 2. Expand Indonesian `2`-reduplications (org2 -> orang-orang, hati2 -> hati-hati)
        def _expand_redupl(match: re.Match[str]) -> str:
            stem = match.group(1)
            suffix = match.group(2)
            # Do not expand pure measurement/code tokens like m2, cm2, b2b, h2o
            if len(stem) <= 2 and stem.lower() not in {"jg", "lg", "dr", "sm", "jd", "tp"}:
                return match.group(0)
            expanded_stem = self._lookup(stem, mode)
            if not expanded_stem:
                expanded_stem = stem
            # Multi-word expansion shouldn't hyphen-join awkwardly
            if " " in expanded_stem:
                return f"{expanded_stem} {expanded_stem}{suffix}"
            return f"{expanded_stem}-{expanded_stem.lower()}{suffix}"

        masked = _REDUPL_RE.sub(_expand_redupl, masked)

        # 3. Token-by-token dictionary + elongation normalization
        def _replace_word(match: re.Match[str]) -> str:
            tok = match.group(0)
            if tok.startswith("__ENT") and tok.endswith("__"):
                return tok
            if any(ch.isdigit() for ch in tok):
                return tok
            return self._lookup(tok, mode)

        # Protect placeholders explicitly when replacing word tokens
        parts = re.split(r"(__ENT\d+__)", masked)
        rebuilt: list[str] = []
        for part in parts:
            if re.fullmatch(r"__ENT\d+__", part):
                rebuilt.append(part)
            else:
                rebuilt.append(_WORD_TOKEN_RE.sub(_replace_word, part))
        out = "".join(rebuilt)

        # 4. Restore protected entities verbatim
        for idx, original in enumerate(placeholders):
            out = out.replace(f"__ENT{idx}__", original)

        out = re.sub(r" {2,}", " ", out).strip()
        return out


_CACHED_BASELINE: DeterministicNormalizer | None = None


def run_baseline_on_rows(rows: list[dict], *, mode_override: str | None = None) -> list[str]:
    global _CACHED_BASELINE
    if _CACHED_BASELINE is None:
        _CACHED_BASELINE = DeterministicNormalizer.from_mit_seeds()
    return [_CACHED_BASELINE.normalize(r["source"], mode=mode_override or r["mode"]) for r in rows]


def eval_slice(norm: DeterministicNormalizer, path: Path, *, mode_override: str | None = None, detok_stif: bool = False) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    preds = [norm.normalize(r["source"], mode=mode_override or r["mode"]) for r in rows]
    res = evaluate_predictions(rows, preds)
    if detok_stif:
        detok_rows = [{**r, "target": detokenize_moses(r["target"])} for r in rows]
        detok_preds = [detokenize_moses(p) for p in preds]
        res["detokenized"] = evaluate_predictions(detok_rows, detok_preds)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "baseline_results.json")
    args = p.parse_args()

    norm = DeterministicNormalizer.from_mit_seeds()
    print(f"Loaded deterministic baseline: formal_map={len(norm.formal_map)} entries, norm_map={len(norm.norm_map)} entries")

    results: dict = {
        "baseline": "deterministic_regex_mit_indocollex_stif_unigram",
        "eval_dir": str(args.eval_dir),
        "formal_map_size": len(norm.formal_map),
        "norm_map_size": len(norm.norm_map),
        "slices": {},
    }

    for sp in sorted(args.eval_dir.glob("*.jsonl")):
        sname = sp.stem
        if sname == "test_stif_real":
            results["slices"][sname] = eval_slice(norm, sp, mode_override="formal", detok_stif=True)
            continue
        all_rows = [json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()]
        all_preds = [norm.normalize(r["source"], mode=r["mode"]) for r in all_rows]
        slice_res = {"overall": evaluate_predictions(all_rows, all_preds)}
        for m in ("norm", "formal"):
            sub_r = [r for r in all_rows if r["mode"] == m]
            if sub_r:
                sub_p = [norm.normalize(r["source"], mode=m) for r in sub_r]
                slice_res[m] = evaluate_predictions(sub_r, sub_p)
        results["slices"][sname] = slice_res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

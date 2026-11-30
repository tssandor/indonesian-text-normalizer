"""Step 1: Pull and verify MIT-licensed seed datasets (STIF-Indonesia & IndoCollex).

Downloads directly from the original MIT GitHub repositories:
  - https://github.com/haryoa/stif-indonesia (MIT)
  - https://github.com/haryoa/indo-collex (MIT)

Immediately freezes STIF-Indonesia `test` (363 pairs) as read-only eval at
`data/eval/test_stif_real.jsonl` with a recorded SHA-256 manifest.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import stat
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data"
EVAL_DIR = ROOT / "data" / "eval"

STIF_BASE = "https://raw.githubusercontent.com/haryoa/stif-indonesia/main"
COLLEX_BASE = "https://raw.githubusercontent.com/haryoa/indo-collex/main"

STIF_FILES = {
    "LICENSE": f"{STIF_BASE}/LICENSE",
    "train.inf": f"{STIF_BASE}/data/labelled/train.inf",
    "train.for": f"{STIF_BASE}/data/labelled/train.for",
    "dev.inf": f"{STIF_BASE}/data/labelled/dev.inf",
    "dev.for": f"{STIF_BASE}/data/labelled/dev.for",
    "test.inf": f"{STIF_BASE}/data/labelled/test.inf",
    "test.for": f"{STIF_BASE}/data/labelled/test.for",
}

COLLEX_FILES = {
    "LICENSE": f"{COLLEX_BASE}/LICENSE",
    "full.csv": f"{COLLEX_BASE}/data/full.csv",
    "dict.tsv": f"{COLLEX_BASE}/dict/inforformal-formal-Indonesian-dictionary.tsv",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "MerahModels-IndonesianTextNorm/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)


def read_lines(path: Path) -> list[str]:
    return [line.rstrip("\r\n") for line in path.read_text(encoding="utf-8").splitlines()]


def verify_mit_license(path: Path, name: str) -> None:
    text = path.read_text(encoding="utf-8")
    if "MIT License" not in text:
        raise RuntimeError(f"Expected MIT License in {name} ({path}), aborting!")


def build_stif_splits(stif_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in ("train", "dev", "test"):
        inf_lines = read_lines(stif_dir / f"{split}.inf")
        for_lines = read_lines(stif_dir / f"{split}.for")
        if len(inf_lines) != len(for_lines):
            raise RuntimeError(
                f"STIF {split} mismatch: {len(inf_lines)} inf vs {len(for_lines)} for"
            )
        rows = []
        for idx, (src, tgt) in enumerate(zip(inf_lines, for_lines)):
            src = src.strip()
            tgt = tgt.strip()
            if not src or not tgt:
                continue
            rows.append(
                {
                    "id": f"stif_{split}_{idx:04d}",
                    "source": src,
                    "target": tgt,
                    "mode": "formal",
                    "dataset": "stif-indonesia",
                    "license": "MIT",
                    "split": split,
                }
            )
        counts[split] = len(rows)
        if split == "test":
            out_path = EVAL_DIR / "test_stif_real.jsonl"
            # Allow refreshing only if not already frozen; otherwise check identical
            if out_path.exists():
                existing = out_path.read_text(encoding="utf-8")
                rendered = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
                if existing != rendered:
                    raise RuntimeError(f"Frozen eval file {out_path} differs from fresh pull!")
            else:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8",
                )
                # Mark read-only (0o444) to enforce frozen eval discipline
                os.chmod(out_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        else:
            out_path = DATA_DIR / f"stif_{split}.jsonl"
            out_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
    return counts


def parse_indocollex(collex_dir: Path) -> dict:
    # 1. Parse dict.tsv (informal -> formal)
    dict_path = collex_dir / "dict.tsv"
    inf_to_for_dict: dict[str, list[str]] = defaultdict(list)
    for_to_inf_dict: dict[str, list[str]] = defaultdict(list)
    dict_pairs = 0

    raw_text = dict_path.read_text(encoding="utf-8")
    for line_idx, line in enumerate(raw_text.splitlines()):
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        inf_w = parts[0].strip().lower()
        for_w = parts[1].strip().lower()
        if line_idx == 0 and inf_w in {"informal", "slang", "word"}:
            continue
        if not inf_w or not for_w:
            continue
        if for_w not in inf_to_for_dict[inf_w]:
            inf_to_for_dict[inf_w].append(for_w)
        if inf_w not in for_to_inf_dict[for_w]:
            for_to_inf_dict[for_w].append(inf_w)
        dict_pairs += 1

    # 2. Parse full.csv (single-step morphological transformations)
    csv_path = collex_dir / "full.csv"
    transform_counts: Counter[str] = Counter()
    for_to_inf_morph: dict[str, list[dict[str, str]]] = defaultdict(list)
    inf_to_for_morph: dict[str, list[str]] = defaultdict(list)
    morph_rows = 0

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            transformed = (row.get("transformed") or "").strip().lower()
            orig = (row.get("original-for") or "").strip().lower()
            ttype = (row.get("transformation") or "").strip().lower()
            if not transformed or not orig:
                continue
            morph_rows += 1
            transform_counts[ttype] += 1
            for_to_inf_morph[orig].append({"transformed": transformed, "type": ttype})
            if orig not in inf_to_for_morph[transformed]:
                inf_to_for_morph[transformed].append(orig)

    # Multi-hop resolution for full.csv chains (e.g. gmn -> gimana -> bagaimana)
    resolved_morph: dict[str, list[str]] = {}
    for inf_w in inf_to_for_morph:
        targets = set()
        frontier = list(inf_to_for_morph[inf_w])
        seen = {inf_w}
        depth = 0
        while frontier and depth < 4:
            next_frontier = []
            for w in frontier:
                if w in seen:
                    continue
                seen.add(w)
                if w in inf_to_for_morph:
                    next_frontier.extend(inf_to_for_morph[w])
                else:
                    targets.add(w)
            frontier = next_frontier
            depth += 1
        if not targets:
            targets.update(inf_to_for_morph[inf_w])
        resolved_morph[inf_w] = sorted(targets)

    summary = {
        "license": "MIT",
        "source": "https://github.com/haryoa/indo-collex",
        "dict_pairs": dict_pairs,
        "dict_unique_informal": len(inf_to_for_dict),
        "dict_unique_formal": len(for_to_inf_dict),
        "morph_rows": morph_rows,
        "transformation_counts": dict(transform_counts.most_common()),
        "inf_to_for_dict": dict(inf_to_for_dict),
        "for_to_inf_dict": dict(for_to_inf_dict),
        "for_to_inf_morph": dict(for_to_inf_morph),
        "inf_to_for_morph_resolved": resolved_morph,
    }
    out_path = DATA_DIR / "indocollex_mappings.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    stif_dir = RAW_DIR / "stif-indonesia"
    collex_dir = RAW_DIR / "indo-collex"

    for fname, url in STIF_FILES.items():
        download(url, stif_dir / fname)
    for fname, url in COLLEX_FILES.items():
        download(url, collex_dir / fname)

    verify_mit_license(stif_dir / "LICENSE", "stif-indonesia")
    verify_mit_license(collex_dir / "LICENSE", "indo-collex")

    stif_counts = build_stif_splits(stif_dir)
    collex_summary = parse_indocollex(collex_dir)

    test_path = EVAL_DIR / "test_stif_real.jsonl"
    lic_path = RAW_DIR / "LICENSES.json"
    existing_sources: list[dict] = []
    if lic_path.exists():
        try:
            existing_sources = json.loads(lic_path.read_text(encoding="utf-8")).get("sources", [])
        except Exception:
            existing_sources = []

    updated_by_name = {
        "haryoa/stif-indonesia": {
            "name": "haryoa/stif-indonesia",
            "url": "https://github.com/haryoa/stif-indonesia",
            "license": "MIT",
            "splits": stif_counts,
            "frozen_test_sha256": sha256_file(test_path),
        },
        "haryoa/indo-collex": {
            "name": "haryoa/indo-collex",
            "url": "https://github.com/haryoa/indo-collex",
            "license": "MIT",
            "dict_pairs": collex_summary["dict_pairs"],
            "morph_rows": collex_summary["morph_rows"],
            "transformation_counts": collex_summary["transformation_counts"],
        },
    }
    merged_sources: list[dict] = []
    seen_names: set[str] = set()
    for src_entry in existing_sources:
        nm = src_entry.get("name", "")
        if nm in updated_by_name:
            merged_sources.append(updated_by_name[nm])
            seen_names.add(nm)
        else:
            merged_sources.append(src_entry)
    for nm, entry in updated_by_name.items():
        if nm not in seen_names:
            merged_sources.insert(0, entry)

    manifest = {"sources": merged_sources}
    lic_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

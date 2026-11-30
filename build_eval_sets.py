"""Build and freeze the 3 curated Apache-2.0 benchmark slices in data/eval/.

Creates:
  - data/eval/test_ambiguous_shorthand.jsonl (200 items: 100 cases x 2 modes)
  - data/eval/test_whatsapp_jaksel.jsonl     (200 items: 100 cases x 2 modes)
  - data/eval/test_fidelity_and_identity.jsonl (200 items: 50 entity + 50 clean x 2 modes)

Together with frozen `data/eval/test_stif_real.jsonl` (363 MIT pairs), this forms
the complete 963-item held-out evaluation suite built strictly BEFORE training.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

from eval_data_ambiguous import AMBIGUOUS_CASES
from eval_data_fidelity import CLEAN_IDENTITY_CASES, ENTITY_HEAVY_CASES
from eval_data_whatsapp import WHATSAPP_JAKSEL_CASES

ROOT = Path(__file__).resolve().parent
EVAL_DIR = ROOT / "data" / "eval"


def write_frozen_jsonl(path: Path, rows: list[dict], *, overwrite: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    if path.exists():
        if not overwrite:
            existing = path.read_text(encoding="utf-8")
            if existing != rendered:
                raise RuntimeError(
                    f"Frozen eval file {path} differs from builder output. Pass --force to rebuild."
                )
            return hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    path.write_text(rendered, encoding="utf-8")
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def build_ambiguous() -> list[dict]:
    rows: list[dict] = []
    for idx, (key, sense, src, tgt_norm, tgt_formal, exp_norm, exp_formal, forb) in enumerate(AMBIGUOUS_CASES):
        for mode, tgt, exp in (("norm", tgt_norm, exp_norm), ("formal", tgt_formal, exp_formal)):
            rows.append(
                {
                    "id": f"ambig_{idx:03d}_{mode}",
                    "group_id": f"ambig_{idx:03d}",
                    "shorthand": key,
                    "sense": sense,
                    "mode": mode,
                    "source": src,
                    "target": tgt,
                    "expected_terms": exp,
                    "forbidden_terms": forb,
                    "license": "Apache-2.0",
                }
            )
    return rows


def build_whatsapp_jaksel() -> list[dict]:
    rows: list[dict] = []
    for idx, (domain, src, tgt_norm, tgt_formal, eng_words) in enumerate(WHATSAPP_JAKSEL_CASES):
        for mode, tgt in (("norm", tgt_norm), ("formal", tgt_formal)):
            row = {
                "id": f"wa_{idx:03d}_{mode}",
                "group_id": f"wa_{idx:03d}",
                "domain": domain,
                "mode": mode,
                "source": src,
                "target": tgt,
                "license": "Apache-2.0",
            }
            if mode == "norm" and eng_words:
                row["english_words"] = eng_words
            rows.append(row)
    return rows


def build_fidelity_and_identity() -> list[dict]:
    rows: list[dict] = []
    for idx, (src, tgt_norm, tgt_formal, entities) in enumerate(ENTITY_HEAVY_CASES):
        for mode, tgt in (("norm", tgt_norm), ("formal", tgt_formal)):
            rows.append(
                {
                    "id": f"ent_{idx:03d}_{mode}",
                    "group_id": f"ent_{idx:03d}",
                    "category": "entity_heavy",
                    "mode": mode,
                    "source": src,
                    "target": tgt,
                    "entities": entities,
                    "is_identity": False,
                    "license": "Apache-2.0",
                }
            )
    for idx, (cat, text) in enumerate(CLEAN_IDENTITY_CASES):
        for mode in ("norm", "formal"):
            rows.append(
                {
                    "id": f"clean_{idx:03d}_{mode}",
                    "group_id": f"clean_{idx:03d}",
                    "category": cat,
                    "mode": mode,
                    "source": text,
                    "target": text,
                    "is_identity": True,
                    "license": "Apache-2.0",
                }
            )
    return rows


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    ambig = build_ambiguous()
    wa = build_whatsapp_jaksel()
    fid = build_fidelity_and_identity()

    manifest = {
        "test_ambiguous_shorthand": {
            "count": len(ambig),
            "distinct_sources": len(AMBIGUOUS_CASES),
            "sha256": write_frozen_jsonl(EVAL_DIR / "test_ambiguous_shorthand.jsonl", ambig, overwrite=args.force),
        },
        "test_whatsapp_jaksel": {
            "count": len(wa),
            "distinct_sources": len(WHATSAPP_JAKSEL_CASES),
            "sha256": write_frozen_jsonl(EVAL_DIR / "test_whatsapp_jaksel.jsonl", wa, overwrite=args.force),
        },
        "test_fidelity_and_identity": {
            "count": len(fid),
            "distinct_entity_sources": len(ENTITY_HEAVY_CASES),
            "distinct_clean_sources": len(CLEAN_IDENTITY_CASES),
            "sha256": write_frozen_jsonl(EVAL_DIR / "test_fidelity_and_identity.jsonl", fid, overwrite=args.force),
        },
    }
    (EVAL_DIR / "EVAL_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

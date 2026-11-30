"""Step 5: Detailed error analysis across all 4 frozen evaluation slices.

Inspects predictions from any run directory (`runs/<run>/predictions_*.jsonl`) and prints:
  - Top ambiguous shorthand disambiguation failures grouped by shorthand key
  - Worst entity preservation misses
  - Clean/English false edits
  - Over-formalization or English-translation mistakes in <norm> mode
  - Worst chrF++ samples on STIF real & WhatsApp/Jaksel

Usage:
    uv run python analyze_errors.py runs/v01-byt5-small
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from metrics import (
    _contains_phrase,
    compute_chrf,
    compute_entity_preservation,
    normalize_ws,
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def analyze_run(run_dir: Path) -> None:
    print(f"=== Error Analysis: {run_dir} ===\n")

    # 1. Ambiguous shorthand errors
    ambig_p = run_dir / "predictions_test_ambiguous_shorthand.jsonl"
    if ambig_p.exists():
        rows = load_jsonl(ambig_p)
        by_key: dict[str, Counter[str]] = defaultdict(Counter)
        fails = []
        for r in rows:
            pred = r["pred"]
            exp = r.get("expected_terms", [])
            forb = r.get("forbidden_terms", [])
            ok = any(_contains_phrase(pred, t) for t in exp) and not any(_contains_phrase(pred, t) for t in forb)
            by_key[r["shorthand"]]["ok" if ok else "fail"] += 1
            if not ok:
                fails.append(r)
        print(f"1. Ambiguous Shorthand: {len(rows) - len(fails)}/{len(rows)} correct ({100*(len(rows)-len(fails))/len(rows):.1f}%)")
        worst_keys = sorted(by_key.items(), key=lambda kv: kv[1]["fail"], reverse=True)
        for k, c in worst_keys[:10]:
            if c["fail"] > 0:
                print(f"   key='{k}': {c['ok']}/{c['ok']+c['fail']} ok ({c['fail']} fails)")
        print("   Sample failures:")
        for r in fails[:12]:
            print(f"   - [{r['mode']}|{r['shorthand']}={r['sense']}] src={r['source']!r} -> pred={r['pred']!r} (ref={r['target']!r})")
        print()

    # 2. Fidelity & Identity errors
    fid_p = run_dir / "predictions_test_fidelity_and_identity.jsonl"
    if fid_p.exists():
        rows = load_jsonl(fid_p)
        ent_rows = [r for r in rows if not r.get("is_identity")]
        ef = compute_entity_preservation(
            [r["source"] for r in ent_rows],
            [r["pred"] for r in ent_rows],
            [r["entities"] for r in ent_rows],
        )
        print(f"2. Entity Preservation: {ef['entities_preserved']}/{ef['entities_total']} ({ef['entity_preservation_pct']}%)")
        for f in ef["sample_failures"]:
            print(f"   - missed '{f['entity']}': src={f['source']!r} -> pred={f['pred']!r}")

        id_rows = [r for r in rows if r.get("is_identity")]
        false_edits = [r for r in id_rows if normalize_ws(r["source"]) != normalize_ws(r["pred"])]
        print(f"   Clean Identity False Edits: {len(false_edits)}/{len(id_rows)} ({100*len(false_edits)/max(1,len(id_rows)):.2f}%)")
        for r in false_edits[:12]:
            print(f"   - [{r['mode']}|{r['category']}] src={r['source']!r} -> pred={r['pred']!r}")
        print()

    # 3. WhatsApp / Jaksel English preservation & worst examples
    wa_p = run_dir / "predictions_test_whatsapp_jaksel.jsonl"
    if wa_p.exists():
        rows = load_jsonl(wa_p)
        eng_misses = []
        for r in rows:
            if r["mode"] == "norm" and r.get("english_words"):
                missed = [w for w in r["english_words"] if not _contains_phrase(r["pred"], w)]
                if missed:
                    eng_misses.append((missed, r))
        print(f"3. WhatsApp/Jaksel <norm> English misses: {len(eng_misses)} sentences")
        for missed, r in eng_misses[:10]:
            print(f"   - missed {missed}: src={r['source']!r} -> pred={r['pred']!r}")
        scored = sorted(rows, key=lambda r: compute_chrf([r["pred"]], [r["target"]]))
        print("   Lowest chrF++ WhatsApp/Jaksel examples:")
        for r in scored[:8]:
            sc = compute_chrf([r["pred"]], [r["target"]])
            print(f"   - [{r['mode']}|{r['domain']}|chrF={sc:.1f}] src={r['source']!r} -> pred={r['pred']!r} (ref={r['target']!r})")
        print()

    # 4. STIF real worst examples
    stif_p = run_dir / "predictions_test_stif_real.jsonl"
    if stif_p.exists():
        rows = load_jsonl(stif_p)
        scored = sorted(rows, key=lambda r: compute_chrf([r["pred"]], [r["target"]]))
        print("4. Lowest chrF++ STIF-real examples:")
        for r in scored[:8]:
            sc = compute_chrf([r["pred"]], [r["target"]])
            print(f"   - [chrF={sc:.1f}] src={r['source']!r} -> pred={r['pred']!r} (ref={r['target']!r})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    analyze_run(args.run_dir)


if __name__ == "__main__":
    main()

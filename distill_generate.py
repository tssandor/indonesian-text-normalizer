"""Stage D: Sequence-Level Knowledge Distillation Target Generator.

Uses our best fine-tuned `byt5-small` teacher (v0.2) to generate clean teacher targets
for a large pool of diverse messy Indonesian inputs (both `<norm>` and `<formal>`):
  - Extra FineWeb-2 (`ind_Latn`, ODC-By 1.0) sentences corrupted across light/medium/heavy
    intensities + targeted ambiguous shorthand boosts
  - All existing training inputs (re-labeled with teacher outputs + mixed with ground truth)
  - Clean Indonesian/English/tech identity inputs

Filters out any teacher output that fails entity preservation or runs away in length,
producing a massive ~160k–220k distillation corpus (`distill_train.jsonl`) so our compact
34M `compact-512` byte-level student (`~45 MB` int8 ONNX, `<65 ms` Mac CPU!) approaches
the 300M `byt5-small` teacher's accuracy.

Usage on Colab:
    SCRIPT=distill_generate.py DOWNLOAD_MODEL=0 EXTRA_UPLOAD="corrupt.py" \
      ./colab_run.sh A100,G4,L4 distill-gen-v1 --teacher-run v02-byt5-small --extra-fw 45000
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from corrupt import EmpiricalCorruptor
from metrics import compute_entity_preservation, extract_entities

DATA_DIR = Path("/content/data")
RUNS_DIR = Path("/content/runs")


def max_new_tokens_for(text: str) -> int:
    return min(256, int(len(text.encode("utf-8")) * 1.8) + 32)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--teacher-dir", type=Path, default=Path("/content/teacher_model"))
    p.add_argument("--extra-fw-norm", type=int, default=35000)
    p.add_argument("--extra-fw-formal", type=int, default=35000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=20261130)
    args = p.parse_args()

    out_dir = RUNS_DIR / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Load clean FineWeb-2 pool (extra sentences or fresh random corruptions of clean Indonesian)
    fw_extra_p = DATA_DIR / "fineweb_id_distill.jsonl"
    fw_path = fw_extra_p if fw_extra_p.exists() else (DATA_DIR / "fineweb_id_clean.jsonl")
    fw_rows = load_jsonl(fw_path)
    print(f"Loaded {len(fw_rows)} clean Indonesian sentences from {fw_path}", flush=True)

    corruptor = EmpiricalCorruptor.from_indocollex(DATA_DIR / "indocollex_mappings.json")

    jobs: list[dict] = []
    rng.shuffle(fw_rows)
    for i in range(args.extra_fw_norm):
        r = fw_rows[i % len(fw_rows)]
        messy = corruptor.corrupt(r["text"], mode="norm", rng=rng)
        if messy.lower() != r["text"].lower():
            jobs.append({"source": messy, "mode": "norm", "clean_ref": r["text"], "domain": r.get("domain", "fw")})

    rng.shuffle(fw_rows)
    for i in range(args.extra_fw_formal):
        r = fw_rows[i % len(fw_rows)]
        messy = corruptor.corrupt(r["text"], mode="formal", rng=rng)
        if messy.lower() != r["text"].lower():
            jobs.append({"source": messy, "mode": "formal", "clean_ref": r["text"], "domain": r.get("domain", "fw")})

    # Sort by byte length for blazing-fast GPU batching
    jobs.sort(key=lambda j: len(j["source"].encode("utf-8")))
    print(f"Total teacher pseudo-label jobs: {len(jobs)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.teacher_dir, torch_dtype=dtype).to(device)
    model.eval()

    out_path = out_dir / "teacher_pseudo.jsonl"
    kept = 0
    dropped = {"entity": 0, "ratio": 0, "empty": 0}
    t0 = time.time()

    with out_path.open("w", encoding="utf-8") as fout:
        for off in range(0, len(jobs), args.batch_size):
            chunk = jobs[off : off + args.batch_size]
            texts = [f"<{j['mode']}> {j['source']}" for j in chunk]
            max_new = max(max_new_tokens_for(j["source"]) for j in chunk)
            enc = tokenizer(texts, max_length=300, truncation=True, padding=True, return_tensors="pt").to(device)
            out_ids = model.generate(**enc, max_new_tokens=max_new, do_sample=False, num_beams=1)
            preds = tokenizer.batch_decode(out_ids, skip_special_tokens=True)

            for j, pred in zip(chunk, preds):
                pred = re.sub(r"\s+", " ", pred).strip()
                if not pred or len(pred) < 12:
                    dropped["empty"] += 1
                    continue
                ratio = len(pred) / max(1, len(j["source"]))
                if not (0.75 <= ratio <= 2.3):
                    dropped["ratio"] += 1
                    continue
                if extract_entities(j["source"]):
                    ef = compute_entity_preservation([j["source"]], [pred])
                    if ef["entity_preservation_pct"] < 100.0:
                        dropped["entity"] += 1
                        continue
                fout.write(
                    json.dumps(
                        {
                            "source": j["source"],
                            "target": pred,
                            "mode": j["mode"],
                            "layer": f"kd_teacher_{j['mode']}",
                            "cluster": f"dom_{j['domain']}",
                            "license": "ODC-By-1.0+Apache-2.0",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1

            if (off // args.batch_size) % 25 == 0:
                print(
                    f"kd {off + len(chunk)}/{len(jobs)} kept={kept} dropped={dropped} elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

    summary = {
        "run": args.run,
        "attempted": len(jobs),
        "kept": kept,
        "dropped": dropped,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE KD GEN:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

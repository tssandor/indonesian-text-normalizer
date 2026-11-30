"""Step 3c: Generate Apache-2.0 synthetic Indonesian (messy, norm, formal) triplets on Colab via vLLM.

Uses Apache-2.0 `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` (fast non-thinking MoE, fits cleanly on
A100-40GB / G4-96GB / H100-80GB) or `Qwen/Qwen3-14B-AWQ` on smaller GPUs.
Resumable, chunked, and strictly validated (length ratio + 100% entity fidelity).

Usage on Colab (invoked via colab_gen.sh):
    python generate_data.py --out-dir /content/gen/pilot --count 25 --chunk-size 25
    python generate_data.py --out-dir /content/gen/full --count 2500 --chunk-size 128
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_MODEL_XL = "Qwen/Qwen3-32B-FP8"       # ~32 GB weights -> G4-96GB / A100-80GB / H100-80GB
DEFAULT_MODEL_LARGE = "Qwen/Qwen3-32B-AWQ"    # ~18 GB weights -> A100-40GB (tons of KV cache!)
DEFAULT_MODEL_MEDIUM = "Qwen/Qwen3-14B-AWQ"   # ~9 GB weights  -> L4-24GB


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--prompts-module", type=str, default="prompts")
    p.add_argument("--count", type=int, default=3500, help="Number of 4-triplet batches to generate")
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--model", type=str, default="auto")
    p.add_argument("--chunk-size", type=int, default=128)
    p.add_argument("--max-tokens", type=int, default=1400)
    p.add_argument("--max-model-len", type=int, default=2560)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--temperature", type=float, default=0.75)
    return p.parse_args(argv)


def pick_model(requested: str) -> tuple[str, float]:
    import torch

    vram_gb = 0.0
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if requested != "auto":
        return requested, vram_gb
    if vram_gb >= 52.0:
        return DEFAULT_MODEL_XL, vram_gb
    if vram_gb >= 32.0:
        return DEFAULT_MODEL_LARGE, vram_gb
    return DEFAULT_MODEL_MEDIUM, vram_gb


def load_completed_seeds(triplets_path: Path) -> set[str]:
    done: set[str] = set()
    if not triplets_path.exists():
        return done
    with triplets_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "seed_id" in rec:
                    done.add(rec["seed_id"])
            except json.JSONDecodeError:
                continue
    return done


def build_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    pmod = importlib.import_module(args.prompts_module)
    system_prompt = pmod.SYSTEM_PROMPT
    build_seeds = pmod.build_seeds
    extract_json_object = pmod.extract_json_object
    validate_triplet = pmod.validate_triplet

    args.out_dir.mkdir(parents=True, exist_ok=True)
    triplets_path = args.out_dir / "triplets.jsonl"
    failures_path = args.out_dir / "failures.jsonl"
    stats_path = args.out_dir / "gen_stats.json"

    all_seeds = build_seeds(count=args.count, seed=args.seed, start_index=args.start_index)
    completed = load_completed_seeds(triplets_path)
    pending = [s for s in all_seeds if s.seed_id not in completed]

    model_id, vram_gb = pick_model(args.model)
    print(
        f"model={model_id} vram={vram_gb:.1f}GB | target_batches={len(all_seeds)} "
        f"| already_done={len(completed)} | pending={len(pending)}",
        flush=True,
    )

    t_start = time.time()
    kept_total = 0
    reject_reasons: Counter[str] = Counter()
    slice_counts: Counter[str] = Counter()

    if pending:
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=model_id,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True,
        )
        tokenizer = llm.get_tokenizer()
        sampling = SamplingParams(
            temperature=args.temperature,
            top_p=0.92,
            max_tokens=args.max_tokens,
        )

        with triplets_path.open("a", encoding="utf-8") as fout, failures_path.open("a", encoding="utf-8") as ferr:
            for off in range(0, len(pending), args.chunk_size):
                chunk = pending[off : off + args.chunk_size]
                prompts = [build_chat_prompt(tokenizer, system_prompt, s.user_prompt) for s in chunk]
                outputs = llm.generate(prompts, sampling)
                chunk_kept = 0
                for s, out in zip(chunk, outputs):
                    raw_text = out.outputs[0].text if out.outputs else ""
                    obj = extract_json_object(raw_text)
                    if not obj or not isinstance(obj.get("triplets"), list):
                        reject_reasons["json_parse_fail"] += 1
                        ferr.write(
                            json.dumps(
                                {"seed_id": s.seed_id, "reason": "json_parse_fail", "raw": raw_text[:600]},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        continue
                    for tidx, item in enumerate(obj["triplets"]):
                        ok, reason = validate_triplet(item, s.slice_type, s.shorthand_key)
                        if not ok:
                            reject_reasons[reason] += 1
                            continue
                        rec = {
                            "id": f"{s.seed_id}_{tidx}",
                            "seed_id": s.seed_id,
                            "slice_type": s.slice_type,
                            "topic": s.topic,
                            "messy": re.sub(r"\s+", " ", item["messy"]).strip(),
                            "norm": re.sub(r"\s+", " ", item["norm"]).strip(),
                            "formal": re.sub(r"\s+", " ", item["formal"]).strip(),
                            "teacher": model_id,
                            "license": "Apache-2.0",
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        kept_total += 1
                        chunk_kept += 1
                        slice_counts[s.slice_type] += 1
                fout.flush()
                ferr.flush()
                elapsed = time.time() - t_start
                done_batches = off + len(chunk)
                rate = kept_total / max(1.0, elapsed)
                print(
                    f"batches={done_batches}/{len(pending)} | kept_triplets={kept_total} (+{chunk_kept}) "
                    f"| rate={rate:.1f}/s | rejects={dict(reject_reasons.most_common(5))}",
                    flush=True,
                )

    # Recount final total lines in triplets.jsonl (including resumed runs)
    total_lines = sum(1 for _ in triplets_path.open("r", encoding="utf-8")) if triplets_path.exists() else 0
    stats = {
        "model": model_id,
        "vram_gb": round(vram_gb, 1),
        "target_batches": len(all_seeds),
        "new_triplets_kept": kept_total,
        "total_triplets_on_disk": total_lines,
        "elapsed_sec": round(time.time() - t_start, 1),
        "slice_counts": dict(slice_counts),
        "reject_reasons": dict(reject_reasons),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""Verify exported ONNX (fp32 / int8) accuracy parity, bootstrap CIs, and real local CPU latency.

Supports evaluating:
  - Raw unguarded seq2seq ONNX model (default)
  - Guarded production `IndonesianNormalizer` (`--guarded`)
  - Any eval directory (`--eval-dir data/eval` or `--eval-dir data/eval_blind`)

Reports both generation-only and end-to-end (tokenize + generate + decode) latency,
distinct source counts, true UTF-8 byte & token timing, and paired bootstrap 95% CIs
against the deterministic MIT regex+dict baseline on `test_stif_real`.

Usage:
    uv run python verify_onnx_eval.py runs/v05-mt5-small-pruned/onnx_int8 --threads 4 --out runs/v05-mt5-small-pruned/onnx_int8_dev_eval.json
    uv run python verify_onnx_eval.py runs/v05-mt5-small-pruned/onnx_int8 --eval-dir data/eval_blind --threads 4 --guarded --out runs/v05-mt5-small-pruned/onnx_int8_blind_guarded.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

import onnxruntime as ort
from optimum.onnxruntime import ORTModelForSeq2SeqLM
from transformers import AutoTokenizer

from baseline import detokenize_moses, run_baseline_on_rows
from infer_onnx import directory_onnx_stats
from metrics import compute_bleu, compute_chrf, evaluate_predictions, paired_bootstrap_ci
from normalizer import IndonesianNormalizer, max_new_tokens_for

ROOT = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _ci_punct_strip(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def _summarize_latencies(vals: list[float]) -> dict:
    if not vals:
        return {"n_calls": 0, "p50_ms": None, "mean_ms": None, "p95_ms": None}
    s = sorted(vals)
    return {
        "n_calls": len(s),
        "p50_ms": round(statistics.median(s), 1),
        "mean_ms": round(statistics.mean(s), 1),
        "p95_ms": round(s[int(0.95 * (len(s) - 1))], 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model_dir", type=Path)
    p.add_argument("--eval-dir", type=Path, default=ROOT / "data" / "eval")
    p.add_argument("--guarded", action="store_true", help="Evaluate production IndonesianNormalizer with chunking+entity guard")
    p.add_argument("--max-per-slice", type=int, default=0, help="0 = evaluate full slices")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--bootstrap-samples", type=int, default=5000)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--save-preds-dir", type=Path, default=None)
    args = p.parse_args()

    if args.guarded:
        guard_norm = IndonesianNormalizer(args.model_dir, num_threads=args.threads, guard_entities=True)
        # Warmup
        _ = guard_norm.normalize("bsk sy ga bs dtg krn ujan", mode="norm")
        tokenizer = guard_norm.tokenizer
        model = None
        is_byte_tok = guard_norm.is_byte_tokenizer
    else:
        guard_norm = None
        sess_opts = ort.SessionOptions()
        if args.threads is not None:
            sess_opts.intra_op_num_threads = args.threads
            sess_opts.inter_op_num_threads = 1
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
        is_byte_tok = len(tokenizer) <= 512
        ort_kwargs: dict = {
            "provider": "CPUExecutionProvider",
            "session_options": sess_opts,
        }
        if (
            args.model_dir.is_dir()
            and (args.model_dir / "encoder_model.onnx").exists()
            and (args.model_dir / "decoder_model.onnx").exists()
            and (args.model_dir / "decoder_with_past_model.onnx").exists()
        ):
            ort_kwargs.update(
                encoder_file_name="encoder_model.onnx",
                decoder_file_name="decoder_model.onnx",
                decoder_with_past_file_name="decoder_with_past_model.onnx",
            )
        model = ORTModelForSeq2SeqLM.from_pretrained(args.model_dir, **ort_kwargs)
        warm = tokenizer("<norm> bsk sy ga bs dtg krn ujan", return_token_type_ids=False, return_tensors="pt")
        _ = model.generate(**warm, max_new_tokens=64, do_sample=False, num_beams=1)

    all_gen_ms: list[float] = []
    all_e2e_ms: list[float] = []
    short_gen_ms: list[float] = []
    short_e2e_ms: list[float] = []
    short_distinct_sources: set[str] = set()
    short_gen_distinct_sources: set[str] = set()
    out_tokens_total = 0
    out_utf8_bytes_total = 0
    guard_fallbacks_total = 0
    bypassed_calls_total = 0
    short_bypassed_calls = 0

    def predict_rows(rows: list[dict], mode_override: str | None = None) -> list[str]:
        nonlocal out_tokens_total, out_utf8_bytes_total, guard_fallbacks_total, bypassed_calls_total, short_bypassed_calls
        preds: list[str] = []
        for r in rows:
            mode = mode_override or r["mode"]
            was_fully_bypassed = False
            if args.guarded:
                assert guard_norm is not None
                t0 = time.perf_counter()
                res = guard_norm.normalize_with_meta(r["source"], mode=mode)
                dt_e2e = (time.perf_counter() - t0) * 1000.0
                dt_gen = res.gen_ms
                pred = res.text
                guard_fallbacks_total += res.fell_back_chunks
                was_fully_bypassed = res.gen_tokens == 0 and res.bypassed_chunks > 0
                n_toks = res.gen_tokens
            else:
                assert model is not None
                inp_txt = f"<{mode}> {r['source']}"
                t_e2e = time.perf_counter()
                enc = tokenizer(inp_txt, max_length=320, truncation=True, return_token_type_ids=False, return_tensors="pt")
                cap = max_new_tokens_for(r["source"], is_byte_tokenizer=is_byte_tok)
                t_gen = time.perf_counter()
                out_ids = model.generate(**enc, max_new_tokens=cap, do_sample=False, num_beams=1)
                dt_gen = (time.perf_counter() - t_gen) * 1000.0
                pred = re.sub(r"\s+", " ", tokenizer.decode(out_ids[0], skip_special_tokens=True)).strip()
                dt_e2e = (time.perf_counter() - t_e2e) * 1000.0
                seq = out_ids[0].tolist()
                start_id = getattr(model.config, "decoder_start_token_id", None)
                n_toks = max(0, len(seq) - (1 if (seq and start_id is not None and seq[0] == start_id) else 0))

            preds.append(pred)
            all_e2e_ms.append(dt_e2e)
            if was_fully_bypassed:
                bypassed_calls_total += 1
            else:
                all_gen_ms.append(dt_gen)
                out_tokens_total += n_toks
                out_utf8_bytes_total += len(pred.encode("utf-8"))
            n_words = len(r["source"].split())
            if 5 <= n_words <= 30:
                short_e2e_ms.append(dt_e2e)
                short_distinct_sources.add(r["source"])
                if was_fully_bypassed:
                    short_bypassed_calls += 1
                else:
                    short_gen_ms.append(dt_gen)
                    short_gen_distinct_sources.add(r["source"])
        return preds

    slice_files = sorted(args.eval_dir.glob("*.jsonl"))
    slices_res: dict = {}
    for sp in slice_files:
        sname = sp.stem
        rows = load_jsonl(sp)
        if args.max_per_slice > 0 and len(rows) > args.max_per_slice:
            by_m = {m: [r for r in rows if r.get("mode") == m] for m in ("norm", "formal")}
            if args.max_per_slice >= 2 and by_m["norm"] and by_m["formal"]:
                half = args.max_per_slice // 2
                n_step = max(1, len(by_m["norm"]) // half)
                f_step = max(1, len(by_m["formal"]) // (args.max_per_slice - half))
                rows = by_m["norm"][::n_step][:half] + by_m["formal"][::f_step][: args.max_per_slice - half]
            else:
                step = max(1, len(rows) // args.max_per_slice)
                rows = rows[::step][: args.max_per_slice]

        mode_ov = "formal" if sname == "test_stif_real" else None
        preds = predict_rows(rows, mode_override=mode_ov)

        if args.save_preds_dir:
            args.save_preds_dir.mkdir(parents=True, exist_ok=True)
            (args.save_preds_dir / f"predictions_{sname}.jsonl").write_text(
                "\n".join(json.dumps({**r, "pred": p}, ensure_ascii=False) for r, p in zip(rows, preds)) + "\n",
                encoding="utf-8",
            )

        if sname == "test_stif_real":
            res = evaluate_predictions(rows, preds)
            detok_rows = [{**r, "target": detokenize_moses(r["target"])} for r in rows]
            detok_preds = [detokenize_moses(p) for p in preds]
            detok_refs = [r["target"] for r in detok_rows]
            res["detokenized"] = evaluate_predictions(detok_rows, detok_preds)
            # Case- and punctuation-insensitive STIF score + paired bootstrap 95% CI vs MIT regex+dict baseline
            try:
                base_preds = [detokenize_moses(p) for p in run_baseline_on_rows(rows, mode_override="formal")]
                res["detokenized"]["bootstrap_vs_baseline"] = {
                    "n_boot": args.bootstrap_samples,
                    "chrf": paired_bootstrap_ci(
                        detok_preds, base_preds, detok_refs, compute_chrf, n_boot=args.bootstrap_samples
                    ),
                    "bleu": paired_bootstrap_ci(
                        detok_preds, base_preds, detok_refs, compute_bleu, n_boot=args.bootstrap_samples
                    ),
                    "chrf_ci_nopunct": paired_bootstrap_ci(
                        [_ci_punct_strip(p) for p in detok_preds],
                        [_ci_punct_strip(p) for p in base_preds],
                        [_ci_punct_strip(r) for r in detok_refs],
                        compute_chrf,
                        n_boot=args.bootstrap_samples,
                    ),
                }
            except Exception as e:
                res["detokenized"]["bootstrap_error"] = str(e)
            slices_res[sname] = res
        else:
            sres = {"overall": evaluate_predictions(rows, preds)}
            for m in ("norm", "formal"):
                sr = [r for r in rows if r["mode"] == m]
                sp_l = [p for r, p in zip(rows, preds) if r["mode"] == m]
                if sr:
                    sres[m] = evaluate_predictions(sr, sp_l)
            slices_res[sname] = sres

    onnx_stats = directory_onnx_stats(args.model_dir)
    # Report `latency_short_5_30w_*` strictly over actual 5-30 word inputs (never mislabel non-5-30w calls)
    lat_gen = _summarize_latencies(short_gen_ms)
    lat_e2e = _summarize_latencies(short_e2e_ms)
    lat_gen["n_distinct_sources"] = len(short_gen_distinct_sources)
    lat_gen["excludes_bypassed_calls"] = True
    lat_e2e["n_distinct_sources"] = len(short_distinct_sources)
    lat_e2e["includes_bypassed_calls"] = short_bypassed_calls

    summary = {
        "model_dir": str(args.model_dir),
        "eval_dir": str(args.eval_dir),
        "guarded": args.guarded,
        "guard_fallbacks_total": guard_fallbacks_total,
        "bypassed_calls_total": bypassed_calls_total,
        "onnx_size_mib": onnx_stats["total_mib"],
        "onnx_size_mb": onnx_stats["total_mb"],
        "threads": args.threads,
        "n_evaluated_calls": len(all_e2e_ms),
        "n_generated_calls": len(all_gen_ms),
        "generated_decoding_steps_total": out_tokens_total,
        "latency_short_5_30w_gen_only": lat_gen,
        "latency_short_5_30w_e2e": lat_e2e,
        "ms_per_generated_step": round(sum(all_gen_ms) / out_tokens_total, 3) if out_tokens_total else None,
        "ms_per_output_utf8_byte_generated": round(sum(all_gen_ms) / out_utf8_bytes_total, 3) if out_utf8_bytes_total else None,
        "slices": slices_res,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

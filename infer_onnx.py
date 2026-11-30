"""Canonical ONNX export, T5-safe int8 quantization, manifest generation, and CPU latency benchmarking.

Usage:
    # Export a trained PyTorch checkpoint to fp32 + int8 ONNX with manifest:
    uv run python infer_onnx.py --export-model-dir runs/v05-mt5-small-pruned/model --out-dir runs/v05-mt5-small-pruned

    # Run latency benchmark on an exported ONNX directory:
    uv run python infer_onnx.py --model-dir runs/v05-mt5-small-pruned/onnx_int8 --threads 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

SAMPLE_MESSAGES = [
    "bsk sy gk bs dtg krn lg ujan deres bgt sm macet d jln",
    "kak ini barangnya msh ready ga? kl pesen skrg dikirim kpn ya",
    "bkn sy yg bkn masalah itu, tlg cek ulang d sistem",
    "literally lg stuck d traffic nih, otw 15 menit lg ya",
    "totalnya Rp 150.000 transfer ke BCA 1234567890 jam 14.30 ya pak",
    "org2 d kantor pd blg kl meeting bsk d pindah k hari kamis",
    "maaf yaa blm sempet bales krn kmrn sibuk bgt sm kerjaan",
    "udah sampe d depan gerbang mas, paket resi SPXID9982716",
]


def max_new_tokens_for(text: str, *, is_byte_tokenizer: bool = True) -> int:
    if is_byte_tokenizer:
        return min(256, int(len(text.encode("utf-8")) * 1.8) + 32)
    return min(224, max(int(len(text.split()) * 3.5) + 40, int(len(text.encode("utf-8")) * 1.2) + 32))


def _file_meta(path: Path) -> dict:
    data = path.read_bytes()
    n_bytes = len(data)
    return {
        "file": path.name,
        "bytes": n_bytes,
        "mib": round(n_bytes / (1024 * 1024), 2),
        "mb": round(n_bytes / 1_000_000, 2),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def directory_onnx_stats(path: Path) -> dict:
    files = [_file_meta(f) for f in sorted(path.glob("*.onnx"))]
    total_bytes = sum(x["bytes"] for x in files)
    return {
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 2),
        "total_mb": round(total_bytes / 1_000_000, 2),
        "files": files,
    }


def export_to_onnx(model_id_or_dir: str, out_fp32: Path, out_int8: Path | None = None) -> dict:
    """Single canonical exporter used by both CLI and train.py."""
    from optimum.onnxruntime import ORTModelForSeq2SeqLM
    from transformers import AutoTokenizer

    out_fp32.mkdir(parents=True, exist_ok=True)
    print(f"Exporting {model_id_or_dir} to ONNX fp32 at {out_fp32} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
    is_byte_tok = len(tokenizer) <= 512
    ort_model = ORTModelForSeq2SeqLM.from_pretrained(model_id_or_dir, export=True)
    ort_model.save_pretrained(out_fp32)
    tokenizer.save_pretrained(out_fp32)

    fp32_stats = directory_onnx_stats(out_fp32)
    manifest: dict = {
        "source_model": str(model_id_or_dir),
        "vocab_size": len(tokenizer),
        "is_byte_tokenizer": is_byte_tok,
        "fp32": fp32_stats,
        "int8": None,
    }
    (out_fp32 / "onnx_export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if out_int8 is not None:
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic

        out_int8.mkdir(parents=True, exist_ok=True)
        print(f"Quantizing ONNX models to int8 at {out_int8} ...", flush=True)
        excl_patterns = ["/wo/", "/lm_head/"] if is_byte_tok else ["/wo/"]
        excluded_counts: dict[str, int] = {}
        for f in sorted(out_fp32.iterdir()):
            if f.suffix == ".onnx":
                # Exclude T5/ByT5/mT5 gated-gelu FFN output (`/wo/`) outlier nodes;
                # keep `/lm_head/` fp32 only on tiny-vocab byte models (ByT5), while quantizing
                # subword `lm_head` for ~24 ms CPU latency and ~150 MiB size.
                g = onnx.load(str(f))
                excl = [n.name for n in g.graph.node if any(pat in n.name for pat in excl_patterns)]
                excluded_counts[f.name] = len(excl)
                quantize_dynamic(
                    model_input=str(f),
                    model_output=str(out_int8 / f.name),
                    weight_type=QuantType.QUInt8,
                    nodes_to_exclude=excl or None,
                )
            elif f.is_file() and f.name != "onnx_export_manifest.json":
                (out_int8 / f.name).write_bytes(f.read_bytes())

        int8_stats = directory_onnx_stats(out_int8)
        int8_stats["weight_type"] = "QUInt8"
        int8_stats["excluded_node_patterns"] = excl_patterns
        int8_stats["excluded_node_counts"] = excluded_counts
        manifest["int8"] = int8_stats
        (out_int8 / "onnx_export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def benchmark_dir(
    model_dir: Path,
    texts: list[str],
    *,
    mode: str = "norm",
    fixed_decode_steps: int | None = None,
    threads: int | None = None,
) -> dict:
    import onnxruntime as ort
    from optimum.onnxruntime import ORTModelForSeq2SeqLM
    from transformers import AutoTokenizer

    sess_opts = ort.SessionOptions()
    if threads is not None:
        sess_opts.intra_op_num_threads = threads
        sess_opts.inter_op_num_threads = 1

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    is_byte_tok = len(tokenizer) <= 512
    model = ORTModelForSeq2SeqLM.from_pretrained(
        model_dir,
        provider="CPUExecutionProvider",
        session_options=sess_opts,
    )

    prefixed = [f"<{mode}> {t}" for t in texts]

    # Warmup
    warm_in = tokenizer(prefixed[0], return_token_type_ids=False, return_tensors="pt")
    warm_kwargs = {"max_new_tokens": fixed_decode_steps or 32, "do_sample": False}
    if fixed_decode_steps is not None:
        warm_kwargs["min_new_tokens"] = fixed_decode_steps
    _ = model.generate(**warm_in, **warm_kwargs)

    gen_ms_list: list[float] = []
    e2e_ms_list: list[float] = []
    out_tokens_total = 0
    out_utf8_bytes_total = 0
    outputs: list[str] = []

    for raw, inp_text in zip(texts, prefixed):
        t_e2e = time.perf_counter()
        inputs = tokenizer(inp_text, return_token_type_ids=False, return_tensors="pt")
        gen_kwargs: dict = {"do_sample": False, "num_beams": 1}
        if fixed_decode_steps is not None:
            gen_kwargs["min_new_tokens"] = fixed_decode_steps
            gen_kwargs["max_new_tokens"] = fixed_decode_steps
        else:
            gen_kwargs["max_new_tokens"] = max_new_tokens_for(raw, is_byte_tokenizer=is_byte_tok)
        t_gen = time.perf_counter()
        out_ids = model.generate(**inputs, **gen_kwargs)
        dt_gen = (time.perf_counter() - t_gen) * 1000.0
        decoded = tokenizer.decode(out_ids[0], skip_special_tokens=True)
        dt_e2e = (time.perf_counter() - t_e2e) * 1000.0

        gen_ms_list.append(dt_gen)
        e2e_ms_list.append(dt_e2e)
        out_tokens_total += int(out_ids.shape[-1])
        out_utf8_bytes_total += len(decoded.encode("utf-8"))
        outputs.append(decoded)

    stats = directory_onnx_stats(model_dir)
    return {
        "model_dir": str(model_dir),
        "onnx_size_mib": stats["total_mib"],
        "onnx_size_mb": stats["total_mb"],
        "threads": threads,
        "n_samples": len(texts),
        "mean_out_tokens": round(out_tokens_total / max(1, len(texts)), 1),
        "gen_only_p50_ms": round(statistics.median(gen_ms_list), 1),
        "gen_only_mean_ms": round(statistics.mean(gen_ms_list), 1),
        "gen_only_p95_ms": round(sorted(gen_ms_list)[int(0.95 * (len(gen_ms_list) - 1))], 1),
        "e2e_p50_ms": round(statistics.median(e2e_ms_list), 1),
        "e2e_mean_ms": round(statistics.mean(e2e_ms_list), 1),
        "e2e_p95_ms": round(sorted(e2e_ms_list)[int(0.95 * (len(e2e_ms_list) - 1))], 1),
        "ms_per_output_token": round(sum(gen_ms_list) / max(1, out_tokens_total), 3),
        "ms_per_output_utf8_byte": round(sum(gen_ms_list) / max(1, out_utf8_bytes_total), 3),
        "outputs_preview": outputs[:3],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--export-model-dir", type=Path, default=None, help="PyTorch model dir to export to fp32 + int8 ONNX")
    p.add_argument("--out-dir", type=Path, default=None, help="Run dir where onnx/ and onnx_int8/ will be written")
    p.add_argument("--skip-int8", action="store_true")
    p.add_argument("--benchmark-base", action="store_true")
    p.add_argument("--model-id", default="google/byt5-small")
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--mode", choices=["norm", "formal"], default="norm")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--fixed-steps", type=int, default=None)
    p.add_argument("text", nargs="*")
    args = p.parse_args()

    if args.export_model_dir is not None:
        out_root = args.out_dir or args.export_model_dir.parent
        out_fp32 = out_root / "onnx"
        out_int8 = None if args.skip_int8 else (out_root / "onnx_int8")
        manifest = export_to_onnx(str(args.export_model_dir), out_fp32, out_int8)
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return

    if args.benchmark_base:
        base_dir = Path("runs/base_onnx_bench")
        fp32_dir = base_dir / "fp32"
        int8_dir = base_dir / "int8"
        if not (fp32_dir / "encoder_model.onnx").exists():
            export_to_onnx(args.model_id, fp32_dir, int8_dir)
        results = {}
        for label, d in [("fp32", fp32_dir), ("int8", int8_dir)]:
            for steps in (64, 128):
                results[f"{label}_{steps}bytes"] = benchmark_dir(
                    d, SAMPLE_MESSAGES, fixed_decode_steps=steps, threads=args.threads
                )
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    if args.model_dir is None:
        raise SystemExit("Pass --export-model-dir, --model-dir, or --benchmark-base")

    texts = args.text if args.text else SAMPLE_MESSAGES
    res = benchmark_dir(
        args.model_dir,
        texts,
        mode=args.mode,
        fixed_decode_steps=args.fixed_steps,
        threads=args.threads,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

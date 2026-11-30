"""Step 4: Train Dual-Mode (<norm> / <formal>) Indonesian Texting Normalizer.

Supports:
  - `--arch mt5-small-pruned` : Vocab-pruned pretrained `google/mt5-small` (~65-69M, Apache-2.0, flagship)
  - `--arch byt5-small`       : Fine-tune pretrained `google/byt5-small` (300M, Apache-2.0, byte-level teacher)
  - `--arch mbart-bbpe-8e3d`  : Distilled Pre-LN MBart (39.9M, 8 enc / 3 dec, digit-isolated BBPE, ~15 ms CPU)
  - `--arch mbart-bbpe-6e3d`  : Smaller Pre-LN MBart (29.4M, 6 enc / 3 dec, digit-isolated BBPE)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Sampler
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BartConfig,
    BartForConditionalGeneration,
    MBartConfig,
    MBartForConditionalGeneration,
    T5Config,
    T5ForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

from metrics import compute_entity_preservation, evaluate_predictions, extract_entities

DATA_DIR = Path("/content/data")
RUNS_DIR = Path("/content/runs")


def detokenize_moses(text: str) -> str:
    s = re.sub(r"\s+([.,!?;:])", r"\1", text)
    s = re.sub(r"([A-Za-z])\s*-\s*([A-Za-z])", r"\1-\2", s)
    s = re.sub(r'"\s+([^"]+?)\s+"', r'"\1"', s)
    s = re.sub(r"\(\s+([^)]+?)\s+\)", r"(\1)", s)
    return re.sub(r"\s+", " ", s).strip()


def max_new_tokens_for(text: str, *, is_byte_tokenizer: bool = True) -> int:
    if is_byte_tokenizer:
        return min(256, int(len(text.encode("utf-8")) * 1.8) + 32)
    # Digit-isolated BBPE: plenty of headroom for digit-heavy entity strings (phones/URLs/IDs)
    return min(224, max(int(len(text.split()) * 3.5) + 40, int(len(text.encode("utf-8")) * 1.2) + 32))


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups sequences of similar length into mega-batches to minimize padding waste."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42, mega_factor: int = 32):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.mega_factor = mega_factor
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        mega_size = self.batch_size * self.mega_factor
        batches: list[list[int]] = []
        for i in range(0, len(indices), mega_size):
            chunk = indices[i : i + mega_size]
            chunk.sort(key=lambda idx: self.lengths[idx])
            for j in range(0, len(chunk), self.batch_size):
                batches.append(chunk[j : j + self.batch_size])
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def build_model_and_tokenizer(arch: str, init_from: str | None, tokenizer_dir: Path | None = None):
    if tokenizer_dir and tokenizer_dir.exists():
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained("google/byt5-small")

    if init_from:
        model = AutoModelForSeq2SeqLM.from_pretrained(init_from)
        return model, tokenizer

    if arch == "byt5-small":
        model = AutoModelForSeq2SeqLM.from_pretrained("google/byt5-small")
    elif arch == "mt5-small-pruned":
        assert tokenizer_dir and (tokenizer_dir / "kept_ids.json").exists(), (
            "mt5-small-pruned requires tokenizer_dir containing kept_ids.json"
        )
        meta = json.loads((tokenizer_dir / "kept_ids.json").read_text(encoding="utf-8"))
        kept = torch.tensor(meta["kept_ids"], dtype=torch.long)
        model = AutoModelForSeq2SeqLM.from_pretrained(meta["base_model"])
        new_vocab = len(kept)
        d_model = model.config.d_model
        with torch.no_grad():
            new_shared = torch.nn.Embedding(new_vocab, d_model)
            new_shared.weight.copy_(model.shared.weight[kept])
            model.shared = new_shared
            model.encoder.embed_tokens = model.shared
            model.decoder.embed_tokens = model.shared
            new_lm = torch.nn.Linear(d_model, new_vocab, bias=False)
            new_lm.weight.copy_(model.lm_head.weight[kept])
            model.lm_head = new_lm
        model.config.tie_word_embeddings = False
        model.config.vocab_size = new_vocab
        model.encoder.config.vocab_size = new_vocab
        model.decoder.config.vocab_size = new_vocab
        # mT5 keeps shared and lm_head untied; encoder/decoder embed_tokens already alias shared.
    elif arch in ("mbart-bbpe-8e3d", "mbart-bbpe-6e3d"):
        vocab_sz = len(tokenizer)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 2
        enc_layers = 8 if arch == "mbart-bbpe-8e3d" else 6
        enc_ffn = 2048 if arch == "mbart-bbpe-8e3d" else 1536
        # MBart is Pre-LayerNorm (stable from scratch); its shift_tokens_right wraps
        # the trailing EOS token as decoder_input_ids[:, 0], so decoder_start_token_id=eos_id.
        cfg = MBartConfig(
            vocab_size=vocab_sz,
            max_position_embeddings=512,
            d_model=512,
            encoder_layers=enc_layers,
            decoder_layers=3,
            encoder_attention_heads=8,
            decoder_attention_heads=8,
            encoder_ffn_dim=enc_ffn,
            decoder_ffn_dim=1536,
            activation_function="gelu",
            dropout=0.10,
            attention_dropout=0.05,
            activation_dropout=0.05,
            scale_embedding=True,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            bos_token_id=bos_id,
            decoder_start_token_id=eos_id,
            forced_eos_token_id=None,
        )
        model = MBartForConditionalGeneration(cfg)
    elif arch in ("bart-byte-512", "bart-bbpe-512"):
        vocab_sz = len(tokenizer) if arch == "bart-bbpe-512" else 384
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else pad_id
        cfg = BartConfig(
            vocab_size=vocab_sz,
            max_position_embeddings=512,
            d_model=512,
            encoder_layers=6,
            decoder_layers=3,
            encoder_attention_heads=8,
            decoder_attention_heads=8,
            encoder_ffn_dim=1536,
            decoder_ffn_dim=1536,
            activation_function="gelu",
            dropout=0.08,
            attention_dropout=0.05,
            scale_embedding=True,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            bos_token_id=bos_id,
            decoder_start_token_id=bos_id,
        )
        model = BartForConditionalGeneration(cfg)
    elif arch == "compact-512":
        cfg = T5Config(
            vocab_size=384,
            d_model=512,
            d_kv=64,
            d_ff=1536,
            num_layers=6,
            num_decoder_layers=3,
            num_heads=8,
            feed_forward_proj="gated-gelu",
            tie_word_embeddings=True,
            decoder_start_token_id=0,
            eos_token_id=1,
            pad_token_id=0,
            dropout_rate=0.08,
        )
        model = T5ForConditionalGeneration(cfg)
    elif arch == "compact-384":
        cfg = T5Config(
            vocab_size=384,
            d_model=384,
            d_kv=64,
            d_ff=1024,
            num_layers=6,
            num_decoder_layers=2,
            num_heads=6,
            feed_forward_proj="gated-gelu",
            tie_word_embeddings=True,
            decoder_start_token_id=0,
            eos_token_id=1,
            pad_token_id=0,
            dropout_rate=0.08,
        )
        model = T5ForConditionalGeneration(cfg)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return model, tokenizer


@torch.inference_mode()
def generate_batch(
    model,
    tokenizer,
    rows: list[dict],
    device: torch.device,
    batch_size: int = 64,
    mode_override: str | None = None,
    use_bf16: bool = False,
    is_byte_tokenizer: bool = True,
) -> list[str]:
    """Batched greedy generation sorted by input length, restored to original order."""
    model.eval()
    indexed = list(enumerate(rows))
    indexed.sort(key=lambda pair: len(pair[1]["source"].encode("utf-8")))
    preds_out = [""] * len(rows)

    for off in range(0, len(indexed), batch_size):
        chunk = indexed[off : off + batch_size]
        texts = [f"<{mode_override or r['mode']}> {r['source']}" for _, r in chunk]
        max_new = max(max_new_tokens_for(r["source"], is_byte_tokenizer=is_byte_tokenizer) for _, r in chunk)
        enc = tokenizer(
            texts,
            max_length=320,
            truncation=True,
            padding=True,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                num_beams=1,
            )
        decoded = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        for (orig_idx, r), pred in zip(chunk, decoded):
            cap_bytes = max_new_tokens_for(r["source"], is_byte_tokenizer=True)
            if len(pred.encode("utf-8")) > cap_bytes + 24:
                pred = pred.encode("utf-8")[:cap_bytes].decode("utf-8", errors="ignore").strip()
            preds_out[orig_idx] = re.sub(r"\s+", " ", pred).strip()
    return preds_out


@torch.inference_mode()
def eval_val_loss(model, loader, device: torch.device, use_bf16: bool = False) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(**batch)
        total_loss += float(out.loss.item())
        n_batches += 1
    return total_loss / max(1, n_batches)


def export_onnx_artifacts(model_dir: Path, out_fp32: Path, out_int8: Path, sample_texts: list[str]) -> dict:
    from optimum.onnxruntime import ORTModelForSeq2SeqLM

    from infer_onnx import export_to_onnx

    manifest = export_to_onnx(str(model_dir), out_fp32, out_int8)
    tokenizer = AutoTokenizer.from_pretrained(out_int8)
    is_byte_tok = len(tokenizer) <= 512

    # Quick parity smoke test on CPU ORT
    ort_int8 = ORTModelForSeq2SeqLM.from_pretrained(str(out_int8), provider="CPUExecutionProvider")
    ort_samples = []
    for t in sample_texts:
        inp = tokenizer(t, return_token_type_ids=False, return_tensors="pt")
        ids = ort_int8.generate(
            **inp,
            max_new_tokens=max_new_tokens_for(t, is_byte_tokenizer=is_byte_tok),
            do_sample=False,
            num_beams=1,
        )
        ort_samples.append({"input": t, "ort_int8": tokenizer.decode(ids[0], skip_special_tokens=True)})

    return {**manifest, "ort_int8_samples": ort_samples}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument(
        "--arch",
        choices=[
            "byt5-small",
            "mt5-small-pruned",
            "mbart-bbpe-8e3d",
            "mbart-bbpe-6e3d",
            "bart-byte-512",
            "bart-bbpe-512",
            "compact-512",
            "compact-384",
        ],
        default="byt5-small",
    )
    p.add_argument("--init-from", type=str, default=None)
    p.add_argument("--tokenizer-dir", type=Path, default=None)
    p.add_argument("--train-file", type=str, default="train.jsonl")
    p.add_argument("--val-file", type=str, default="val.jsonl")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--max-len", type=int, default=320)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--distill-input-file", type=str, default=None, help="Optional JSONL in data-dir to pseudo-label with best model")
    p.add_argument("--distill-batch-size", type=int, default=128)
    p.add_argument("--skip-onnx", action="store_true")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--seed", type=int, default=20261128)
    args = p.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_dir = args.data_dir
    out_dir = args.runs_dir / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "model"

    train_rows = load_jsonl(data_dir / args.train_file)
    val_rows = load_jsonl(data_dir / args.val_file)
    stif_dev_rows = load_jsonl(data_dir / "stif_dev.jsonl") if (data_dir / "stif_dev.jsonl").exists() else []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tok_dir = args.tokenizer_dir
    if tok_dir is None:
        if args.arch == "mt5-small-pruned" and (data_dir / "mt5_id_en_tok").is_dir():
            tok_dir = data_dir / "mt5_id_en_tok"
        elif "bbpe" in args.arch:
            for cand in ("bbpe6k_tokenizer", "bbpe4k_tokenizer"):
                if (data_dir / cand).is_dir():
                    tok_dir = data_dir / cand
                    break
    is_byte_tok = ("bbpe" not in args.arch) and (args.arch != "mt5-small-pruned")

    model, tokenizer = build_model_and_tokenizer(args.arch, args.init_from, tok_dir)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"run={args.run} arch={args.arch} params={n_params:.1f}M bf16_amp={use_bf16} "
        f"train={len(train_rows)} val={len(val_rows)} stif_dev={len(stif_dev_rows)}",
        flush=True,
    )

    def collate(batch: list[dict]):
        srcs = [f"<{r['mode']}> {r['source']}" for r in batch]
        tgts = [r["target"] for r in batch]
        enc = tokenizer(
            srcs,
            max_length=args.max_len,
            truncation=True,
            padding=True,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        labels = tokenizer(
            text_target=tgts,
            max_length=args.max_len,
            truncation=True,
            padding=True,
            return_token_type_ids=False,
            return_tensors="pt",
        )["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        enc["labels"] = labels
        return enc

    train_lengths = [len(r["source"].encode("utf-8")) + len(r["target"].encode("utf-8")) for r in train_rows]
    sampler = LengthBucketBatchSampler(train_lengths, batch_size=args.batch_size, seed=args.seed)
    num_workers = 2 if device.type == "cuda" else 0
    train_loader = DataLoader(train_rows, batch_sampler=sampler, collate_fn=collate, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_rows, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate, num_workers=num_workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)

    loss_fn = (
        torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=args.label_smoothing)
        if args.label_smoothing > 0.0
        else None
    )

    best_val_loss = float("inf")
    history: list[dict] = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        sampler.set_epoch(ep)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        seen = 0
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(**batch)
                if loss_fn is not None:
                    logits = out.logits
                    loss = loss_fn(logits.view(-1, logits.size(-1)), batch["labels"].view(-1))
                else:
                    loss = out.loss
            (loss / args.grad_accum).backward()
            run_loss += float(loss.item())
            seen += 1

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 300 == 0 or step == len(train_loader):
                print(
                    f"ep {ep}/{args.epochs} step {step}/{len(train_loader)} "
                    f"train_loss={run_loss/seen:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

        val_loss = eval_val_loss(model, val_loader, device, use_bf16=use_bf16)
        ep_rec = {
            "epoch": ep,
            "train_loss": round(run_loss / max(1, seen), 4),
            "val_loss": round(val_loss, 4),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        if stif_dev_rows:
            dev_preds = generate_batch(
                model, tokenizer, stif_dev_rows, device,
                batch_size=args.eval_batch_size, mode_override="formal",
                use_bf16=use_bf16, is_byte_tokenizer=is_byte_tok,
            )
            detok_dev = [{**r, "target": detokenize_moses(r["target"])} for r in stif_dev_rows]
            dev_metrics = evaluate_predictions(detok_dev, [detokenize_moses(p) for p in dev_preds])
            ep_rec["stif_dev_chrf_detok"] = dev_metrics["chrf"]
            ep_rec["stif_dev_bleu_detok"] = dev_metrics["bleu"]

        history.append(ep_rec)
        print("EPOCH SUMMARY:", json.dumps(ep_rec), flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    # Reload best checkpoint for final 4-slice held-out evaluation
    print(f"Reloading best checkpoint from {best_dir} (best_val_loss={best_val_loss:.4f})", flush=True)
    best_model = AutoModelForSeq2SeqLM.from_pretrained(best_dir).to(device)

    eval_dir = data_dir / "eval"
    eval_results: dict = {}

    # 1. test_stif_real
    stif_test_path = eval_dir / "test_stif_real.jsonl"
    if stif_test_path.exists():
        rows = load_jsonl(stif_test_path)
        preds = generate_batch(
            best_model, tokenizer, rows, device,
            batch_size=args.eval_batch_size, mode_override="formal",
            use_bf16=use_bf16, is_byte_tokenizer=is_byte_tok,
        )
        res = evaluate_predictions(rows, preds)
        detok_rows = [{**r, "target": detokenize_moses(r["target"])} for r in rows]
        res["detokenized"] = evaluate_predictions(detok_rows, [detokenize_moses(p) for p in preds])
        eval_results["test_stif_real"] = res
        (out_dir / "predictions_test_stif_real.jsonl").write_text(
            "\n".join(json.dumps({**r, "pred": p}, ensure_ascii=False) for r, p in zip(rows, preds)) + "\n",
            encoding="utf-8",
        )
        print("EVAL test_stif_real:", json.dumps(res), flush=True)

    # 2, 3, 4. Curated dual-mode slices
    for slice_name in ("test_ambiguous_shorthand", "test_whatsapp_jaksel", "test_fidelity_and_identity"):
        sp = eval_dir / f"{slice_name}.jsonl"
        if not sp.exists():
            continue
        rows = load_jsonl(sp)
        preds = generate_batch(
            best_model, tokenizer, rows, device,
            batch_size=args.eval_batch_size, use_bf16=use_bf16, is_byte_tokenizer=is_byte_tok,
        )
        slice_res = {"overall": evaluate_predictions(rows, preds)}
        for m in ("norm", "formal"):
            sub_r = [r for r in rows if r["mode"] == m]
            sub_p = [p for r, p in zip(rows, preds) if r["mode"] == m]
            if sub_r:
                slice_res[m] = evaluate_predictions(sub_r, sub_p)
        eval_results[slice_name] = slice_res
        (out_dir / f"predictions_{slice_name}.jsonl").write_text(
            "\n".join(json.dumps({**r, "pred": p}, ensure_ascii=False) for r, p in zip(rows, preds)) + "\n",
            encoding="utf-8",
        )
        print(f"EVAL {slice_name}:", json.dumps(slice_res), flush=True)

    # Optional inline teacher pseudo-labeling while teacher is hot in GPU VRAM!
    distill_info = None
    if args.distill_input_file:
        dp = data_dir / args.distill_input_file
        if dp.exists():
            t_kd = time.time()
            kd_rows = load_jsonl(dp)
            print(f"Running inline teacher distillation on {len(kd_rows)} inputs from {dp}...", flush=True)
            kd_preds = generate_batch(
                best_model, tokenizer, kd_rows, device,
                batch_size=args.distill_batch_size, use_bf16=use_bf16, is_byte_tokenizer=is_byte_tok,
            )
            kd_out = out_dir / "teacher_pseudo.jsonl"
            kept, dropped_ent, dropped_len = 0, 0, 0
            with kd_out.open("w", encoding="utf-8") as fk:
                for r, pred in zip(kd_rows, kd_preds):
                    if not pred or not (0.72 <= len(pred) / max(1, len(r["source"])) <= 2.35):
                        dropped_len += 1
                        continue
                    if extract_entities(r["source"]):
                        if compute_entity_preservation([r["source"]], [pred])["entity_preservation_pct"] < 100.0:
                            dropped_ent += 1
                            continue
                    fk.write(
                        json.dumps(
                            {
                                "source": r["source"],
                                "target": pred,
                                "mode": r["mode"],
                                "layer": f"kd_teacher_{r['mode']}",
                                "cluster": r.get("cluster", "kd_0"),
                                "license": "ODC-By-1.0+Apache-2.0",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    kept += 1
            distill_info = {
                "attempted": len(kd_rows),
                "kept": kept,
                "dropped_entity": dropped_ent,
                "dropped_len": dropped_len,
                "elapsed_sec": round(time.time() - t_kd, 1),
            }
            print("INLINE DISTILL DONE:", json.dumps(distill_info), flush=True)

    # Free GPU memory before ONNX export
    del best_model, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    onnx_info = None
    if not args.skip_onnx:
        onnx_info = export_onnx_artifacts(
            best_dir,
            out_dir / "onnx",
            out_dir / "onnx_int8",
            sample_texts=[
                "<norm> bsk gw ga bs dtg krn lg sibuk bgt sm kerjaan, maaf yaa",
                "<formal> bsk gw ga bs dtg krn lg sibuk bgt sm kerjaan, maaf yaa",
                "<norm> literally lg stuck d traffic nih, total Rp 150.000 resi SPXID12345",
            ],
        )

    run_summary = {
        "run": args.run,
        "arch": args.arch,
        "params_m": round(n_params, 2),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
        "eval": eval_results,
        "distill": distill_info,
        "onnx": onnx_info,
        "total_sec": round(time.time() - t0, 1),
    }
    (out_dir / "run.json").write_text(json.dumps(run_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DONE:", json.dumps(run_summary["eval"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

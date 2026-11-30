"""Prune google/mt5-small (Apache-2.0) vocabulary strictly from train-only text (ZERO val/eval).

`google/mt5-small` has 300.2M parameters, of which 256.1M (85%) sit in its 250,112-token
multilingual embedding & lm_head matrices. Pruning to `24,576` Indonesian + English + ASCII
+ all 256 byte-fallback tokens shrinks the model to ~69.2M params while preserving exact
pretrained Google mC4 representations (`0.00e+00` hidden-state diff, verified via `--verify-parity`).

Outputs:
  - `<out_dir>/spiece.model`
  - `<out_dir>/tokenizer.json` (native Rust Unigram + ByteFallback, zero `sentencepiece` runtime dep)
  - `<out_dir>/tokenizer_config.json`, `special_tokens_map.json`
  - `<out_dir>/kept_ids.json`
  - `<out_dir>/parity_check.json` (when `--verify-parity` is passed)
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
from transformers import AutoTokenizer, PreTrainedTokenizerFast, T5Tokenizer

ROOT = Path(__file__).resolve().parent


def iter_train_only_texts(train_jsonl: Path) -> list[str]:
    """Yield texts strictly from `train_jsonl` (ZERO validation or evaluation targets)."""
    texts: list[str] = []
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source"):
                texts.append(r["source"])
            if r.get("target"):
                texts.append(r["target"])
    return texts


def is_ascii_or_basic_latin(piece: str) -> bool:
    clean = piece.replace("▁", "")
    if not clean:
        return True
    return all(ord(c) < 128 for c in clean)


def verify_pretrained_parity(out_dir: Path) -> dict:
    """Measure exact encoder hidden-state parity against stock google/mt5-small."""
    import torch
    from transformers import AutoModelForSeq2SeqLM
    from train import build_model_and_tokenizer

    pruned_m, pruned_tok = build_model_and_tokenizer("mt5-small-pruned", None, out_dir)
    orig_m = AutoModelForSeq2SeqLM.from_pretrained("google/mt5-small")
    orig_tok = AutoTokenizer.from_pretrained("google/mt5-small")

    probes = [
        "Besok saya tidak bisa datang karena sedang hujan deras di jalan",
        "Total pembayaran Rp 150.000 sudah ditransfer ke rekening BCA hari ini",
        "Please send the updated invoice before 5 PM today.",
    ]
    results = []
    for s in probes:
        p_in = pruned_tok(s, return_token_type_ids=False, return_tensors="pt")
        o_in = orig_tok(s, return_token_type_ids=False, return_tensors="pt")
        same_len = p_in["input_ids"].shape == o_in["input_ids"].shape
        diff = None
        if same_len:
            with torch.no_grad():
                hp = pruned_m.encoder(**p_in).last_hidden_state
                ho = orig_m.encoder(**o_in).last_hidden_state
            diff = float((hp - ho).abs().max())
        results.append({"text": s, "same_token_len": same_len, "max_abs_diff": diff})
    parity = {
        "base_model": "google/mt5-small",
        "pruned_params_m": round(sum(p.numel() for p in pruned_m.parameters()) / 1e6, 2),
        "vocab_size": pruned_m.config.vocab_size,
        "probes": results,
    }
    (out_dir / "parity_check.json").write_text(json.dumps(parity, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return parity


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="google/mt5-small")
    p.add_argument("--train-jsonl", type=Path, default=ROOT / "data" / "train_pkg_v5" / "train.jsonl")
    p.add_argument("--vocab-size", type=int, default=24576, help="Target pruned vocab size (multiple of 64)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "mt5_id_en_tok_v5")
    p.add_argument("--verify-parity", action="store_true")
    args = p.parse_args()

    sp_path = hf_hub_download(args.base_model, "spiece.model")
    proto = sp_pb2.ModelProto()
    proto.ParseFromString(Path(sp_path).read_bytes())
    orig_vocab = len(proto.pieces)
    print(f"Loaded {args.base_model} spiece.model: {orig_vocab} pieces, byte_fallback={proto.trainer_spec.byte_fallback}")

    slow_tok = T5Tokenizer(vocab_file=sp_path, legacy=True)
    texts = iter_train_only_texts(args.train_jsonl)
    print(f"Counting token usage across {len(texts):,} strictly train-only texts ({args.train_jsonl})...")

    counts: collections.Counter[int] = collections.Counter()
    for prefix in ("<norm>", "<formal>", "Rp", "WIB", "WITA", "WIT", "BCA", "Mandiri", "BNI", "BRI"):
        for tid in slow_tok.encode(prefix, add_special_tokens=False):
            counts[tid] += 100_000

    for t in texts:
        for tid in slow_tok.encode(t, add_special_tokens=False):
            counts[tid] += 1

    mandatory: set[int] = set(range(259))
    for i, piece in enumerate(proto.pieces):
        if piece.type in (
            sp_pb2.ModelProto.SentencePiece.UNKNOWN,
            sp_pb2.ModelProto.SentencePiece.CONTROL,
            sp_pb2.ModelProto.SentencePiece.BYTE,
        ):
            mandatory.add(i)
        elif len(piece.piece.replace("▁", "")) <= 1 and is_ascii_or_basic_latin(piece.piece):
            mandatory.add(i)

    ranked = [tid for tid, _ in counts.most_common() if tid not in mandatory and tid < orig_vocab]
    if len(mandatory) + len(ranked) < args.vocab_size:
        extra_ascii = [
            i
            for i, piece in enumerate(proto.pieces)
            if i not in mandatory and i not in counts and is_ascii_or_basic_latin(piece.piece)
        ]
        extra_ascii.sort(key=lambda i: proto.pieces[i].score, reverse=True)
        ranked.extend(extra_ascii)

    kept_set = set(mandatory)
    for tid in ranked:
        if len(kept_set) >= args.vocab_size:
            break
        kept_set.add(tid)

    kept_ids = sorted(kept_set)
    assert kept_ids[:259] == list(range(259)), "Special & byte tokens 0..258 must remain at exact indices!"

    total_occ = sum(counts.values())
    kept_occ = sum(c for tid, c in counts.items() if tid in kept_set)
    print(
        f"Pruned vocab: {orig_vocab} -> {len(kept_ids)} "
        f"(covers {kept_occ / max(1, total_occ) * 100:.3f}% of train-only token occurrences)"
    )

    new_proto = sp_pb2.ModelProto()
    new_proto.CopyFrom(proto)
    del new_proto.pieces[:]
    for tid in kept_ids:
        new_proto.pieces.append(proto.pieces[tid])
    new_proto.trainer_spec.vocab_size = len(kept_ids)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_sp = args.out_dir / "spiece.model"
    out_sp.write_bytes(new_proto.SerializeToString())

    pruned_slow = T5Tokenizer(vocab_file=str(out_sp), extra_ids=0, legacy=True)
    pruned_slow.save_pretrained(args.out_dir)
    tmp_fast = AutoTokenizer.from_pretrained(args.out_dir, use_fast=True)
    tmp_fast.save_pretrained(args.out_dir)

    tj_path = args.out_dir / "tokenizer.json"
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    tj["model"]["byte_fallback"] = True
    tj["decoder"] = {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
        ],
    }
    tj_path.write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")

    pruned_fast = PreTrainedTokenizerFast(
        tokenizer_file=str(tj_path),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    pruned_fast.save_pretrained(args.out_dir)
    reloaded = AutoTokenizer.from_pretrained(args.out_dir)

    (args.out_dir / "kept_ids.json").write_text(
        json.dumps(
            {
                "base_model": args.base_model,
                "train_source": str(args.train_jsonl),
                "orig_vocab_size": orig_vocab,
                "pruned_vocab_size": len(kept_ids),
                "kept_ids": kept_ids,
            }
        ),
        encoding="utf-8",
    )

    tests = [
        "<norm> bsk gw ga bs dtg krn lg sibuk bgt sm kerjaan, maaf yaa",
        "Total Rp 150.000 transfer ke BCA 1234567890 jam 14.30 WIB resi #TKT-5519 +62 800-0100-5599 😂🫡🫠",
        "kirim CV dalam format PDF ke hr@example.id dgn subjek DEV-2026-JKT",
        "SELECT id, status FROM orders WHERE amount >= 150000;",
    ]
    print(f"Saved pruned tokenizer to {args.out_dir} (class={type(reloaded).__name__}, len={len(reloaded)})")
    for s in tests:
        f_ids = reloaded.encode(s)
        s_ids = pruned_slow.encode(s)
        f_dec = reloaded.decode(f_ids, skip_special_tokens=True)
        assert f_ids == s_ids, f"Fast vs Slow ID mismatch on {s!r}"
        assert reloaded.unk_token_id not in f_ids, f"Unexpected <unk> on {s!r}"
        assert f_dec == s, f"Roundtrip failed: {s!r} -> {f_dec!r}"

    if args.verify_parity:
        parity = verify_pretrained_parity(args.out_dir)
        print("PARITY CHECK:", json.dumps(parity, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

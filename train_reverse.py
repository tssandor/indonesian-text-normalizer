"""Step 3b: Reverse Back-Translation Generator (`formal -> messy texting`).

Fine-tunes `google/byt5-small` on reversed MIT `STIF-Indonesia` `train` (detokenized,
with realistic entity instantiations for `xxx*xxx` placeholders), then samples realistic
informal variants for ~15k–20k clean FineWeb-2 Indonesian sentences and filters out
length-drifting or entity-corrupting generations.

Runs on Colab via:
    SCRIPT=train_reverse.py DOWNLOAD_MODEL=0 ./colab_run.sh A100,G4,L4 rev-bt-v1 --epochs 8 --num-generate 18000
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup

from metrics import compute_entity_preservation, extract_entities

DATA_DIR = Path("/content/data")
RUNS_DIR = Path("/content/runs")


def detokenize_moses(text: str) -> str:
    s = re.sub(r"\s+([.,!?;:])", r"\1", text)
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r'"\s+([^"]+?)\s+"', r'"\1"', s)
    s = re.sub(r"\(\s+([^)]+?)\s+\)", r"(\1)", s)
    return re.sub(r"\s+", " ", s).strip()


def instantiate_placeholders(src: str, tgt: str, rng: random.Random) -> tuple[str, str]:
    """Replace STIF xxx*xxx tokens consistently in source & target with realistic values."""
    pools = {
        "xxxnumberxxx": lambda: str(rng.choice([2, 3, 4, 5, 7, 10, 12, 15, 20, 24, 30, 50, 100])),
        "xxxuserxxx": lambda: rng.choice(["@cs_toko", "@admin_id", "@gojekindonesia", "@telkomsel", "@pln_123", "@kai121"]),
        "xxxphonexxx": lambda: f"08{rng.randint(11,59)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}",
        "xxxdatexxx": lambda: f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/2026",
        "xxxpercentxxx": lambda: f"{rng.choice([5, 10, 15, 20, 25, 30, 50])}%",
        "xxxtimexxx": lambda: f"{rng.randint(7,21):02d}.{rng.choice(['00', '15', '30', '45'])}",
        "xxxmoneyxxx": lambda: f"Rp {rng.choice(['25.000', '50.000', '75.000', '100.000', '150.000', '250.000'])}",
        "xxxemailxxx": lambda: rng.choice(["cs@layanan.id", "bantuan@toko.co.id", "admin@kirim.id"]),
    }
    for ph, gen in pools.items():
        while ph in src or ph in tgt:
            val = gen()
            src = src.replace(ph, val, 1)
            tgt = tgt.replace(ph, val, 1)
    return src, tgt


class Seq2SeqDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.pairs[idx]


def make_collate(tokenizer, max_len: int = 280):
    def collate(batch: list[tuple[str, str]]):
        srcs = [b[0] for b in batch]
        tgts = [b[1] for b in batch]
        model_inputs = tokenizer(srcs, max_length=max_len, truncation=True, padding=True, return_tensors="pt")
        labels = tokenizer(text_target=tgts, max_length=max_len, truncation=True, padding=True, return_tensors="pt")["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        model_inputs["labels"] = labels
        return model_inputs

    return collate


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--model-id", default="google/byt5-small")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--num-generate", type=int, default=18000)
    p.add_argument("--gen-batch-size", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = RUNS_DIR / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    # 1. Load STIF-train (MIT) and reverse (formal -> informal)
    stif_rows = [json.loads(l) for l in (DATA_DIR / "stif_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs: list[tuple[str, str]] = []
    for r in stif_rows:
        for _ in range(2):
            src_inf, tgt_for = instantiate_placeholders(
                detokenize_moses(r["source"]),
                detokenize_moses(r["target"]),
                rng,
            )
            # Capitalize formal input naturally so it matches clean FineWeb-2 sentences
            if tgt_for:
                tgt_for = tgt_for[0].upper() + tgt_for[1:]
            pairs.append((f"<informal> {tgt_for}", src_inf))

    print(f"Reverse training pairs: {len(pairs)} (from {len(stif_rows)} STIF-train MIT rows)", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_id, torch_dtype=dtype).to(device)

    ds = Seq2SeqDataset(pairs)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=make_collate(tokenizer))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)

    t0 = time.time()
    model.train()
    for ep in range(1, args.epochs + 1):
        loss_sum = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(out.loss.item())
        print(f"epoch {ep}/{args.epochs} loss={loss_sum/len(loader):.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    # 2. Load clean FineWeb-2 Indonesian sentences and back-translate -> messy informal
    fw_path = DATA_DIR / "fineweb_id_clean.jsonl"
    fw_rows = [json.loads(l) for l in fw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(fw_rows)
    selected = fw_rows[: args.num_generate]
    # Sort by byte length for fast batched generation
    selected.sort(key=lambda r: len(r["text"].encode("utf-8")))

    model.eval()
    bt_path = out_dir / "backtrans_pairs.jsonl"
    kept = 0
    dropped = {"ratio": 0, "identical": 0, "entity": 0, "empty": 0}
    t_gen = time.time()

    with bt_path.open("w", encoding="utf-8") as fout, torch.inference_mode():
        for off in range(0, len(selected), args.gen_batch_size):
            batch_rows = selected[off : off + args.gen_batch_size]
            inputs_txt = [f"<informal> {r['text']}" for r in batch_rows]
            enc = tokenizer(inputs_txt, max_length=256, truncation=True, padding=True, return_tensors="pt").to(device)
            max_b = max(len(r["text"].encode("utf-8")) for r in batch_rows)
            gen_ids = model.generate(
                **enc,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.92,
                max_new_tokens=min(240, int(max_b * 1.15) + 16),
            )
            preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for r, pred in zip(batch_rows, preds):
                clean = r["text"]
                messy = re.sub(r"\s+", " ", pred).strip()
                if not messy or len(messy) < 12:
                    dropped["empty"] += 1
                    continue
                ratio = len(messy) / max(1, len(clean))
                if not (0.50 <= ratio <= 1.25):
                    dropped["ratio"] += 1
                    continue
                if messy.lower().rstrip(".") == clean.lower().rstrip("."):
                    dropped["identical"] += 1
                    continue
                if extract_entities(clean):
                    ef = compute_entity_preservation([clean], [messy])
                    if ef["entity_preservation_pct"] < 100.0:
                        dropped["entity"] += 1
                        continue
                fout.write(
                    json.dumps(
                        {
                            "id": f"bt_{r['id']}",
                            "source": messy,
                            "target": clean,
                            "mode": "formal",
                            "domain": r.get("domain", "unknown"),
                            "layer": "2b_backtrans",
                            "license": "ODC-By-1.0+MIT",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1
            if (off // args.gen_batch_size) % 20 == 0:
                print(
                    f"gen {off + len(batch_rows)}/{len(selected)} kept={kept} dropped={dropped} elapsed={time.time()-t_gen:.1f}s",
                    flush=True,
                )

    summary = {
        "run": args.run,
        "train_pairs": len(pairs),
        "attempted_generate": len(selected),
        "kept": kept,
        "dropped": dropped,
        "total_sec": round(time.time() - t0, 1),
    }
    (out_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

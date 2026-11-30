"""Baseline #2: Zero-shot Off-the-Shelf Small Open LLM Baseline (Qwen3-0.6B & Qwen3-1.7B).

Evaluates zero-shot Qwen3-0.6B and Qwen3-1.7B (Apache-2.0) on all 4 frozen held-out
eval slices on Colab via vLLM so we have an honest comparison against small general LLMs.

Usage on Colab:
    SCRIPT=eval_llm_baseline.py SETUP=colab_gen_setup.ipy DOWNLOAD_MODEL=0 ./colab_run.sh L4,A100,G4 llm-baselines
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from metrics import evaluate_predictions

DATA_DIR = Path("/content/data")
RUNS_DIR = Path("/content/runs")

PROMPT_NORM = (
    "Ubah pesan teks Bahasa Indonesia informal berikut menjadi Bahasa Indonesia yang bersih dan mudah dibaca. "
    "Uraikan singkatan, reduplikasi angka 2 (org2 -> orang-orang), kata tergabung (gatau -> tidak tahu), dan huruf berulang, "
    "tetapi PERTAHANKAN gaya santai/kata ganti santai (gue, lu, aku, lagi, banget, sama) dan PERTAHANKAN kata Bahasa Inggris apa adanya. "
    "Jangan pernah mengubah angka, harga Rp, jam, nomor telepon, kode pesanan, URL, email, @akun, alamat, atau nama. "
    "Jika teks sudah bersih atau berbahasa Inggris penuh, kembalikan persis sama. Jawab HANYA teks hasil normalisasi tanpa penjelasan."
)

PROMPT_FORMAL = (
    "Ubah pesan teks Bahasa Indonesia informal berikut menjadi Bahasa Indonesia baku (formal). "
    "Uraikan semua singkatan, ubah kata ganti santai (gw/gue/aku -> saya, lu -> Anda/kamu), dan ubah kata tidak baku (bgt -> sangat, lg -> sedang, ga/gk -> tidak). "
    "Jangan pernah mengubah angka, harga Rp, jam, nomor telepon, kode pesanan, URL, email, @akun, alamat, atau nama. "
    "Jika teks sudah baku atau berbahasa Inggris penuh, kembalikan persis sama. Jawab HANYA teks hasil normalisasi tanpa penjelasan."
)


def detokenize_moses(text: str) -> str:
    s = re.sub(r"\s+([.,!?;:])", r"\1", text)
    s = re.sub(r"([A-Za-z])\s*-\s*([A-Za-z])", r"\1-\2", s)
    s = re.sub(r'"\s+([^"]+?)\s+"', r'"\1"', s)
    s = re.sub(r"\(\s+([^)]+?)\s+\)", r"(\1)", s)
    return re.sub(r"\s+", " ", s).strip()


def clean_llm_output(text: str) -> str:
    # Strip any accidental thinking block or quotes/newlines
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    out = lines[0] if lines else ""
    if len(out) >= 2 and out[0] == '"' and out[-1] == '"':
        out = out[1:-1].strip()
    return re.sub(r"\s+", " ", out).strip()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def eval_model(model_id: str, out_dir: Path) -> dict:
    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(model=model_id, max_model_len=1024, gpu_memory_utilization=0.85, trust_remote_code=True)
    tok = llm.get_tokenizer()
    sampling = SamplingParams(temperature=0.0, max_tokens=200)

    def run_rows(rows: list[dict], mode_override: str | None = None) -> list[str]:
        prompts = []
        for r in rows:
            m = mode_override or r["mode"]
            sys_p = PROMPT_FORMAL if m == "formal" else PROMPT_NORM
            msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": r["source"]}]
            try:
                p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompts.append(p_txt)
        outs = llm.generate(prompts, sampling)
        return [clean_llm_output(o.outputs[0].text if o.outputs else "") for o in outs]

    eval_dir = DATA_DIR / "eval" if (DATA_DIR / "eval").is_dir() else DATA_DIR
    slug = model_id.split("/")[-1].lower().replace(".", "_")
    res_all: dict = {"model": model_id, "slices": {}}

    stif_rows = load_jsonl(eval_dir / "test_stif_real.jsonl")
    stif_preds = run_rows(stif_rows, mode_override="formal")
    stif_res = evaluate_predictions(stif_rows, stif_preds)
    stif_res["detokenized"] = evaluate_predictions(
        [{**r, "target": detokenize_moses(r["target"])} for r in stif_rows],
        [detokenize_moses(p) for p in stif_preds],
    )
    res_all["slices"]["test_stif_real"] = stif_res
    (out_dir / f"predictions_{slug}_stif.jsonl").write_text(
        "\n".join(json.dumps({**r, "pred": p}, ensure_ascii=False) for r, p in zip(stif_rows, stif_preds)) + "\n",
        encoding="utf-8",
    )

    for sname in ("test_ambiguous_shorthand", "test_whatsapp_jaksel", "test_fidelity_and_identity"):
        rows = load_jsonl(eval_dir / f"{sname}.jsonl")
        preds = run_rows(rows)
        sres = {"overall": evaluate_predictions(rows, preds)}
        for m in ("norm", "formal"):
            sr = [r for r in rows if r["mode"] == m]
            sp = [p for r, p in zip(rows, preds) if r["mode"] == m]
            if sr:
                sres[m] = evaluate_predictions(sr, sp)
        res_all["slices"][sname] = sres
        (out_dir / f"predictions_{slug}_{sname}.jsonl").write_text(
            "\n".join(json.dumps({**r, "pred": p}, ensure_ascii=False) for r, p in zip(rows, preds)) + "\n",
            encoding="utf-8",
        )

    res_all["elapsed_sec"] = round(time.time() - t0, 1)
    del llm
    return res_all


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--models", nargs="+", default=["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"])
    args = p.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    out_dir = RUNS_DIR / args.run
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for mid in args.models:
        print(f"=== Evaluating zero-shot {mid} ===", flush=True)
        results[mid] = eval_model(mid, out_dir)
        print(json.dumps(results[mid], indent=2, ensure_ascii=False), flush=True)

    (out_dir / "run.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DONE LLM BASELINES", flush=True)


if __name__ == "__main__":
    main()

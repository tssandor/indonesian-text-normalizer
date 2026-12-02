"""Hugging Face Space Demo — MerahModels Indonesian Texting Normalizer (Dual-Mode).

Side-by-side `<norm>` (Clean Readable Indonesian) vs. `<formal>` (Standard Bahasa Baku)
interactive demo powered by ONNX Runtime CPU inference.

Run locally:
    uv run --extra eval --extra demo python app.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import gradio as gr

from normalizer import IndonesianNormalizer

ROOT = Path(__file__).resolve().parent
DEFAULT_HF_REPO = "tssandor/indonesian-text-normalizer"


def _resolve_model_path() -> str:
    env_path = os.environ.get("MERAH_MODEL_PATH")
    if env_path:
        return env_path
    for cand in (
        ROOT / "runs" / "v05-mt5-small-pruned" / "onnx_int8",
        ROOT / "release" / "indonesian-text-normalizer",
    ):
        if (
            (cand / "encoder_model.onnx").is_file()
            or (cand / "onnx" / "encoder_model.onnx").is_file()
            or (cand / "model.safetensors").is_file()
        ):
            return str(cand)
    return DEFAULT_HF_REPO


MODEL_PATH = _resolve_model_path()

_NORM: IndonesianNormalizer | None = None


def get_normalizer() -> IndonesianNormalizer:
    global _NORM
    if _NORM is None:
        _NORM = IndonesianNormalizer(MODEL_PATH, num_threads=4)
    return _NORM


EXAMPLES = [
    ["bsk gw ga bs mampir k bengkel krn lg ribet bgt sm pindahan, maaf yaa"],
    ["literally msh nunggu review design dr tim product nih, otw balik 🚗💨🙏"],
    ["bkn sy yg bkn kesalahan invoice itu, tlg cek ulang resi JNE90817263 ya kak"],
    ["cicilan ruko Rp 12jt udah sy transfer k BNI 009988776655 a.n. Ratna Kusuma"],
    ["sm peserta udah hadir, sm acaranya lancar ya pak, pulang sm rekan kerja"],
    ["TOLONG CEK PESANAN SY KRN BLM SAMPE D RUMAH"],
    ["SELECT order_id, status FROM shipments WHERE weight_kg <= 25;"],
    ["Please confirm the revised shipping schedule before 4 PM tomorrow."],
]


def run_dual_mode(text: str) -> tuple[str, str, str]:
    if not text or not text.strip():
        return "", "", ""
    norm = get_normalizer()
    t0 = time.perf_counter()
    out_norm = norm.normalize(text, mode="norm")
    t1 = time.perf_counter()
    out_formal = norm.normalize(text, mode="formal")
    t2 = time.perf_counter()
    timing = f"<norm>: {(t1 - t0) * 1000:.0f} ms | <formal>: {(t2 - t1) * 1000:.0f} ms (CPU ONNX)"
    return out_norm, out_formal, timing


with gr.Blocks(title="MerahModels — Indonesian Texting Normalizer") as demo:
    gr.Markdown(
        "# MerahModels — Indonesian Texting Normalizer (`<norm>` vs. `<formal>`)\n"
        "Apache-2.0, CPU/ONNX dual-mode normalizer for messy Indonesian WhatsApp/marketplace/Jaksel texting."
    )
    inp = gr.Textbox(
        label="Messy Indonesian Input",
        placeholder="e.g. bsk gw ga bs mampir k bengkel krn lg ribet bgt sm pindahan, maaf yaa",
        lines=3,
    )
    btn = gr.Button("Normalize Both Modes", variant="primary")
    with gr.Row():
        out_n = gr.Textbox(label="<norm> Clean Readable Indonesian (keeps casual tone & English)", lines=3)
        out_f = gr.Textbox(label="<formal> Standard Bahasa Baku", lines=3)
    meta = gr.Textbox(label="Latency", interactive=False)

    btn.click(run_dual_mode, inputs=[inp], outputs=[out_n, out_f, meta])
    inp.submit(run_dual_mode, inputs=[inp], outputs=[out_n, out_f, meta])
    gr.Examples(examples=EXAMPLES, inputs=[inp])


if __name__ == "__main__":
    demo.launch()

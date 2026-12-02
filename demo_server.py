"""Minimal local web test page for MerahModels — Indonesian Texting Normalizer.

Serves a self-contained two-textbox UI (Original Text -> Reconstructed Text) backed
by local ONNX Runtime CPU inference (`IndonesianNormalizer`), with zero external web
framework or CDN dependencies.

Usage:
    uv run --extra eval python demo_server.py
    uv run --extra eval python demo_server.py --port 8785 --threads 4
    uv run --extra eval python demo_server.py --model tssandor/indonesian-text-normalizer
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time

from normalizer import IndonesianNormalizer

ROOT = Path(__file__).resolve().parent
DEFAULT_HF_REPO = "tssandor/indonesian-text-normalizer"


def _has_local_weights(cand: Path) -> bool:
    return (
        (cand / "encoder_model.onnx").is_file()
        or (cand / "onnx" / "encoder_model.onnx").is_file()
        or (cand / "model.safetensors").is_file()
    )


def resolve_default_model() -> str:
    env_path = os.environ.get("MERAH_MODEL_PATH")
    if env_path:
        return env_path
    for cand in (
        ROOT / "runs" / "v05-mt5-small-pruned" / "onnx_int8",
        ROOT / "release" / "indonesian-text-normalizer",
    ):
        if _has_local_weights(cand):
            return str(cand)
    return DEFAULT_HF_REPO


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MerahModels — Indonesian Texting Normalizer</title>
  <style>
    :root {
      --bg: #f7f8fa;
      --card: #ffffff;
      --border: #d8dee6;
      --text: #141923;
      --muted: #5a6577;
      --accent: #b91c1c;
      --accent-hover: #991b1b;
      --chip-bg: #eef1f5;
      --chip-hover: #e2e7ef;
      --radius: 10px;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 28px 20px 44px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .wrap {
      max-width: 1040px;
      margin: 0 auto;
    }
    header {
      margin-bottom: 18px;
    }
    h1 {
      margin: 0 0 6px;
      font-size: 1.45rem;
      letter-spacing: -0.01em;
    }
    .sub {
      margin: 0;
      color: var(--muted);
      font-size: 0.94rem;
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin: 18px 0 14px;
    }
    .mode-group {
      display: inline-flex;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 3px;
      gap: 3px;
    }
    .mode-btn {
      border: 0;
      background: transparent;
      color: var(--muted);
      padding: 7px 13px;
      border-radius: 6px;
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
    }
    .mode-btn.active {
      background: var(--accent);
      color: #fff;
    }
    .right-controls {
      display: flex;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
    }
    label.guard {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.88rem;
      color: var(--muted);
      cursor: pointer;
      user-select: none;
    }
    .primary {
      background: var(--accent);
      color: #fff;
      border: 0;
      border-radius: 8px;
      padding: 9px 18px;
      font-size: 0.92rem;
      font-weight: 600;
      cursor: pointer;
    }
    .primary:hover { background: var(--accent-hover); }
    .primary:disabled { opacity: 0.55; cursor: wait; }
    .grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }
    @media (max-width: 760px) {
      .grid { grid-template-columns: 1fr; }
    }
    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .panel-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .panel-label {
      font-size: 0.84rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }
    .small-btn {
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--muted);
      border-radius: 6px;
      padding: 3px 9px;
      font-size: 0.78rem;
      cursor: pointer;
    }
    .small-btn:hover { color: var(--text); border-color: #aeb8c5; }
    textarea {
      width: 100%;
      min-height: 210px;
      resize: vertical;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      font-family: inherit;
      font-size: 1rem;
      line-height: 1.55;
      color: var(--text);
      background: #fcfcfd;
    }
    textarea:focus {
      outline: 2px solid rgba(185, 28, 28, 0.22);
      border-color: var(--accent);
      background: #fff;
    }
    textarea[readonly] {
      background: #fafbfc;
    }
    .meta {
      margin-top: 10px;
      font-size: 0.84rem;
      color: var(--muted);
      min-height: 1.3em;
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
    }
    .meta .err { color: #b91c1c; font-weight: 600; }
    .examples {
      margin-top: 20px;
    }
    .examples-title {
      font-size: 0.82rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin-bottom: 8px;
    }
    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .chip {
      border: 1px solid var(--border);
      background: var(--chip-bg);
      color: var(--text);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 0.84rem;
      cursor: pointer;
      text-align: left;
    }
    .chip:hover { background: var(--chip-hover); }
    kbd {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.78em;
      background: #eef1f5;
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 1px 5px;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>MerahModels — Indonesian Texting Normalizer</h1>
      <p class="sub">Local CPU ONNX test page &middot; paste messy Indonesian texting on the left and inspect the reconstructed output on the right (<kbd>Cmd/Ctrl</kbd>+<kbd>Enter</kbd>).</p>
    </header>

    <div class="controls">
      <div class="mode-group" role="radiogroup" aria-label="Normalization mode">
        <button type="button" class="mode-btn active" data-mode="norm">&lt;norm&gt; Clean Casual</button>
        <button type="button" class="mode-btn" data-mode="formal">&lt;formal&gt; Bahasa Baku</button>
      </div>
      <div class="right-controls">
        <label class="guard" title="Deterministic entity/URL/currency/code protection and chunking">
          <input type="checkbox" id="guardToggle" checked />
          Safety guard
        </label>
        <button type="button" class="primary" id="runBtn">Reconstruct</button>
      </div>
    </div>

    <div class="grid">
      <div class="panel">
        <div class="panel-head">
          <span class="panel-label">Original Text</span>
          <button type="button" class="small-btn" id="clearBtn">Clear</button>
        </div>
        <textarea id="source" placeholder="Type or paste messy Indonesian texting here...&#10;e.g. bsk gw ga bs mampir k bengkel krn lg ribet bgt sm pindahan, maaf yaa">bsk gw ga bs mampir k bengkel krn lg ribet bgt sm pindahan, maaf yaa</textarea>
      </div>

      <div class="panel">
        <div class="panel-head">
          <span class="panel-label">Reconstructed Text</span>
          <button type="button" class="small-btn" id="copyBtn">Copy</button>
        </div>
        <textarea id="output" readonly placeholder="Reconstructed Indonesian text will appear here..."></textarea>
      </div>
    </div>

    <div class="meta">
      <span id="status">Ready.</span>
      <span id="modelInfo"></span>
    </div>

    <div class="examples">
      <div class="examples-title">Try an example</div>
      <div class="chips" id="chips"></div>
    </div>
  </div>

  <script>
    const EXAMPLES = [
      { label: "WhatsApp shorthand", text: "bsk gw ga bs mampir k bengkel krn lg ribet bgt sm pindahan, maaf yaa" },
      { label: "3-way 'sm' disambiguation", text: "sm peserta udah hadir, sm acaranya lancar ya pak, pulang sm rekan kerja" },
      { label: "Dual 'bkn' + tracking ID", text: "bkn sy yg bkn kesalahan invoice itu, tlg cek ulang resi JNE90817263 ya kak" },
      { label: "Jaksel + emojis", text: "literally msh nunggu review design dr tim product nih, otw balik 🚗💨🙏" },
      { label: "Payment + voucher + plate", text: "CEK PLAT AB 4321 HR YA KAK, PAKE KODE VOUCHER BSK utk diskon -Rp 20.000" },
      { label: "ALL-CAPS shouting", text: "TOLONG CEK PESANAN SY KRN BLM SAMPE D RUMAH" },
      { label: "SQL pass-through", text: "SELECT order_id, status FROM shipments WHERE weight_kg <= 25;" }
    ];

    let currentMode = "norm";
    const sourceEl = document.getElementById("source");
    const outputEl = document.getElementById("output");
    const statusEl = document.getElementById("status");
    const modelInfoEl = document.getElementById("modelInfo");
    const runBtn = document.getElementById("runBtn");
    const guardEl = document.getElementById("guardToggle");

    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentMode = btn.dataset.mode;
        if (sourceEl.value.trim()) reconstruct();
      });
    });

    const chipsEl = document.getElementById("chips");
    EXAMPLES.forEach((ex) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      b.textContent = ex.label;
      b.addEventListener("click", () => {
        sourceEl.value = ex.text;
        reconstruct();
      });
      chipsEl.appendChild(b);
    });

    document.getElementById("clearBtn").addEventListener("click", () => {
      sourceEl.value = "";
      outputEl.value = "";
      statusEl.textContent = "Cleared.";
      sourceEl.focus();
    });

    document.getElementById("copyBtn").addEventListener("click", async () => {
      if (!outputEl.value) return;
      try {
        await navigator.clipboard.writeText(outputEl.value);
        statusEl.textContent = "Copied reconstructed text to clipboard.";
      } catch {
        outputEl.select();
        document.execCommand("copy");
        statusEl.textContent = "Copied.";
      }
    });

    async function reconstruct() {
      const text = sourceEl.value;
      if (!text.trim()) {
        outputEl.value = "";
        statusEl.textContent = "Enter some text first.";
        return;
      }
      runBtn.disabled = true;
      statusEl.textContent = "Reconstructing...";
      try {
        const res = await fetch("/api/normalize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, mode: currentMode, guard: guardEl.checked })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
        outputEl.value = data.text;
        const notes = [];
        notes.push(`<${data.mode}>`);
        notes.push(`${data.e2e_ms.toFixed(1)} ms e2e (${data.gen_ms.toFixed(1)} ms gen)`);
        notes.push(`${data.chunks} chunk${data.chunks === 1 ? "" : "s"}`);
        if (data.bypassed_chunks > 0) notes.push(`${data.bypassed_chunks} bypassed`);
        if (data.fell_back_chunks > 0) notes.push(`${data.fell_back_chunks} guard fallback (${data.fallback_reasons.join(", ")})`);
        statusEl.textContent = notes.join(" · ");
      } catch (err) {
        statusEl.innerHTML = `<span class="err">Error: ${String(err.message || err)}</span>`;
      } finally {
        runBtn.disabled = false;
      }
    }

    runBtn.addEventListener("click", reconstruct);
    sourceEl.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        reconstruct();
      }
    });

    fetch("/health")
      .then((r) => r.json())
      .then((h) => {
        modelInfoEl.textContent = `Model: ${h.model} (${h.backend.toUpperCase()}, ${h.threads} threads)`;
        reconstruct();
      })
      .catch(() => {});
  </script>
</body>
</html>
"""


class NormalizerPool:
    """Thread-safe wrapper caching guarded & unguarded normalizers over a single ONNX session."""

    def __init__(self, model_id_or_dir: str, num_threads: int) -> None:
        self.model_id_or_dir = model_id_or_dir
        self.num_threads = num_threads
        self._lock = threading.Lock()
        self.normalizer = IndonesianNormalizer(model_id_or_dir, num_threads=num_threads, guard_entities=True)

    def run(self, text: str, mode: str, guard: bool) -> dict:
        with self._lock:
            prev_guard = self.normalizer.guard_entities
            self.normalizer.guard_entities = bool(guard)
            t0 = time.perf_counter()
            try:
                meta = self.normalizer.normalize_with_meta(text, mode=mode)  # type: ignore[arg-type]
            finally:
                self.normalizer.guard_entities = prev_guard
            e2e_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "text": meta.text,
            "mode": meta.mode,
            "e2e_ms": round(e2e_ms, 2),
            "gen_ms": round(meta.gen_ms, 2),
            "chunks": meta.chunks,
            "bypassed_chunks": meta.bypassed_chunks,
            "fell_back_chunks": meta.fell_back_chunks,
            "fallback_reasons": meta.fallback_reasons,
        }


def make_handler(pool: NormalizerPool) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/health":
                self._send_json(
                    {
                        "status": "ok",
                        "model": pool.model_id_or_dir,
                        "backend": pool.normalizer.backend,
                        "threads": pool.num_threads,
                    }
                )
            else:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/normalize":
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 200_000:
                    raise ValueError("Request body must be between 1 and 200,000 bytes")
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                text = data.get("text", "")
                mode = data.get("mode", "norm")
                guard = bool(data.get("guard", True))
                if not isinstance(text, str):
                    raise ValueError("`text` must be a string")
                if mode not in ("norm", "formal"):
                    raise ValueError("`mode` must be 'norm' or 'formal'")
                result = pool.run(text, mode=mode, guard=guard)
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    return Handler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Local two-textbox test page for MerahModels Indonesian Texting Normalizer")
    parser.add_argument("--model", default=resolve_default_model(), help="Local model dir or Hugging Face repo ID")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8785, help="Bind port (default: 8785)")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op CPU threads (default: 4)")
    args = parser.parse_args()

    print(f"Loading model from {args.model} ({args.threads} threads)...", flush=True)
    pool = NormalizerPool(args.model, num_threads=args.threads)
    # Warm up ONNX session once so the first browser click is instant
    pool.run("bsk sy ga bs dtg", mode="norm", guard=True)

    server = ReusableThreadingHTTPServer((args.host, args.port), make_handler(pool))
    print(f"Test page ready at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

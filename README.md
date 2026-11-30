# MerahModels — Indonesian Texting Normalizer

An **Apache-2.0**, CPU/ONNX **dual-mode normalizer** for messy Indonesian texting (*bahasa gaul / alay / WhatsApp / marketplace / Jaksel code-switching*).

Text in, clean Indonesian out — no prompt, no LLM API latency: **`~23 ms` p50** on an idle Apple Silicon laptop CPU (`36.1 ms` p50 gen / `36.0 ms` e2e under shared CPU load; `int8` ONNX with KV-cache, `4` threads), **`+3.15 chrF++ / +6.06 BLEU`** (`bootstrap win rate = 1.0000` over 5,000 resamples) over the MIT regex+dict baseline on untouched human `STIF-Indonesia` `test`, and on the 460-item holdout suite (`data/eval_blind/`): **`92.63%`** shorthand disambiguation (`176/190`), **`100.0%`** strict verbatim entity preservation (`194/194`, `0` unexpected additions; `93.81%` raw unguarded), and **`0.00%`** exact-string identity false-edit rate (`0/70`; `12.86%` raw unguarded).

## Published Model & Benchmark (Hugging Face)

- **Model (PyTorch + `int8` ONNX):** [`tssandor/indonesian-text-normalizer`](https://huggingface.co/tssandor/indonesian-text-normalizer) — Apache-2.0, `69.23M` params, `160.22 MiB` (`168.01 MB`) `int8` ONNX in `onnx/` + PyTorch `model.safetensors` at root (see [`MODEL_CARD.md`](MODEL_CARD.md))
- **Benchmark (`1,084` Apache-2.0 items):** [`tssandor/indonesian-text-normalizer-bench`](https://huggingface.co/datasets/tssandor/indonesian-text-normalizer-bench) — `460` frozen `holdout` + `624` legacy `dev` items (see [`DATASET_CARD.md`](DATASET_CARD.md))

## Dual-Mode Contract

Prefix any input with `<norm> ` or `<formal> ` (ordinary text prefixes tokenized into 3 subword pieces; handled automatically by [`IndonesianNormalizer`](normalizer.py)):

| Mode | Purpose | Fresh Non-Eval Input | Real Output (`v05-mt5-small-pruned`, int8 ONNX, guarded) |
|---|---|---|---|
| `<norm>` | **Clean Readable Indonesian** — expands shorthand, `2`-reduplications, merged words, and stretched letters; keeps casual tone & intentional English (*Jaksel*) | `bsk gw ga bs mampir k bengkel krn lg ribet bgt sm pindahan, maaf yaa` | `Besok gue tidak bisa mampir ke bengkel karena sedang ribet banget sama pindahan, maaf ya` |
| `<formal>` | **Standard *Bahasa Baku*** — formal register matching `STIF-Indonesia` | `bsk gw ga bs mampir k bengkel krn lg ribet bgt sm pindahan, maaf yaa` | `Besok saya tidak dapat mampir ke bengkel karena sedang sangat rumit dengan pindahan, mohon maaf` |
| `<norm>` | **3-way `sm` disambiguation in one message** | `sm peserta udah hadir, sm acaranya lancar ya pak, pulang sm rekan kerja` | `Semua peserta sudah hadir, semoga acaranya lancar ya Pak, pulang dengan rekan kerja` |
| `<formal>` | **Dual `bkn` + tracking ID fidelity** | `bkn sy yg bkn kesalahan invoice itu, tlg cek ulang resi JNE90817263 ya kak` | `Bukan saya yang menyebabkan kesalahan invoice tersebut, mohon periksa ulang resi JNE90817263 ya, Kak` |
| `<norm>` | **Jaksel code-switching + verbatim emojis** | `literally msh nunggu review design dr tim product nih, otw balik 🚗💨🙏` | `Literally masih nunggu review design dari tim product nih, otw balik 🚗💨🙏` |
| `<norm>` | **ALL-CAPS shouting normalization** | `TOLONG CEK PESANAN SY KRN BLM SAMPE D RUMAH` | `Mohon cek pesanan saya karena belum sampai di rumah` |
| `<norm>` / `<formal>` | **Clean SQL identity pass-through** | `SELECT order_id, status FROM shipments WHERE weight_kg <= 25;` | `SELECT order_id, status FROM shipments WHERE weight_kg <= 25;` *(bypass)* |

*(All showcase examples above were authored outside `data/eval/`, `data/eval_blind/`, and all prompt templates.)*

## Benchmark Results

Every row below is evaluated identically with strict [`metrics.py`](metrics.py) (source-aware disambiguation, whole-span + signed/suffix currency + combined time-of-day/timezone + universal alphanumeric code + multiplicity + unexpected-addition entity fidelity, exact-string NFC identity false-edit rate) at `4` CPU threads (`verify_onnx_eval.py`). Both **guarded `IndonesianNormalizer`** (recommended production API) and **raw unguarded ONNX** are reported side-by-side. Generation-only latency (`gen`) excludes `0.0 ms` bypassed calls; end-to-end latency (`e2e`) reports all calls with bypassed counts noted explicitly.

### 1. Holdout Suite (`data/eval_blind/`, 460 Calls = 230 Sources × 2 Modes)

Frozen read-only (`0o444`, [`BLIND_MANIFEST.json`](data/eval_blind/BLIND_MANIFEST.json)) **prior to `v05` training** and physically excluded from the Colab training upload. Covers all **19** ambiguous shorthand keys (gold self-check: `189/190`) plus ALL-CAPS, Title-Case, emojis, 360–520 char paragraphs, extreme amounts (`Rp 100000000000`, `$180.49`), full-width URLs, NFKC symbols (`m²`, `½`, `™`, `<s>50rb</s>`), and SQL/CLI/indented code/Arabic identity cases.

> **Holdout independence disclosure:** `blind_ambiguous` (`190`) and `blind_whatsapp_jaksel` (`130`) are freshly authored unseen contexts (`v05` scores `176/190 = 92.63%`, `1` item above the `92.0%` ship bar; source-cluster 95% CI `[87.37%, 96.84%]`, fp32 `92.11%`). `blind_fidelity_and_identity` (`140`) shares procedural generator families with `build_v5_package.py`, `2` of its `35` identity sources also appear in wrapper unit tests (`tests/test_normalizer.py`), and `16` identity sources (`32` of `70` identity calls; `38` generated) are handled by the conservative wrapper bypass. `build_v5_package.py` read `data/eval_blind/` solely for pre-training decontamination. Benchmark `0.00%` false-edit reflects this identity slice and does not guarantee `0%` edits on arbitrary out-of-domain casual English or markup.

| System (`4` CPU threads) | Params | ONNX Size (`MiB` / `MB`) | Mac CPU Latency (`5–30w`, `gen` non-byp / `e2e` all) | `blind_ambiguous` (`190`, norm / formal) | `blind_wa_jaksel` `<norm>` / `<formal>` chrF++ | Jaksel EN (`79`) | Entity Canon / Verbatim (`194`, unexp) | Identity False-Edit (`70`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MIT Regex + Dict (`baseline.py`) | 0 | — | < 1 ms | 37.89% (39.0 / 36.8) | 85.53 / 54.40 | 97.47% | 91.75% / 90.72% (`4`) | 25.71% (`18/70`) |
| **`v05-mt5-small-pruned` Guarded (Default, int8)** | **69.2M** | **160.22 / 168.01** | **`36.1` gen (`418`c) / `36.0` e2e (`442`c, `24` byp; `52.3` p95)**† | **92.63%** (92.6 / 92.6) | **91.30 / 67.86** | 92.41% | **100.0% / 100.0%** (`0`) | **0.00%** (`0/70`) |
| `v05-mt5-small-pruned` Raw Unguarded (int8) | 69.2M | 160.22 / 168.01 | `22.9` gen / `23.1` e2e (`442`c, `32.9` p95) | 92.63% (92.6 / 92.6) | 90.73 / 67.33 | 92.41% | 93.81% / 93.81% (`8`)* | 12.86% (`9/70`) |
| `v05-mt5-small-pruned` Raw Unguarded (fp32) | 69.2M | 492.74 / 516.68 | `41.8` gen / `42.0` e2e (`442`c, `60.8` p95) | 92.11% (92.6 / 91.6) | 91.09 / 67.80 | 93.67% | 93.81% / 93.81% (`8`)* | 12.86% (`9/70`) |
| `v02-byt5-small` Guarded (Teacher, int8) | 300M | 666.85 / 699.24 | `219.0` gen (`418`c) / `220.2` e2e (`442`c, `24` byp; `332.4` p95)† | 91.05% (91.6 / 90.5) | 90.06 / 67.64 | **98.73%** | 100.0% / 99.48% (`0`) | **0.00%** (`0/70`) |
| `v02-byt5-small` Raw Unguarded (int8) | 300M | 666.85 / 699.24 | `159.4` gen / `162.4` e2e (`442`c, `216.8` p95) | 91.05% (91.6 / 90.5) | 77.13 / 58.10 | 94.94% | 93.30% / 92.78% (`6`) | 14.29% (`10/70`) |
| `v03-mbart-bbpe-8e3d` Guarded (Edge, int8) | 39.9M | **78.29 / 82.09** | **`20.5` gen (`418`c) / `20.6` e2e (`442`c, `24` byp; `35.5` p95)**† | 82.63% (83.2 / 82.1) | 88.75 / 62.02 | **98.73%** | **100.0% / 100.0%** (`0`) | **0.00%** (`0/70`) |
| `v03-mbart-bbpe-8e3d` Raw Unguarded (int8) | 39.9M | 78.29 / 82.09 | `13.3` gen / `13.4` e2e (`442`c, `22.4` p95) | 82.63% (83.2 / 82.1) | 77.69 / 52.29 | 96.20% | 85.57% / 85.57% (`21`) | 37.14% (`26/70`) |

*\*On raw unguarded `v05` (`182/194`), the `12` misses are `8` SentencePiece NFKC rewrites (`https://example.id/Ａ?x=①`, `45 m²`, `½`, `Studio™`), `2` lost `<s>50rb</s>` tags, and `2` dropped `40rb` replacement prices (mid-sentence drop after unmasked `<s>50rb</s>` on `blind_fid_024`). Guarded `IndonesianNormalizer` eliminates all 12 with `0` fallbacks across all `460` calls. †Refreshed guarded runs were timed under shared host CPU contention (~`23 ms` p50 for `v05`, ~`161 ms` for `v02`, ~`13 ms` for `v03` on an idle Apple Silicon laptop, matching the idle raw runs).*

### 2. Real Human `test_stif_real` (363 MIT Pairs, Untouched) & Legacy Dev / Regression Suite (`data/eval/`, 624 Items — Non-Blind)

> **Transparency note:** `test_stif_real` (`363` MIT pairs) was never used in training or model selection (one training row contains `stif_test_0312` after a greeting prefix at RapidFuzz ratio `83.67`, fixed in `build_v5_package.py` for v0.2). The other 3 slices in `data/eval/` (`624` items) are labeled **Dev / Regression (non-blind)** because `v01` error analysis informed `v02` data boosting; `v05` removed exact matches, `107` boost trigram overlaps, and `184` fuzzy leaks (`>=82`) from `data/train_pkg_v5/`.

| System (`4` CPU threads where ONNX) | Latency (`5–30w`, `gen` non-byp / `e2e` all) | `test_stif_real` Detok chrF++ / BLEU (5,000-Resample Paired Bootstrap vs Baseline) | Dev `ambiguous` (`224`) | Dev `wa_jaksel` `<norm>` / `<formal>` (EN) | Dev Entity Canon / Verbatim (`296`, unexp) | Dev Identity False-Edit (`100`) |
|---|---:|---|---:|---:|---:|---:|
| MIT Regex + Dict (`baseline.py`) | < 1 ms | `72.70 / 47.56` *(reference)* | 37.95% | 86.28 / 49.13 (97.76%) | 93.24% / 90.54% (`4`) | 12.00% (`12/100`) |
| Zero-shot `Qwen/Qwen3-0.6B` (GPU) | GPU | `46.26 / 18.43` | 9.82% | 56.83 / 38.23 (77.61%) | 96.62% / 91.22% (`12`) | 53.00% (`53/100`) |
| Zero-shot `Qwen/Qwen3-1.7B` (GPU) | GPU | `54.50 / 24.19` | 33.93% | 69.06 / 50.02 (91.04%) | 95.61% / 92.23% (`13`) | 24.00% (`24/100`) |
| **`v05-mt5-small-pruned` Guarded (int8)** | **`38.1` gen (`969`c) / `38.5` e2e (`971`c, `2` byp; `72.0` p95)**† | **`75.85 / 53.62`** (`+3.15` `[+2.26,+4.11]` / `+6.06` `[+4.44,+7.76]`, win rate `1.0000`; ci-nopunct `+1.71`, win `0.9998`) | 89.73% (`201/224`) | 90.22 / 62.55 (93.28%) | **100.0% / 100.0%** (`0`) | **0.00%** (`0/100`) |
| `v05-mt5-small-pruned` Raw (int8) | `24.0` gen / `24.2` e2e (`971`c, `45.8` p95) | `75.81 / 53.50` (`+3.11` `[+2.19,+4.09]` / `+5.94` `[+4.26,+7.69]`, win rate `1.0000`) | 89.73% (`201/224`) | 90.22 / 62.55 (93.28%) | 100.0% / 99.32% (`0`) | 1.00% (`1/100`) |
| `v02-byt5-small` Raw (int8) | `173.6` gen / `176.9` e2e (`971`c, `337.0` p95) | `73.77 / 49.42` (`+1.08` `[+0.16,+2.04]`, win `0.9902` / `+1.86` `[+0.20,+3.54]`) | 91.52% (`205/224`) | 90.43 / 65.17 (97.76%) | 99.66% / 99.66% (`0`) | 0.00% (`0/100`) |
| `v03-mbart-bbpe-8e3d` Raw (int8) | `13.2` gen / `13.4` e2e (`971`c, `23.8` p95) | `70.39 / 45.03` (`-2.31` `[-3.25,-1.31]`, win `0.0000`) | 86.61% (`194/224`) | 87.70 / 56.47 (97.01%) | 96.96% / 94.93% (`8`) | 8.00% (`8/100`) |

### Choosing a Variant
- **`v05-mt5-small-pruned` (Recommended Default):** Vocab-pruned `google/mt5-small` (`250,100 → 24,576` train-only ID+EN+ASCII+256-byte tokens, `69.23M` params, `160.22 MiB` / `168.01 MB` int8 ONNX, **`36.1 ms` p50** gen-only under load / ~`23 ms` idle on Mac CPU). Beats our 300M byte-level teacher on `test_stif_real` (`+2.08 chrF++ / +4.20 BLEU`) and holdout disambiguation (`92.63%` vs `91.05%`) while being `6.1×` faster (`219.0 / 36.1`) and `4.2×` smaller.
- **`v02-byt5-small` (Highest Jaksel English Fidelity):** Pure UTF-8 byte-level `google/byt5-small` (`300M`, `666.85 MiB` / `699.24 MB` int8 ONNX, `219.0 ms` p50 gen-only under load / `159.4 ms` idle raw). Best choice if Jaksel English preservation (`98.73%` holdout) matters more than CPU latency.
- **`v03-mbart-bbpe-8e3d` (Ultra-Fast Edge):** From-scratch Pre-LN MBart (`8 enc / 3 dec`, `39.9M`, digit-isolated 6k BBPE, `78.29 MiB` / `82.09 MB` int8 ONNX, **`20.5 ms` p50** gen-only under load / `13.3 ms` idle raw). Useful where `< 85 MB` footprint or minimal latency is paramount (trades ~10 pts of disambiguation).

## Quickstart

### Python Production API (ONNX Runtime CPU — Recommended)

Run from the repository root (`normalizer.py` + `metrics.py`). [`IndonesianNormalizer`](normalizer.py) wraps the ONNX Runtime (or PyTorch) model with sentence/newline chunking (`<= 220` chars/chunk, preserving list/blockquote prefixes), conservative pass-through for common SQL/CLI/code statements, CommonMark fenced blocks (0–3 leading spaces), pure HTML lines, and overlength tokens, verbatim masking with introducer precedence for URLs/emails/tags/signed & non-ASCII currencies/standalone ALL-CAPS codes (mixed-case text) & `kode`/`voucher`/`kupon`-introduced codes (mixed-case & ALL-CAPS shouting, incl. stacked `KODE VOUCHER BSK` and `kode voucher Hemat2`)/uppercase license plates (mixed-case text or `plat`/`nopol`/`stnk`-introduced in ALL-CAPS shouting, incl. `CEK PLAT AB 4321 HR`)/non-ASCII words/emojis/NFKC, ALL-CAPS soft-lowercasing, repetition & clause-duplication detection, and deterministic post-verification (`on_guard_failure="fallback"` or `"raise"`) for signed & prefix/suffix currencies, dates, times (with combined time-of-day + timezone), phones, case-preserved order/tracking & alphanumeric codes (`JNE90817263`, `JP1234567890`, `HEMAT50`, `123jkt`, `081234567890jkt`, `12aB`, `4G`, `HEMAT2`, `A12`), and numbers + dosage/quantity/duration units:

```python
from normalizer import IndonesianNormalizer

# Loads directly from Hugging Face Hub (`onnx/` int8 weights), or pass a local ONNX/PyTorch path:
norm = IndonesianNormalizer("tssandor/indonesian-text-normalizer", num_threads=4)

msg = "bsk gw ga bs mampir k bengkel krn lg ribet bgt sm pindahan, maaf yaa"
print(norm.normalize(msg, mode="norm"))
# Besok gue tidak bisa mampir ke bengkel karena sedang ribet banget sama pindahan, maaf ya

print(norm.normalize(msg, mode="formal"))
# Besok saya tidak dapat mampir ke bengkel karena sedang sangat rumit dengan pindahan, mohon maaf

# Inspect guard, chunking & generation-only timing metadata, or use on_guard_failure="raise":
meta = norm.normalize_with_meta(msg, mode="norm")
print(meta.chunks, meta.fell_back_chunks, meta.bypassed_chunks, f"{meta.gen_ms:.1f} ms")
```

### Local Two-Textbox Web Test Page

Launch the zero-dependency local web UI (Original Text → Reconstructed Text) backed by CPU ONNX inference:

```bash
uv run --extra eval python demo_server.py
# Open http://127.0.0.1:8785 (loads local weights if present, else tssandor/indonesian-text-normalizer)
```

### Direct `optimum.onnxruntime` (Standalone — Raw Model Without Safety Wrapper)

> **Warning:** Raw seq2seq inference works standalone with zero repository files, but omits chunking, verbatim masking, SQL/CLI/code bypass, and protected-span verification. For production workloads handling payments, URLs, or multi-sentence text, use `IndonesianNormalizer` above.

```python
import onnxruntime as ort
from optimum.onnxruntime import ORTModelForSeq2SeqLM
from transformers import AutoTokenizer

model_id = "tssandor/indonesian-text-normalizer"
sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 4
sess_opts.inter_op_num_threads = 1

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = ORTModelForSeq2SeqLM.from_pretrained(
    model_id,
    subfolder="onnx",
    provider="CPUExecutionProvider",
    session_options=sess_opts,
    encoder_file_name="encoder_model.onnx",
    decoder_file_name="decoder_model.onnx",
    decoder_with_past_file_name="decoder_with_past_model.onnx",
)

text = "bkn sy yg bkn kesalahan invoice itu, tlg cek ulang resi JNE90817263 ya kak"
cap = min(224, max(int(len(text.split()) * 3.5) + 40, int(len(text.encode("utf-8")) * 1.2) + 32))
inputs = tokenizer(f"<formal> {text}", max_length=320, truncation=True, return_token_type_ids=False, return_tensors="pt")
out_ids = model.generate(**inputs, max_new_tokens=cap, do_sample=False, num_beams=1)
print(tokenizer.decode(out_ids[0], skip_special_tokens=True))
```

### Runtime Scope Note (Python ONNX v0.1 vs. JS/WASM v0.2)

- **Verified in v0.1:** Python ONNX Runtime (`optimum[onnxruntime]`) and PyTorch (`transformers`).
- **Deferred to v0.2:** `@huggingface/transformers` (JS/WASM) is **not shipped in v0.1**. Verification against `@huggingface/transformers@4.3.2` confirmed two blockers: (1) it requires a merged decoder (`onnx/decoder_model_merged_quantized.onnx`), and (2) its JS Unigram tokenizer currently ignores `byte_fallback`, mapping unseen emojis to `<unk>`.

### Tests & Optional Gradio Demo

```bash
# Run tests:
# - Fresh clone (no seeds or weights): 10 pure unit tests pass, 7 seed/weight tests skip cleanly
# - With MIT seeds (uv run python pull_seeds.py) + exported weights: 17/17 pass
uv run --extra dev --extra eval pytest -v

# Launch the optional Gradio side-by-side demo
uv run --extra eval --extra demo python app.py
```

## Provenance & Licence Hygiene

All upstream datasets, lexicons, pretrained checkpoints, and synthetic teachers carry permissive database, code, or weight licenses (Apache-2.0, MIT, or ODC-By 1.0); see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`data/raw/LICENSES.json`](data/raw/LICENSES.json). `ir-nlp-csui/parallel-corpus-for-lexical-normalization` had no licence metadata and was excluded.

> **FineWeb / ODC-By §2.4 disclosure:** `HuggingFaceFW/fineweb-2` and `HuggingFaceFW/fineweb-edu` are web-crawl compilations released under **ODC-By 1.0** (a database license subject to Common Crawl Terms of Use and underlying content rights per ODC-By §2.4). Individual source web page copyrights were not separately audited; FineWeb passages are used solely for training/distillation and are **not redistributed** in this repository or release. Historical `data/fineweb_*.jsonl` extracts used for v0.1 predated URL/doc_id capture; `harvest_fineweb.py` records both on future harvests.

| Artifact | Source | License | Role |
|---|---|---|---|
| `STIF-Indonesia` | `haryoa/stif-indonesia` (GitHub) | **MIT** | Layer 1 human anchor (`1,922` train, `214` dev) + untouched frozen `test_stif_real` (`363`) |
| `IndoCollex` | `haryoa/indo-collex` (GitHub) | **MIT** | Empirical orthographic corruptor (`1,247` filtered variants) + regex baseline |
| `FineWeb-2` (`ind_Latn`) | `HuggingFaceFW/fineweb-2` | **ODC-By 1.0** *(database)* | Clean ID sentences (`40k` train + `45k` KD pool) + mined ambiguous contexts |
| `FineWeb-Edu` (`sample-10BT`) | `HuggingFaceFW/fineweb-edu` | **ODC-By 1.0** *(database)* | Clean English identity pairs |
| `Qwen3-32B` (`AWQ` / `FP8`) | `Qwen/Qwen3-32B-*` | **Apache-2.0** | Layer 3 validated dual-mode triplet teacher (`8,994` AWQ + `4,234` FP8; trigram-/leak-filtered in `v05`) |
| `google/byt5-small` | Google Research | **Apache-2.0** | Reverse back-translator + `v02` byte-level teacher (`68,537` verified KD pairs in `v05`) |
| `google/mt5-small` | Google Research | **Apache-2.0** | Vocab-pruned `v05` flagship backbone (`250,100 → 24,576` train-only tokens, `parity_check.json`) |
| Curated Benchmarks | `data/eval_blind/*.jsonl` + `data/eval/*.jsonl` | **Apache-2.0** | `460` holdout items + `624` legacy dev/regression items (see [`DATASET_CARD.md`](DATASET_CARD.md)) |

## Repository Layout & Reproduction

- `pull_seeds.py` — downloads MIT `STIF-Indonesia` + `IndoCollex`, freezes `test_stif_real.jsonl` (`0o444`), merges into `data/raw/LICENSES.json`
- `build_blind_eval.py` — generates the frozen 460-item holdout (`data/eval_blind/` + `BLIND_MANIFEST.json`)
- `eval_data_ambiguous.py`, `eval_data_whatsapp.py`, `eval_data_fidelity.py`, `build_eval_sets.py` — legacy 624-item dev/regression slices (`data/eval/`)
- `baseline.py`, `eval_llm_baseline.py` — MIT regex+dict baseline (supports `--eval-dir`) and zero-shot `Qwen3-0.6B/1.7B` baselines
- `harvest_fineweb.py`, `corrupt.py`, `train_reverse.py`, `prompts.py`, `prompts_boost.py`, `generate_data.py`, `mine_ambiguous_fineweb.py`, `build_v5_package.py` — training data pipeline (`data/train_pkg_v5/PACKAGE_MANIFEST.json`)
- `prune_mt5.py` — prunes `google/mt5-small` strictly on `train_pkg_v5/train.jsonl` (`24,576` tokens, `--verify-parity` logged in [`data/mt5_id_en_tok_v5/parity_check.json`](data/mt5_id_en_tok_v5/parity_check.json) with `0.0` fp32 hidden-state diff)
- `train.py` — Colab/GPU training script (imports the unified ONNX exporter from `infer_onnx.py`)
- `infer_onnx.py` — single canonical fp32 + T5-safe `QUInt8` ONNX exporter (`--export-model-dir`) writing SHA-256 [`runs/v05-mt5-small-pruned/onnx_int8/onnx_export_manifest.json`](runs/v05-mt5-small-pruned/onnx_int8/onnx_export_manifest.json)
- `verify_onnx_eval.py` — full raw & `--guarded` ONNX evaluation with separated `gen_only` (non-bypassed) + `e2e` latency, generated-step & UTF-8 byte timing, and 5,000-resample paired bootstrap CIs
- `normalizer.py`, `metrics.py`, `demo_server.py`, `app.py`, `tests/` — production guarded Python API, strict metrics, zero-dependency local two-textbox web test page (`demo_server.py`), optional Gradio demo, and `pytest` suite

## License

Code, freshly authored benchmark slices, and trained model weights: **Apache-2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

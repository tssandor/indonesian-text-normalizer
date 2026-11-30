---
license: apache-2.0
language:
  - id
  - en
task_categories:
  - text2text-generation
pretty_name: Indonesian Texting Normalization & Ambiguous Shorthand Benchmark
tags:
  - indonesian
  - text-normalization
  - bahasa-gaul
  - code-switching
  - benchmark
  - merahmodels
configs:
  - config_name: holdout_ambiguous
    data_files:
      - split: test
        path: holdout/blind_ambiguous.jsonl
  - config_name: holdout_whatsapp_jaksel
    data_files:
      - split: test
        path: holdout/blind_whatsapp_jaksel.jsonl
  - config_name: holdout_fidelity_and_identity
    data_files:
      - split: test
        path: holdout/blind_fidelity_and_identity.jsonl
  - config_name: dev_ambiguous
    data_files:
      - split: validation
        path: dev/test_ambiguous_shorthand.jsonl
  - config_name: dev_whatsapp_jaksel
    data_files:
      - split: validation
        path: dev/test_whatsapp_jaksel.jsonl
  - config_name: dev_fidelity_and_identity
    data_files:
      - split: validation
        path: dev/test_fidelity_and_identity.jsonl
---

# Indonesian Texting Normalization & Ambiguous Shorthand Benchmark

An Apache-2.0 evaluation suite for **dual-mode Indonesian texting normalization** (`<norm>` clean readable casual Indonesian and `<formal>` standard *Bahasa Baku*), created alongside the MerahModels Indonesian Texting Normalizer.

## Why This Benchmark Exists

Flat dictionary lookup tables (*kamus alay*) and small general-purpose LLMs routinely fail on real Indonesian WhatsApp, marketplace, and startup chats in four distinct ways:

1. **Context-dependent ambiguous shorthands** (`bkn` = *bukan* vs. *bikin*; `sm` = *sama* vs. *semua* vs. *semoga*; `jd` = *jadi* vs. *jodoh* vs. *jadwal*; `d` = *di* vs. *dan*; `tp` = *tapi* vs. *tipi* vs. *tempat*; `blg` = *bilang* vs. *belakang*; `dr` = *dari* vs. *dokter* vs. *daripada*; etc.) — dictionary baselines score **~38%** disambiguation accuracy.
2. **Jaksel English–Indonesian code-switching, casing & long messages** — models either leave Indonesian shorthand unexpanded, aggressively mangle intentional English words in `<norm>` mode, fail on ALL-CAPS/Title-Case inputs, drop emojis, or silently truncate >350-character messages.
3. **Entity corruption** — dictionaries turn flight codes like `GA-412` into `TIDAK-412` and `dr. Agus` into `dari. Agus`; unguarded neural models can drop digits or signs from payment amounts (`Rp 100000000000`, `-Rp 20.000`), collapse full-width Unicode URLs, or alter foreign currencies (`$180.49`, `¥1200`), month dates, and NFKC symbols (`m²`, `½`, `™`, `<s>50rb</s>`).
4. **False edits on already-clean text** — clean formal Indonesian, pure English messages, Arabic/non-Latin strings, indented code blocks, multi-space literals, and SQL/CLI commands should pass through verbatim.

## Suites Included

### 1. Holdout Evaluation Suite (`data/eval_blind/`, 460 Apache-2.0 Items)

Frozen read-only (`0o444`, SHA-256 hashes in `BLIND_MANIFEST.json`) **before** `v05-mt5-small-pruned` training began and physically excluded from the Colab training upload.

> **Scope & independence disclosure:**
> - `blind_ambiguous` (`190` items) and `blind_whatsapp_jaksel` (`130` items) are freshly authored contexts with zero overlap against training text.
> - `blind_fidelity_and_identity` (`140` items) was authored in the same development pass as `build_v5_package.py` and shares procedural generator families (e.g., `$X` cloud billing, `brew install`, `SELECT ... ORDER BY ... DESC`); `2` of its `35` identity sources (the 4-line Python `if/else` block and Arabic greeting) also appear in wrapper unit tests (`tests/test_normalizer.py`), and `16` code/SQL/CLI/non-Latin identity sources (`32` of `70` identity calls; `38` generated) are handled by the wrapper's conservative bypass rather than the neural weights.
> - `build_v5_package.py` reads `data/eval_blind/` solely for pre-training decontamination filtering (`exact` + fuzzy exclusion).
> - Synthetic emails/URLs use `example.com` (RFC-2606 reserved) and `example.id` (a synthetic placeholder domain, not RFC-2606 reserved; 5 distinct blind sources use `example.id`).

| Split | File | Items | Distinct Sources | Primary Metrics | License |
|---|---|---:|---:|---|---|
| `blind_ambiguous` | `blind_ambiguous.jsonl` | 190 | 95 (× 2 modes) | Source-aware disambiguation accuracy across all 19 shorthand keys (gold self-check: `189/190`), chrF++, BLEU | Apache-2.0 |
| `blind_whatsapp_jaksel` | `blind_whatsapp_jaksel.jsonl` | 130 | 65 (× 2 modes) | chrF++, BLEU, Jaksel English preservation (`79` tokens on `<norm>`), ALL-CAPS / Title-Case / emojis / 360–520 char paragraphs | Apache-2.0 |
| `blind_fidelity_and_identity` | `blind_fidelity_and_identity.jsonl` | 140 | 35 entity + 35 clean (× 2 modes) | Strict verbatim & canonical entity preservation (`194` explicit entities + unexpected-addition count), exact-string clean false-edit rate (`70` identity items) | Apache-2.0 |

### 2. Companion Real Human Split (`test_stif_real.jsonl`, 363 MIT Items)

- Official `haryoa/stif-indonesia` `test` split (`363` human Twitter customer-service informal→formal pairs, MIT license).
- Frozen read-only on first pull (`0o444`, SHA-256 recorded in `data/raw/LICENSES.json` in the code repository). Never used in training or model selection; evaluated with 5,000-resample paired bootstrap 95% CIs against the MIT regex+dict baseline.
- Not redistributed inside this Apache-2.0 bundle; fetched directly from `https://github.com/haryoa/stif-indonesia` via `pull_seeds.py`.

### 3. Legacy Dev / Regression Suite (`data/eval/`, 624 Apache-2.0 Items — Non-Blind)

> **Non-blind provenance note:** `data/eval/` was frozen at the start of the project, and `v01` error analysis on these items informed `v02` synthetic data boosting (`prompts_boost.py`). Although `v05` removed exact matches, `107` boost trigram overlaps, and `184` near-eval leaks (`>=82`) from `train_pkg_v5`, `data/eval/` is explicitly classified as a **dev/regression suite**, not a blind test set. Note also that `data/eval/test_fidelity_and_identity.jsonl` contains fictional non-RFC-2606 placeholder addresses (e.g., `@gmail.com`, `@yahoo.co.id`, `@startupmerah.id`).

| Split | File | Items | Distinct Sources | Primary Metrics | License |
|---|---|---:|---:|---|---|
| `ambiguous_shorthand` | `test_ambiguous_shorthand.jsonl` | 224 | 112 (× 2 modes) | Source-aware disambiguation accuracy (gold self-check: `220/224`), chrF++, BLEU | Apache-2.0 |
| `whatsapp_jaksel` | `test_whatsapp_jaksel.jsonl` | 200 | 100 (× 2 modes) | chrF++, BLEU, Jaksel English preservation (`134` tokens on `<norm>`) | Apache-2.0 |
| `fidelity_and_identity` | `test_fidelity_and_identity.jsonl` | 200 | 50 entity + 50 clean (× 2 modes) | Strict verbatim & canonical entity preservation (`296` explicit entities), exact-string clean false-edit rate (`100` identity items) | Apache-2.0 |

## Strict Metric Contract (`metrics.py`)

- **Disambiguation accuracy (`compute_disambiguation_accuracy`):** Source-aware — rejects leaving the ambiguous shorthand unchanged when the expected word already appears elsewhere in the source, while crediting valid dotted title preservation (`dr.` → `dr.`). Gold reference self-checks: `189/190` on `blind_ambiguous` (`blind_amb_093_formal` uses the unlisted inflection `membagikan`) and `220/224` on `test_ambiguous_shorthand`.
- **Entity preservation (`compute_entity_preservation`):** Reports both **strict verbatim** and **canonical whole-span** preservation with exact multiplicity tracking and `unexpected_entities_added` counts. Closes partial-span loopholes (`Rp 150` vs. `Rp 150.000`/`Rp 150 ribu`, `jam 7` vs. `jam 7.30`, `https://example.com/a` vs. `/a/b`, `@budi` vs. `@budi.santoso`, `Jl. Melati No. 42` vs. `42`, `-Rp 20.000` vs. `Rp 20.000`, `$180.49` vs. `Rp180.49`, `1 Mar 2027` vs. `1 Mei 2027`, `jam 7 pagi` vs. `jam 7 malam`, `jam 7 WITA` vs. `17 WIB`, `bayar 2 juta` vs. `2 ribu`, `kmr 12A` vs. `12B`, `JNE90817263` vs. `jne90817263`, and duplicated explicit names).
- **Clean false-edit rate (`compute_false_edit_rate`):** Exact NFC string equality (preserves newlines, indentation, and internal multi-spaces such as `'A  B'`).

## Schema

Every line in the `.jsonl` files has:
- `id`: unique item ID (`<slice>_<idx>_<mode>`)
- `group_id`: shared ID linking the `<norm>` and `<formal>` pairs of the same messy source
- `mode`: `"norm"` or `"formal"`
- `source`: input text (messy Indonesian texting, entity-heavy message, or clean identity twin)
- `target`: reference normalized text for the specified `mode`
- Slice-specific metadata:
  - `ambiguous`: `shorthand`, `sense`, `expected_terms`, `forbidden_terms`
  - `whatsapp_jaksel`: `domain` (`jaksel`, `delivery`, `marketplace`, `landlord`, `casual`, `work`, `long_msg`, `casing`, `emoji`, `slang`), `english_words` (on `<norm>`)
  - `fidelity_and_identity`: `category` (`entity_heavy`, `clean_id`, `clean_en`, `clean_tech`, `clean_code`, `clean_nonlatin`), `entities` (on entity-heavy), `is_identity` (boolean)

## Covered Ambiguous Shorthands (19 Keys)

`bg` (*bang/bagi*), `bkn` (*bukan/bikin*), `blg` (*bilang/belakang*), `brg` (*barang/bareng*), `bs` (*bisa/bus*), `d` (*di/dan*), `dr` (*dari/dokter/daripada*), `hr` (*hari/harga/harus*), `jd` (*jadi/jodoh/jadwal*), `kl` (*kalau/kali*), `km` (*kamu/kamar/km*), `kt` (*kita/kata/kota*), `lg` (*lagi/lagu*), `mkn` (*makan/makin/mungkin*), `ms` (*mas/masih/masuk*), `slm` (*salam/selama/selamat*), `sm` (*sama/semua/semoga*), `tgl` (*tanggal/tinggal*), `tp` (*tapi/tipi/tempat*).

## License

Apache-2.0. All examples in the curated slices are freshly authored with synthetic entities.

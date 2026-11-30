"""Build the clean, strictly split-disjoint, de-contaminated v5 training package (`data/train_pkg_v5/`).

Fixes all data hygiene & generalization gaps found in Council Round 1:
  - Strictly separates `train`, `val`, `distill`, `eval` (legacy dev/regression), and `eval_blind`
    (physical separation: `eval_blind` is NEVER uploaded to Colab, NEVER tuned against, and checked
    only by the leak guard here so zero overlap can ever enter training).
  - Removes all hardcoded eval-cloning entity/CLI templates and filters out any ambiguous shorthand
    trigram shared with `data/eval/` or `data/eval_blind/`.
  - Filters teacher KD pairs using strict typed whole-span entity verification (exact counts, zero
    unexpected additions) and strictly excludes any cluster/domain present in `val` or `fineweb_id_clean`.
  - Adds principled, general training augmentations (train split ONLY):
      * Everyday Indonesian texting slang (`dl`/`dlu`, `gaes`, `gpp`, `santuy`, `min`, `brgkt`, `bntr`, `nyampe`)
      * ALL-CAPS & Title-Case source augmentation (~4%)
      * Multi-sentence 300-480 char paragraph concatenation (~5%)
      * Procedural RFC-2606 entity hardening (large Rp amounts, $/SGD/EUR, WIB/WITA/WIT, emails, URLs, emojis)
      * Diverse procedural code / SQL / CLI / JSON / casual English identity pairs
  - Records exact deduplicated vs upweighted counts and verifies all disjointness invariants via assertions.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import shutil

from rapidfuzz import fuzz, process

from baseline import detokenize_moses
from corrupt import EmpiricalCorruptor
from metrics import _match_canonical_entity_counts, extract_entities

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _cluster_to_val(cluster: str) -> bool:
    h = int(hashlib.md5(cluster.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 100) < 4  # ~4% validation clusters


def _load_eval_guards() -> tuple[set[str], list[str], set[tuple[str, str, str]]]:
    """Load exact strings, fuzzy check pool, and shorthand-centered trigrams from BOTH eval & eval_blind."""
    exact_norm: set[str] = set()
    fuzzy_pool: list[str] = []
    sh_trigrams: set[tuple[str, str, str]] = set()

    for edir in (DATA_DIR / "eval", DATA_DIR / "eval_blind"):
        if not edir.exists():
            continue
        for p in sorted(edir.glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                for field in ("source", "target"):
                    val = r.get(field, "")
                    if val:
                        nk = _norm_key(val)
                        if nk not in exact_norm:
                            exact_norm.add(nk)
                            fuzzy_pool.append(nk)
                sh = r.get("shorthand")
                if sh:
                    toks = re.findall(r"[a-z0-9]+", r["source"].lower())
                    for idx, tok in enumerate(toks):
                        if tok == sh.lower():
                            prev_t = toks[idx - 1] if idx > 0 else "^"
                            next_t = toks[idx + 1] if idx + 1 < len(toks) else "$"
                            sh_trigrams.add((prev_t, tok, next_t))
    return exact_norm, fuzzy_pool, sh_trigrams


def _shares_eval_trigram(text: str, sh_trigrams: set[tuple[str, str, str]]) -> bool:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    for idx, tok in enumerate(toks):
        prev_t = toks[idx - 1] if idx > 0 else "^"
        next_t = toks[idx + 1] if idx + 1 < len(toks) else "$"
        if (prev_t, tok, next_t) in sh_trigrams:
            return True
    return False


class EvalLeakIndex:
    """Exact + exhaustive RapidFuzz (>= threshold) leak guard against all eval slices."""

    def __init__(self, exact_norm: set[str], fuzzy_pool: list[str], threshold: int = 82) -> None:
        self.exact_norm = exact_norm
        self.fuzzy_pool = fuzzy_pool
        self.threshold = threshold

    def is_near(self, text: str) -> bool:
        nk = _norm_key(text)
        if nk in self.exact_norm:
            return True
        if not nk or not self.fuzzy_pool:
            return False
        return process.extractOne(nk, self.fuzzy_pool, scorer=fuzz.ratio, score_cutoff=self.threshold) is not None


def _is_near_eval(text: str, leak_idx: EvalLeakIndex) -> bool:
    return leak_idx.is_near(text)


def _gen_procedural_entity_rows(rng: random.Random, n_groups: int = 1200) -> list[dict]:
    """General randomized RFC-2606 entity-hardening pairs (NO eval templates!)."""
    rows: list[dict] = []
    first_names = ["Adi", "Bagas", "Citra", "Dian", "Eka", "Fajar", "Gita", "Hadi", "Intan", "Joko", "Kurnia", "Lina", "Mira", "Niko", "Oki", "Putri", "Rama", "Sinta", "Taufik", "Vina", "Wulan", "Yoga"]
    last_names = ["Wibowo", "Santosa", "Kusuma", "Nugroho", "Utami", "Hidayat", "Permana", "Mahendra", "Setiawan", "Wahyudi", "Lestari", "Susanto", "Pratiwi", "Kurniawan", "Saputro"]
    banks = ["BCA", "BRI", "BNI", "Mandiri", "CIMB", "BSI", "Permata"]
    cities = ["Medan", "Palembang", "Bandung", "Cirebon", "Solo", "Malang", "Denpasar", "Balikpapan", "Manado", "Pontianak", "Padang", "Lampung"]
    streets = ["Jl. Sudirman", "Jl. Ahmad Yani", "Jl. Merdeka", "Jl. Gatot Subroto", "Jl. Pemuda", "Jl. Pahlawan", "Jl. Veteran", "Jl. Kartini"]
    email_prefixes = ["hr", "cs", "admin", "finance", "billing", "ops", "sales", "support", "info", "dl", "sm", "tp", "ms", "dr"]
    domains = ["example.id", "example.com", "example.org", "example.net"]
    emojis = ["🙏", "❤️", "😂", "👍", "🚗", "📦", "✨", "😊"]
    tzs = ["WIB", "WITA", "WIT"]

    for i in range(n_groups):
        cl = f"proc_ent_{i}"
        kind = i % 6
        fn = rng.choice(first_names)
        ln = rng.choice(last_names)
        name = f"{fn} {ln}"
        city = rng.choice(cities)

        if kind == 0:
            # Large & exact Rp amounts (including 9-12 digit numbers!)
            if i % 3 == 0:
                amt1 = f"Rp {rng.choice(['100000000', '250000000', '1000000000', '5000000000', '12500000000', '75000000000'])}"
                amt2 = f"Rp {rng.choice(['10000000', '50000000', '200000000', '750000000'])}"
                src = f"tlg cek lg angkanya {amt1}, bkn {amt2} ya kak"
                nm = f"Tolong cek lagi angkanya {amt1}, bukan {amt2} ya kak"
                fm = f"Tolong periksa kembali angkanya {amt1}, bukan {amt2} ya, Kak"
            else:
                k = rng.randint(12, 999)
                amt = f"Rp {k}.000" if i % 2 == 0 else f"Rp {rng.randint(2, 95)}jt"
                bk = rng.choice(banks)
                acc = "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([10, 12, 13, 15])))
                hh, mm = rng.randint(7, 21), rng.choice(["00", "15", "30", "45"])
                tz = rng.choice(tzs)
                src = f"udh sy tf {amt} k rek {bk} {acc} a.n. {name} jam {hh:02d}.{mm} {tz}"
                nm = f"Udah saya transfer {amt} ke rekening {bk} {acc} a.n. {name} jam {hh:02d}.{mm} {tz}"
                fm = f"Sudah saya transfer {amt} ke rekening {bk} {acc} atas nama {name} pukul {hh:02d}.{mm} {tz}"
        elif kind == 1:
            # Foreign currency + precise colon time
            cur = rng.choice(["$", "SGD ", "EUR ", "USD "])
            val = f"{cur}{rng.randint(15, 950)}.{rng.randint(10, 99)}"
            hh, mm = rng.randint(8, 22), rng.randint(1, 59)
            tz = rng.choice(tzs)
            src = f"tagihan layanan cloud {val} udah lunas jam {hh:02d}:{mm:02d} {tz} ya tim"
            nm = f"Tagihan layanan cloud {val} udah lunas jam {hh:02d}:{mm:02d} {tz} ya tim"
            fm = f"Tagihan layanan awan {val} sudah lunas pukul {hh:02d}:{mm:02d} {tz} ya, tim"
        elif kind == 2:
            # Tricky email prefixes (hr@, finance@, random strings) + order/ticket ID
            ep = rng.choice(email_prefixes)
            rand_u = f"{ep}.{rng.randint(10, 99)}" if rng.random() < 0.4 else ep
            email = f"{rand_u}@{rng.choice(domains)}"
            code = f"{rng.choice(['INV', 'ORD', 'TKT', 'POS', 'REQ'])}-{rng.randint(2024, 2027)}-{rng.randint(1000, 9999)}"
            src = f"tlg kirim berkas {code} k email {email} sblm sore ya mas"
            nm = f"Tolong kirim berkas {code} ke email {email} sebelum sore ya mas"
            fm = f"Tolong kirimkan berkas {code} ke surel {email} sebelum sore ya, Mas"
        elif kind == 3:
            # URL with random path + phone number
            slug = "".join(rng.choices("abcdefghijkmnopqrstuvwxyz0123456789", k=7))
            url = f"https://{rng.choice(['portal', 'app', 'docs', 'track'])}.{rng.choice(domains)}/{slug}/{rng.randint(100, 9999)}"
            phone = f"+62 800-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"
            src = f"cek statusnya d {url} atau hubungi {name} ({phone}) kl butuh bantuan"
            nm = f"Cek statusnya di {url} atau hubungi {name} ({phone}) kalau butuh bantuan"
            fm = f"Periksa statusnya di {url} atau hubungi {name} ({phone}) jika membutuhkan bantuan"
        elif kind == 4:
            # Street address + postal code + weight/units
            st = f"{rng.choice(streets)} No. {rng.randint(1, 220)}{rng.choice(['', 'A', 'B'])}"
            postal = rng.randint(10110, 99999)
            qty = rng.randint(2, 40)
            src = f"paket {qty} dus dikirim k {st} {city} {postal} pake kurir kargo ya pak"
            nm = f"Paket {qty} dus dikirim ke {st} {city} {postal} pakai kurir kargo ya pak"
            fm = f"Paket {qty} dus dikirimkan ke {st} {city} {postal} menggunakan kurir kargo ya, Pak"
        else:
            # Inline emojis + casual everyday Indonesian
            em1, em2 = rng.sample(emojis, 2)
            mins = rng.randint(5, 45)
            src = f"bntr lg nyampe d lokasi ya kak {em1} sekitar {mins} menit lg makasih {em2}"
            nm = f"Sebentar lagi sampai di lokasi ya kak {em1} sekitar {mins} menit lagi makasih {em2}"
            fm = f"Sebentar lagi tiba di lokasi ya, Kak {em1} sekitar {mins} menit lagi, terima kasih {em2}"

        rows.append({"source": src, "target": nm, "mode": "norm", "layer": "5a_proc_entity", "cluster": cl, "license": "Apache-2.0"})
        rows.append({"source": src, "target": fm, "mode": "formal", "layer": "5a_proc_entity", "cluster": cl, "license": "Apache-2.0"})
    return rows


def _gen_procedural_tech_identity(rng: random.Random, n_groups: int = 1200) -> list[dict]:
    """Diverse procedural code/SQL/CLI/JSON/casual-English clean identity pairs (both modes)."""
    rows: list[dict] = []
    tables = ["users", "orders", "events", "logs", "payments", "sessions", "metrics", "products", "shipments"]
    cols = ["id", "status", "created_at", "amount", "level", "msg", "tgl", "user_id", "total", "region"]
    pkgs = ["ffmpeg", "jq", "ripgrep", "fd", "bat", "htop", "tmux", "wget", "cmake", "sqlite", "redis", "nginx"]
    dirs = ["/var/log", "/etc/nginx", "/tmp/cache", "./src", "./scripts", "/opt/app/bin", "~/projects"]
    git_cmds = ["status", "diff --stat", "log --oneline -n 10", "checkout -b fix/typo", "pull --rebase", "stash pop"]
    en_casual = [
        "can you please send the draft report before noon?",
        "let me know if the staging build finishes without warnings.",
        "we should double check the retry timeout before deploying.",
        "thanks for updating the schema docs so quickly!",
        "could you take a quick look at the failing unit test?",
        "please share the meeting notes once you have a moment.",
        "I pushed a small fix for the parser edge case.",
        "the API latency looks much steadier after the cache warmup.",
        "ping me when the migration completes on staging.",
        "let's sync tomorrow morning to finalize the release checklist.",
    ]

    for i in range(n_groups):
        cl = f"proc_tech_{i}"
        k = i % 7
        if k == 0:
            tbl = rng.choice(tables)
            c1, c2 = rng.sample(cols, 2)
            val = rng.randint(10, 500000)
            s = rng.choice([
                f"SELECT {c1}, {c2} FROM {tbl} WHERE {c1} >= {val} ORDER BY {c2} DESC;",
                f"INSERT INTO {tbl} ({c1}, {c2}) VALUES ('ok', {val});",
                f"UPDATE {tbl} SET {c1} = 'done' WHERE id = {val};",
                f"DELETE FROM {tbl} WHERE {c1} IS NULL AND id < {val};",
            ])
        elif k == 1:
            p1, p2 = rng.sample(pkgs, 2)
            d = rng.choice(dirs)
            s = rng.choice([
                f"ls -la {d}",
                f"brew install {p1} {p2}",
                f"git {rng.choice(git_cmds)}",
                f"grep -rn 'TODO' {d}",
                f"curl -fsSL https://api.example.com/v1/{rng.choice(tables)}/{rng.randint(1, 999)}",
                f"uv run pytest -v tests/test_{rng.choice(tables)}.py",
            ])
        elif k == 2:
            v = rng.choice(["x", "count", "idx", "item", "val", "total"])
            fn = rng.choice(["parse_row", "load_cfg", "clean_text", "compute_score", "run_batch"])
            s = rng.choice([
                f"for {v} in range({rng.randint(5, 100)}):",
                f"def {fn}({v}: str) -> int:",
                f"if {v} != None and len({v}) > {rng.randint(1, 20)}:",
                f"const {v} = items.filter((row) => row.active);",
            ])
        elif k == 3:
            s = json.dumps({"id": rng.randint(1, 9999), "ok": True, "env": rng.choice(["dev", "prod", "test"]), "count": rng.randint(0, 50)})
        elif k == 4:
            s = f"docker compose -f compose.{rng.choice(['dev', 'prod', 'ci'])}.yml up -d --build"
        elif k == 5:
            s = f"export {rng.choice(['APP_ENV', 'LOG_LEVEL', 'API_PORT', 'CACHE_TTL'])}={rng.choice(['production', 'debug', '8080', '3600'])}"
        else:
            s = en_casual[i % len(en_casual)]

        rows.append({"source": s, "target": s, "mode": "norm", "layer": "4_identity_tech_proc", "cluster": cl, "license": "Apache-2.0"})
        rows.append({"source": s, "target": s, "mode": "formal", "layer": "4_identity_tech_proc", "cluster": cl, "license": "Apache-2.0"})
    return rows


def _gen_everyday_slang_rows(rng: random.Random) -> list[dict]:
    """General everyday Indonesian texting patterns (dl/dlu, gaes, gpp, santuy, min order, brgkt, bntr, nyampe)."""
    templates = [
        ("tunggu dl ya, aku mau ambil jaket d kamar bentar", "Tunggu dulu ya, aku mau ambil jaket di kamar sebentar", "Tunggu dahulu ya, saya ingin mengambil jaket di kamar sebentar"),
        ("istirahat dl aja pak, nanti habis makan siang baru lanjut", "Istirahat dulu saja pak, nanti habis makan siang baru lanjut", "Beristirahat dahulu saja, Pak, nanti setelah makan siang baru dilanjutkan"),
        ("sy mandi dlu baru brgkt k kantor ya kak", "Saya mandi dulu baru berangkat ke kantor ya kak", "Saya mandi dahulu baru berangkat ke kantor ya, Kak"),
        ("kita sarapan dlu yuk sblm brgkt k bandara pagi ini", "Kita sarapan dulu yuk sebelum berangkat ke bandara pagi ini", "Mari kita sarapan dahulu sebelum berangkat ke bandara pagi ini"),
        ("gaes nanti malem ada yg mau ikut nonton konser ga?", "Gaes nanti malam ada yang mau ikut nonton konser tidak?", "Teman-teman, apakah malam ini ada yang ingin ikut menonton konser?"),
        ("halo gaes tlg isi form kehadiran rapat mingguan ya", "Halo gaes tolong isi form kehadiran rapat mingguan ya", "Halo teman-teman, tolong isi formulir kehadiran rapat mingguan ya"),
        ("gpp kok kak, santuy aja ga usah buru2 kirim filenya", "Tidak apa-apa kok kak, santai saja tidak usah buru-buru kirim filenya", "Tidak apa-apa, Kak, santai saja, tidak perlu terburu-buru mengirimkan berkasnya"),
        ("gpp bro, minggu depan masih sempet kok buat revisi bareng", "Tidak apa-apa bro, minggu depan masih sempat kok buat revisi bareng", "Tidak apa-apa, minggu depan masih sempat untuk revisi bersama"),
        ("santuy aja mbak, antreannya cepet jalan kok hari ini", "Santai saja mbak, antreannya cepat jalan kok hari ini", "Santai saja, Mbak, antreannya berjalan cukup cepat hari ini"),
        ("min order 5 kotak baru dapet harga grosir ya pak", "Minimal order 5 kotak baru dapat harga grosir ya pak", "Pemesanan minimal 5 kotak baru mendapatkan harga grosir ya, Pak"),
        ("min pembelian 3 botol gratis ongkir wilayah jabodetabek", "Minimal pembelian 3 botol gratis ongkir wilayah Jabodetabek", "Pembelian minimal 3 botol gratis ongkos kirim untuk wilayah Jabodetabek"),
        ("min pesan 20 porsi utk layanan katering prasmanan ya bu", "Minimal pesan 20 porsi untuk layanan katering prasmanan ya bu", "Pemesanan minimal 20 porsi untuk layanan katering prasmanan ya, Bu"),
        ("bntr lg sy nyampe d lobi utama ya mas, tunggu sebentar", "Sebentar lagi saya sampai di lobi utama ya mas, tunggu sebentar", "Sebentar lagi saya tiba di lobi utama ya, Mas, mohon tunggu sebentar"),
        ("paketnya udah nyampe rumah dgn aman, makasih banyak kak", "Paketnya udah sampai rumah dengan aman, makasih banyak kak", "Paketnya sudah tiba di rumah dengan aman, terima kasih banyak, Kak"),
        ("maaf kak brgnya blm nyampe juga dr kemarin sore", "Maaf kak barangnya belum sampai juga dari kemarin sore", "Mohon maaf, Kak, barangnya belum sampai juga sejak kemarin sore"),
        ("dl tugas laporan ini hari jumat sore jam 5 ya tim", "Deadline tugas laporan ini hari Jumat sore jam 5 ya tim", "Tenggat waktu tugas laporan ini pada hari Jumat sore pukul 5 ya, tim"),
        ("cek dl proyeknya d kalender biar ga bentrok jadwal", "Cek deadline proyeknya di kalender biar tidak bentrok jadwal", "Periksa tenggat waktu proyeknya pada kalender agar jadwal tidak bentrok"),
    ]
    rows: list[dict] = []
    for i, (src, nm, fm) in enumerate(templates):
        cl = f"everyday_slang_{i}"
        rows.append({"source": src, "target": nm, "mode": "norm", "layer": "5b_everyday_slang", "cluster": cl, "license": "Apache-2.0"})
        rows.append({"source": src, "target": fm, "mode": "formal", "layer": "5b_everyday_slang", "cluster": cl, "license": "Apache-2.0"})
    return rows


def _to_title_case(s: str) -> str:
    return " ".join(w[0].upper() + w[1:] if w and w[0].isalpha() else w for w in s.split(" "))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=DATA_DIR / "train_pkg_v5")
    p.add_argument("--seed", type=int, default=20261129)
    args = p.parse_args()

    rng = random.Random(args.seed)
    exact_eval, fuzzy_eval, eval_trigrams = _load_eval_guards()
    leak_idx = EvalLeakIndex(exact_eval, fuzzy_eval, threshold=82)
    print(f"Loaded eval guards (dev + blind): {len(exact_eval)} exact strings, {len(eval_trigrams)} shorthand trigrams")

    # Track clean FineWeb domains so KD distill rows never share a domain with fineweb_id_clean!
    fw_clean_domains: set[str] = set()
    fw_clean_rows: list[dict] = []
    for line in (DATA_DIR / "fineweb_id_clean.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            fw_clean_rows.append(r)
            fw_clean_domains.add(r.get("domain", "fw_unknown"))

    # Collect all non-KD candidate rows with explicit cluster IDs
    raw_candidates: list[dict] = []

    # 1. Layer 1: STIF-Indonesia train (MIT)
    stif_train = [json.loads(l) for l in (DATA_DIR / "stif_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for i, r in enumerate(stif_train):
        cl = f"stif_{i}"
        raw_candidates.append({"source": r["source"], "target": r["target"], "mode": "formal", "layer": "1_stif_raw", "cluster": cl, "license": "MIT"})
        ds, dt = detokenize_moses(r["source"]), detokenize_moses(r["target"])
        if dt != r["target"]:
            raw_candidates.append({"source": ds, "target": dt, "mode": "formal", "layer": "1_stif_detok", "cluster": cl, "license": "MIT"})

    # 2a. Layer 2a: Empirical IndoCollex corruptions of FineWeb-2 clean ID (first 22k) + everyday slang corruptions
    corruptor = EmpiricalCorruptor.from_indocollex()
    fw_idx = 0
    for r in fw_clean_rows[:22000]:
        fw_idx += 1
        clean = r["text"]
        dom = r.get("domain", f"fw_{fw_idx}")
        cl = f"fwdom_{dom}"
        messy_f = corruptor.corrupt(clean, mode="formal", intensity=rng.uniform(0.32, 0.72), rng=rng)
        if messy_f != clean:
            raw_candidates.append({"source": messy_f, "target": clean, "mode": "formal", "layer": "2a_fw_corrupt_formal", "cluster": cl, "license": "ODC-By-1.0+MIT"})
        if fw_idx % 2 == 0:
            messy_n = corruptor.corrupt(clean, mode="norm", intensity=rng.uniform(0.32, 0.72), rng=rng)
            if messy_n != clean:
                raw_candidates.append({"source": messy_n, "target": clean, "mode": "norm", "layer": "2a_fw_corrupt_norm", "cluster": cl, "license": "ODC-By-1.0+MIT"})

    # 2b. Layer 2b: STIF-trained reverse back-translation (filtered to fineweb_id_clean domains only)
    bt_path = RUNS_DIR / "rev-bt-v1" / "backtrans_pairs.jsonl"
    if bt_path.exists():
        for i, line in enumerate(bt_path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            src, tgt = r["source"], r["target"]
            if src == tgt:
                continue
            se, pe = extract_entities(tgt), extract_entities(src)
            _, miss, unexp = _match_canonical_entity_counts(se, pe)
            if miss or unexp:
                continue
            cl = f"fwdom_{r.get('domain', f'bt_{i}')}"
            raw_candidates.append({"source": src, "target": tgt, "mode": "formal", "layer": "2b_backtrans", "cluster": cl, "license": "ODC-By-1.0+MIT"})

    # 2c. Layer 2c: Mined ambiguous FineWeb-2 pairs (re-mined strictly from fineweb_id_clean.jsonl!)
    amb_path = DATA_DIR / "ambig_mined.jsonl"
    if amb_path.exists():
        for line in amb_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if _shares_eval_trigram(r["source"], eval_trigrams):
                continue
            dom = r.get("cluster", "")
            # Normalize ALL FineWeb cluster prefixes (`ambig_`, `dom_`, `fwdom_`) to canonical `fwdom_<hostname>`
            if dom.startswith("ambig_"):
                parts = dom.split("_", 2)
                if len(parts) == 3:
                    dom = f"fwdom_{parts[2]}"
            elif dom.startswith("dom_"):
                dom = f"fwdom_{dom.removeprefix('dom_')}"
            raw_candidates.append({**r, "cluster": dom})

    # 3. Layer 3: Qwen3-32B generated dual-mode triplets (pilot_v2, full, boost_v2 — strictly trigram- & fuzz-filtered!)
    gen_dir = DATA_DIR / "gen"
    gen_trigram_dropped = 0
    for sub in sorted(gen_dir.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        tp = sub / "triplets.jsonl"
        if not tp.exists():
            continue
        is_boost = "boost" in sub.name
        for idx, line in enumerate(tp.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            src = r["messy"].strip()
            nm = r["norm"].strip()
            fm = r["formal"].strip()
            # Filter out any boosted row whose shorthand trigram matches an eval item
            if is_boost and _shares_eval_trigram(src, eval_trigrams):
                gen_trigram_dropped += 1
                continue
            # Strict entity validation with our fixed metrics.py
            se = extract_entities(src)
            if se:
                _, m_n, u_n = _match_canonical_entity_counts(se, extract_entities(nm))
                _, m_f, u_f = _match_canonical_entity_counts(se, extract_entities(fm))
                if m_n or u_n or m_f or u_f:
                    continue
            cl = f"qwen_{sub.name}_{idx}"
            cat = r.get("category", "general")
            raw_candidates.append({"source": src, "target": nm, "mode": "norm", "layer": f"3_qwen_{cat}", "cluster": cl, "license": "Apache-2.0"})
            raw_candidates.append({"source": src, "target": fm, "mode": "formal", "layer": f"3_qwen_{cat}", "cluster": cl, "license": "Apache-2.0"})
    print(f"Filtered {gen_trigram_dropped} boost rows sharing eval shorthand trigrams")

    # 4. Clean Identity (ID from FineWeb-2 clean tail 22k..40k, EN from FineWeb-Edu, procedural tech/code/CLI)
    for r in fw_clean_rows[22000:36000]:
        txt = r["text"]
        cl = f"fwdom_{r.get('domain', 'fw_id')}"
        m = "formal" if rng.random() < 0.5 else "norm"
        raw_candidates.append({"source": txt, "target": txt, "mode": m, "layer": "4_identity_id", "cluster": cl, "license": "ODC-By-1.0"})

    en_path = DATA_DIR / "fineweb_en_clean.jsonl"
    if en_path.exists():
        for i, line in enumerate(en_path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            txt = r["text"]
            cl = f"fwdom_{r.get('domain', f'en_{i}')}"
            raw_candidates.append({"source": txt, "target": txt, "mode": "norm", "layer": "4_identity_en", "cluster": cl, "license": "ODC-By-1.0"})
            raw_candidates.append({"source": txt, "target": txt, "mode": "formal", "layer": "4_identity_en", "cluster": cl, "license": "ODC-By-1.0"})

    raw_candidates.extend(_gen_procedural_entity_rows(rng, n_groups=1200))
    raw_candidates.extend(_gen_procedural_tech_identity(rng, n_groups=1200))
    raw_candidates.extend(_gen_everyday_slang_rows(rng))

    # Apply strict leak filter against BOTH dev/eval AND blind eval, deduplicate, and split by cluster!
    seen_pairs: set[tuple[str, str, str]] = set()
    train_unique: list[dict] = []
    val_unique: list[dict] = []
    val_clusters: set[str] = set()
    train_clusters: set[str] = set()
    dropped_leak = 0
    dropped_len = 0

    for r in raw_candidates:
        src = r["source"].strip()
        tgt = r["target"].strip()
        if not src or not tgt or len(src) > 360 or len(tgt) > 420:
            dropped_len += 1
            continue
        if _is_near_eval(src, leak_idx) or _is_near_eval(tgt, leak_idx):
            dropped_leak += 1
            continue
        pk = (r["mode"], _norm_key(src), _norm_key(tgt))
        if pk in seen_pairs:
            continue
        seen_pairs.add(pk)
        cl = r["cluster"]
        if _cluster_to_val(cl):
            val_clusters.add(cl)
            val_unique.append({**r, "source": src, "target": tgt})
        else:
            train_clusters.add(cl)
            train_unique.append({**r, "source": src, "target": tgt})

    # Verify strict cluster disjointness before adding KD teacher rows
    assert not (train_clusters & val_clusters), "Train/val cluster overlap!"

    # 5. Load teacher KD pseudo-labels from disjoint fineweb_id_distill.jsonl,
    #    strictly excluding ANY cluster/domain in val_clusters OR fw_clean_domains!
    kd_path = RUNS_DIR / "v02-byt5-small" / "teacher_pseudo.jsonl"
    kd_added = 0
    kd_dropped_domain = 0
    kd_dropped_entity = 0
    kd_dropped_leak = 0
    if kd_path.exists():
        # Map distill text -> domain from fineweb_id_distill.jsonl so we enforce domain disjointness
        distill_dom_map: dict[str, str] = {}
        dist_p = DATA_DIR / "fineweb_id_distill.jsonl"
        if dist_p.exists():
            for line in dist_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    dr = json.loads(line)
                    distill_dom_map[_norm_key(dr["text"])] = dr.get("domain", "distill_unknown")

        for line in kd_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            src, tgt = r["source"].strip(), r["target"].strip()
            cl = r.get("cluster", "kd_0")
            # Strip ALL known FineWeb prefixes (`fwdom_`, `distill_`, `dom_`, `kd_`) for true hostname disjointness
            dom = cl
            for pref in ("kd_", "fwdom_", "distill_", "dom_"):
                dom = dom.removeprefix(pref)
            if cl in val_clusters or f"fwdom_{dom}" in val_clusters or dom in fw_clean_domains:
                kd_dropped_domain += 1
                continue
            if _is_near_eval(src, leak_idx) or _is_near_eval(tgt, leak_idx):
                kd_dropped_leak += 1
                continue
            # Strict fixed metrics.py entity check on teacher KD rows!
            se = extract_entities(src)
            pe = extract_entities(tgt)
            _, miss, unexp = _match_canonical_entity_counts(se, pe)
            if miss or unexp:
                kd_dropped_entity += 1
                continue
            pk = (r["mode"], _norm_key(src), _norm_key(tgt))
            if pk in seen_pairs:
                continue
            seen_pairs.add(pk)
            kd_cl = f"kd_{cl}"
            train_clusters.add(kd_cl)
            train_unique.append({**r, "source": src, "target": tgt, "cluster": kd_cl})
            kd_added += 1

    print(
        f"Unique split: train={len(train_unique)} val={len(val_unique)} | "
        f"dropped_leak={dropped_leak} dropped_len={dropped_len} | "
        f"kd_added={kd_added} kd_drop_domain={kd_dropped_domain} kd_drop_entity={kd_dropped_entity} kd_drop_leak={kd_dropped_leak}"
    )

    # Prune exact train/val text collisions BEFORE building augmentations so no val sentence
    # can ever enter a concatenated multi-sentence training paragraph.
    val_src_set = {_norm_key(r["source"]) for r in val_unique}
    val_tgt_set = {_norm_key(r["target"]) for r in val_unique}
    pre_prune = len(train_unique)
    train_unique = [
        r for r in train_unique
        if _norm_key(r["source"]) not in val_src_set and _norm_key(r["target"]) not in val_tgt_set
    ]
    if pre_prune != len(train_unique):
        print(f"Pre-augmentation pruned {pre_prune - len(train_unique)} exact train/val text collisions")

    # 6. Train-ONLY Generalization Augmentations (ALL-CAPS / Title-Case + Multi-sentence 300-480 char paragraphs)
    aug_rows: list[dict] = []
    non_identity_train = [r for r in train_unique if not r["layer"].startswith("4_identity") and not r["layer"].startswith("1_stif_raw")]

    # 6a. ALL-CAPS & Title-Case (~4% of non-identity train rows)
    n_case_aug = min(6500, int(len(non_identity_train) * 0.04))
    for i, r in enumerate(rng.sample(non_identity_train, n_case_aug)):
        src = r["source"]
        if i % 2 == 0:
            aug_src = src.upper()
            layer_tag = "6a_aug_allcaps"
        else:
            aug_src = _to_title_case(src)
            layer_tag = "6a_aug_titlecase"
        if aug_src != src and not _is_near_eval(aug_src, leak_idx):
            aug_rows.append({**r, "source": aug_src, "layer": layer_tag})

    # 6b. Multi-sentence 300-480 char paragraphs (~7,000 train-only concatenated pairs)
    by_mode = {
        "norm": [r for r in non_identity_train if r["mode"] == "norm" and 60 <= len(r["source"]) <= 180],
        "formal": [r for r in non_identity_train if r["mode"] == "formal" and 60 <= len(r["source"]) <= 180],
    }
    for m in ("norm", "formal"):
        pool_m = by_mode[m]
        if len(pool_m) < 3:
            continue
        for i in range(3500):
            k_sents = rng.choice([2, 3])
            picks = rng.sample(pool_m, k_sents)
            s_joined = ". ".join(x["source"].rstrip(".!?") for x in picks) + "."
            t_joined = ". ".join(x["target"].rstrip(".!?") for x in picks) + "."
            if 260 <= len(s_joined) <= 480 and len(t_joined) <= 560:
                aug_rows.append({
                    "source": s_joined,
                    "target": t_joined,
                    "mode": m,
                    "layer": f"6b_aug_long_{m}",
                    "cluster": f"aug_long_{m}_{i}",
                    "license": "ODC-By-1.0+Apache-2.0",
                })

    # 7. Deliberate, explicitly recorded anchor upweighting (only inside train!)
    UPWEIGHT_LAYERS = {
        "1_stif_raw": 2,
        "1_stif_detok": 2,
        "5b_everyday_slang": 4,
        "5a_proc_entity": 2,
    }
    train_final: list[dict] = []
    for r in train_unique:
        mult = UPWEIGHT_LAYERS.get(r["layer"], 2 if r["layer"].startswith("3_qwen_") else 1)
        for _ in range(mult):
            train_final.append(r)
    train_final.extend(aug_rows)
    rng.shuffle(train_final)

    # 8. HARD MATHEMATICAL DISJOINTNESS ASSERTIONS (zero tolerance!)
    val_src_set = {_norm_key(r["source"]) for r in val_unique}
    val_tgt_set = {_norm_key(r["target"]) for r in val_unique}
    train_src_set = {_norm_key(r["source"]) for r in train_final}
    train_tgt_set = {_norm_key(r["target"]) for r in train_final}
    train_cl_set = {r["cluster"] for r in train_final}

    # Filter any accidental exact target collision with val_tgt_set (e.g. generic short sentence)
    if train_tgt_set & val_tgt_set or train_src_set & val_src_set:
        before = len(train_final)
        train_final = [
            r for r in train_final
            if _norm_key(r["source"]) not in val_src_set and _norm_key(r["target"]) not in val_tgt_set
        ]
        print(f"Pruned {before - len(train_final)} exact train/val text collisions for 100% strict disjointness")
        train_src_set = {_norm_key(r["source"]) for r in train_final}
        train_tgt_set = {_norm_key(r["target"]) for r in train_final}
        train_cl_set = {r["cluster"] for r in train_final}

    assert not (train_cl_set & val_clusters), "FATAL: train/val cluster overlap!"
    assert not (train_src_set & val_src_set), "FATAL: train/val source overlap!"
    assert not (train_tgt_set & val_tgt_set), "FATAL: train/val target overlap!"
    assert not (train_src_set & exact_eval), "FATAL: train/eval source overlap!"
    assert not (train_tgt_set & exact_eval), "FATAL: train/eval target overlap!"
    assert not (val_src_set & exact_eval), "FATAL: val/eval source overlap!"

    # Write package (eval_blind is intentionally NOT copied into train_pkg_v5!)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_final) + "\n", encoding="utf-8"
    )
    (out_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_unique) + "\n", encoding="utf-8"
    )
    shutil.copy2(DATA_DIR / "stif_dev.jsonl", out_dir / "stif_dev.jsonl")
    if (out_dir / "eval").exists():
        shutil.rmtree(out_dir / "eval")
    shutil.copytree(DATA_DIR / "eval", out_dir / "eval")

    train_unique_exact = len({(r["mode"], r["source"], r["target"]) for r in train_final})
    train_unique_mode_source = len({(r["mode"], r["source"]) for r in train_final})
    manifest = {
        "package": "train_pkg_v5",
        "train_total_rows": len(train_final),
        "train_unique_rows": train_unique_exact,
        "train_unique_mode_source": train_unique_mode_source,
        "val_rows": len(val_unique),
        "train_clusters": len(train_cl_set),
        "val_clusters": len(val_clusters),
        "upweight_policy": {**UPWEIGHT_LAYERS, "3_qwen_*": 2},
        "disjointness_verified": {
            "train_val_cluster_overlap": 0,
            "train_val_source_overlap": 0,
            "train_val_target_overlap": 0,
            "train_eval_dev_and_blind_exact_overlap": 0,
            "eval_blind_excluded_from_upload": True,
        },
        "layer_counts_train": dict(Counter(r["layer"] for r in train_final).most_common()),
        "layer_counts_val": dict(Counter(r["layer"] for r in val_unique).most_common()),
    }
    (out_dir / "PACKAGE_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("DONE! PACKAGE_MANIFEST:", json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

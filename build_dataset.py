"""Step 3d: Assemble deduplicated, leak-checked dual-mode training & validation datasets.

Combines all 3 permissive layers + clean identity twins:
  - Layer 1 (MIT): STIF-Indonesia train (entity-instantiated + placeholder-preserving)
  - Layer 2a (ODC-By + MIT): FineWeb-2 ind_Latn corrupted via EmpiricalCorruptor
  - Layer 2b (ODC-By + MIT): FineWeb-2 ind_Latn back-translated via STIF-train reverse model
  - Layer 3 (Apache-2.0): Qwen3-30B-A3B dual-mode (messy, norm, formal) triplets
  - Clean identity twins (~12%): clean FineWeb Indonesian, clean FineWeb-Edu English,
    and clean URL/email/code/address/order strings mapped identically in both modes.

Enforces strict leak prevention against ALL frozen eval sets in `data/eval/*.jsonl`
(exact + rapidfuzz >= 88 fuzzy blocking) and domain/cluster-disjoint train/val splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from rapidfuzz import fuzz

from baseline import detokenize_moses
from corrupt import EmpiricalCorruptor

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
EVAL_DIR = DATA_DIR / "eval"


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def stable_bucket(key: str) -> int:
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) % 100


def instantiate_stif_placeholders(src: str, tgt: str, rng: random.Random) -> tuple[str, str]:
    pools = {
        "xxxnumberxxx": lambda: str(rng.choice([2, 3, 4, 5, 7, 10, 12, 15, 20, 24, 30, 50, 100, 150])),
        "xxxuserxxx": lambda: rng.choice(["@cs_toko", "@admin_id", "@gojekindonesia", "@telkomsel", "@pln_123", "@kai121", "@tokopediacare"]),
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


def load_eval_strings() -> tuple[set[str], list[str]]:
    exact: set[str] = set()
    all_strs: list[str] = []
    for p in sorted(EVAL_DIR.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("source", "target"):
                val = norm_key(r.get(k, ""))
                if val:
                    exact.add(val)
                    all_strs.append(val)
    return exact, list(dict.fromkeys(all_strs))


def is_leaked(text: str, exact_set: set[str], eval_list: list[str], fuzzy_threshold: float = 90.0) -> bool:
    nk = norm_key(text)
    if nk in exact_set:
        return True
    # Fast length-filtered fuzzy check against curated eval slices (~600 strings)
    nlen = len(nk)
    for ev in eval_list:
        if abs(len(ev) - nlen) > max(12, int(0.18 * nlen)):
            continue
        if fuzz.ratio(nk, ev) >= fuzzy_threshold:
            return True
    return False


def make_synthetic_clean_tech(n: int, rng: random.Random) -> list[str]:
    pkgs = ["numpy", "pandas", "fastapi", "uvicorn", "pytest", "torch", "requests", "pydantic", "scipy", "httpx", "typer", "ruff", "black", "flask", "django"]
    npm_pkgs = ["react", "next", "vite", "typescript", "tailwindcss", "eslint", "zod", "axios", "express", "prisma"]
    tables = ["users", "orders", "invoices", "payments", "shipments", "products", "sessions", "tickets"]
    cols = ["id", "status", "total", "created_at", "email", "amount", "code", "updated_at"]
    templates = [
        lambda: f"https://toko{rng.randint(1,99)}.id/order/{rng.randint(10000,99999)}",
        lambda: f"https://docs.example.co.id/v{rng.randint(1,4)}/api/item-{rng.randint(100,999)}",
        lambda: f"https://github.com/{rng.choice(['merah','indo','dev','open'])}/{rng.choice(['norm','nlp','api','cli'])}",
        lambda: f"{rng.choice(['cs','admin','finance','billing','info','ops','dev'])}@{rng.choice(['merah','nusantara','kirim','bintang','surya','pelita'])}.co.id",
        lambda: f"INV-2026-{rng.randint(1000,9999)} / Rp {rng.choice(['45.000','120.000','350.000','1.250.000','2.750.000'])}",
        lambda: f"Rp {rng.choice(['15rb','50rb','150rb','500rb','2jt','10jt','25jt'])} / {rng.choice(['BCA','BRI','BNI','Mandiri'])} {rng.randint(1000000000,9999999999)}",
        lambda: f"SPXID{rng.randint(1000000000,9999999999)}",
        lambda: f"+62 8{rng.randint(11,59)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}",
        lambda: f"08{rng.randint(11,59)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}",
        lambda: f"Jl. {rng.choice(['Sudirman','Thamrin','Gatot Subroto','Kemang Raya','Raya Canggu','Diponegoro','Asia Afrika','Dago'])} No. {rng.randint(1,220)}, {rng.choice(['Jakarta','Bandung','Surabaya','Denpasar','Yogyakarta'])} {rng.randint(10110,80571)}",
        lambda: f"#ORD-{rng.randint(10000,99999)} | BCA {rng.randint(1000000000,9999999999)} | {rng.randint(8,21):02d}.{rng.choice(['00','15','30','45'])} WIB",
        # Diverse lowercase CLI, package manager, shell, SQL, and dev snippets
        lambda: f"pip install {' '.join(rng.sample(pkgs, rng.randint(1, 3)))}",
        lambda: f"uv add {' '.join(rng.sample(pkgs, rng.randint(1, 2)))}",
        lambda: f"npm install {' '.join(rng.sample(npm_pkgs, rng.randint(1, 3)))}",
        lambda: f"pnpm run {rng.choice(['dev','build','test','lint','typecheck'])}",
        lambda: f"git {rng.choice(['status','pull origin main','push -u origin feat/v2','checkout -b fix/parser','diff --stat'])}",
        lambda: f"git commit -m \"{rng.choice(['fix','feat','chore'])}: update {rng.choice(['config','readme','tests','schema'])}\"",
        lambda: f"python3 {rng.choice(['train.py','eval.py','serve.py','export.py'])} --batch-size {rng.choice([16,32,64])} --epochs {rng.randint(2,8)}",
        lambda: f"curl -sL https://api.example.id/v1/{rng.choice(tables)}/{rng.randint(10,999)}",
        lambda: f"docker compose {rng.choice(['up -d','down','logs -f api','ps'])}",
        lambda: f"SELECT {rng.choice(cols)}, {rng.choice(cols)} FROM {rng.choice(tables)} WHERE id = {rng.randint(1,9999)};",
        lambda: f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:00+07:00",
        lambda: f"export {rng.choice(['PORT','NODE_ENV','LOG_LEVEL','WORKERS'])}={rng.choice(['8080','production','info','4'])}",
    ]
    out: list[str] = []
    for _ in range(n):
        out.append(rng.choice(templates)())
    return out


def make_synthetic_entity_hardening(n: int, rng: random.Random) -> list[tuple[str, str, str]]:
    """Programmatic Indonesian sentences drilling exact entity/unit/acronym preservation."""
    hospitals = ["RS Pondok Indah", "RS Siloam", "RS Medistra", "RS Hasan Sadikin", "RS Hermina", "RS Premier Bintaro", "RS Sanglah"]
    doctors = ["dr. Agus Santoso", "dr. Rina Wijaya", "dr. Budi Hartono", "dr. Dewi Kusuma", "dr. Hendra Putra"]
    streets = ["Jl. Kemang Raya No. 18", "Jl. Sudirman Kav. 52", "Jl. Raya Canggu No. 45", "Jl. Diponegoro No. 12", "Jl. Braga No. 77"]
    banks = ["BCA", "Mandiri", "BRI", "BNI", "BSI"]
    acronyms = ["GBK", "MRT", "KRL", "PLN", "PAM", "WFH", "COD", "KTP", "SIM", "BPJS"]
    out: list[tuple[str, str, str]] = []
    for _ in range(n):
        kind = rng.randint(0, 5)
        jt = f"Rp {rng.choice(['2jt', '5jt', '8jt', '12jt', '15jt', '25jt', '3,5jt', '4,5jt'])}"
        rb = f"Rp {rng.choice(['25rb', '50rb', '75rb', '100rb', '150rb', '250rb', '350rb', '500rb'])}"
        bare_rb = f"{rng.choice(['50rb', '100rb', '200rb', '300rb', '500rb', '750rb'])}"
        acct = str(rng.randint(1000000000, 9999999999))
        bank = rng.choice(banks)
        t1 = f"{rng.randint(7,16):02d}.{rng.choice(['00','15','30','45'])}"
        t2 = f"{rng.randint(17,22):02d}.{rng.choice(['00','15','30','45'])}"
        hosp = rng.choice(hospitals)
        doc = rng.choice(doctors)
        street = rng.choice(streets)
        acr = rng.choice(acronyms)
        flt = f"{rng.choice(['GA','JT','QG','ID','KA'])}-{rng.randint(12,998)}"
        if kind == 0:
            m = f"dp apartemen {jt} udh sy tr ke {bank} {acct} jam {t1} ya pak"
            nm = f"DP apartemen {jt} udah saya transfer ke {bank} {acct} jam {t1} ya pak"
            fm = f"Uang muka apartemen {jt} sudah saya transfer ke {bank} {acct} pukul {t1} ya, Pak"
        elif kind == 1:
            m = f"token pln {bare_rb} no meter {acct} udh sy beli td pg jam {t1}"
            nm = f"Token PLN {bare_rb} nomor meter {acct} udah saya beli tadi pagi jam {t1}"
            fm = f"Token PLN {bare_rb} nomor meter {acct} sudah saya beli tadi pagi pukul {t1}"
        elif kind == 2:
            m = f"jadwal kontrol {doc} d {hosp} hr rabu jam {t1} - {t2} ya bu"
            nm = f"Jadwal kontrol {doc} di {hosp} hari Rabu jam {t1} - {t2} ya bu"
            fm = f"Jadwal kontrol {doc} di {hosp} hari Rabu pukul {t1} - {t2} ya, Bu"
        elif kind == 3:
            m = f"pesawat {flt} dr CGK jam {t1} WIB menuju DPS biaya bagasi {rb}"
            nm = f"Pesawat {flt} dari CGK jam {t1} WIB menuju DPS biaya bagasi {rb}"
            fm = f"Pesawat {flt} dari CGK pukul {t1} WIB menuju DPS dengan biaya bagasi {rb}"
        elif kind == 4:
            m = f"kirim paket k {street} ongkirnya {rb} bayar {acr} aja ya kak"
            nm = f"Kirim paket ke {street} ongkirnya {rb} bayar {acr} aja ya kak"
            fm = f"Kirimkan paket ke {street}, ongkos kirimnya {rb}, bayar {acr} saja ya, Kak"
        else:
            m = f"ntar sore kl ga ujan kt ketemu d {acr.lower()} jam {t2} ya tmn2"
            nm = f"Nanti sore kalau tidak hujan kita ketemu di {acr} jam {t2} ya teman-teman"
            fm = f"Nanti sore jika tidak hujan kita bertemu di {acr} pukul {t2} ya, teman-teman"
        out.append((m, nm, fm))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=20261128)
    p.add_argument("--fw-formal-n", type=int, default=22000)
    p.add_argument("--fw-norm-n", type=int, default=14000)
    p.add_argument("--clean-id-n", type=int, default=4000)
    p.add_argument("--clean-en-n", type=int, default=2500)
    p.add_argument("--clean-tech-n", type=int, default=2200)
    p.add_argument("--entity-harden-n", type=int, default=1200)
    p.add_argument("--triplets-paths", type=Path, nargs="*", default=None)
    p.add_argument("--backtrans-path", type=Path, default=None)
    p.add_argument("--extra-pairs", type=Path, nargs="*", default=None)
    p.add_argument("--stif-copies", type=int, default=3)
    p.add_argument("--out-dir", type=Path, default=DATA_DIR)
    args = p.parse_args()

    rng = random.Random(args.seed)
    exact_eval, eval_list = load_eval_strings()
    print(f"Loaded eval leak guard: {len(exact_eval)} exact strings, {len(eval_list)} unique strings")

    corruptor = EmpiricalCorruptor.from_indocollex()

    all_records: list[dict] = []
    dropped_leaks = 0

    def add_record(source: str, target: str, mode: str, layer: str, cluster: str, license_str: str) -> None:
        nonlocal dropped_leaks
        source = re.sub(r"\s+", " ", source).strip()
        target = re.sub(r"\s+", " ", target).strip()
        if not source or not target or len(source) > 300 or len(target) > 340:
            return
        if is_leaked(source, exact_eval, eval_list) or is_leaked(target, exact_eval, eval_list):
            dropped_leaks += 1
            return
        all_records.append(
            {
                "source": source,
                "target": target,
                "mode": mode,
                "layer": layer,
                "cluster": cluster,
                "license": license_str,
            }
        )

    # --- Layer 1: MIT STIF-Indonesia train ---
    stif_train_path = DATA_DIR / "stif_train.jsonl"
    stif_rows = [json.loads(l) for l in stif_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in stif_rows:
        # 1a. Keep 1x exact placeholder-preserving copy (detokenized + raw) so STIF placeholders pass cleanly
        raw_src = r["source"]
        raw_tgt = r["target"]
        detok_src = detokenize_moses(raw_src)
        detok_tgt = detokenize_moses(raw_tgt)
        if detok_tgt:
            detok_tgt_cap = detok_tgt[0].upper() + detok_tgt[1:]
        else:
            detok_tgt_cap = detok_tgt
        add_record(detok_src, detok_tgt_cap, "formal", "1_stif_detok", f"stif_{r['id']}", "MIT")
        # 1b. Entity-instantiated realistic copies
        for c_idx in range(args.stif_copies):
            s_inst, t_inst = instantiate_stif_placeholders(detok_src, detok_tgt_cap, rng)
            add_record(s_inst, t_inst, "formal", "1_stif_inst", f"stif_{r['id']}", "MIT")
    print(f"After Layer 1 (STIF-train MIT): {len(all_records)} records")

    # --- Layer 2a: FineWeb-2 ind_Latn + Empirical IndoCollex Corruptor ---
    fw_id_path = DATA_DIR / "fineweb_id_clean.jsonl"
    fw_id_rows = [json.loads(l) for l in fw_id_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(fw_id_rows)

    # Disjoint pools within FineWeb-2: formal-corrupted, norm-corrupted, clean-identity
    total_fw_needed = args.fw_formal_n + args.fw_norm_n + args.clean_id_n
    if total_fw_needed > len(fw_id_rows):
        raise ValueError(
            f"Requested {total_fw_needed} FineWeb-ID rows but only {len(fw_id_rows)} available!"
        )
    idx = 0
    for r in fw_id_rows[idx : idx + args.fw_formal_n]:
        clean = r["text"]
        messy = corruptor.corrupt(clean, mode="formal", rng=rng)
        if messy.lower() != clean.lower():
            add_record(messy, clean, "formal", "2a_fw_corrupt_formal", f"dom_{r['domain']}", "ODC-By-1.0+MIT")
    idx += args.fw_formal_n

    for r in fw_id_rows[idx : idx + args.fw_norm_n]:
        clean = r["text"]
        messy = corruptor.corrupt(clean, mode="norm", rng=rng)
        if messy.lower() != clean.lower():
            add_record(messy, clean, "norm", "2a_fw_corrupt_norm", f"dom_{r['domain']}", "ODC-By-1.0+MIT")
    idx += args.fw_norm_n

    # Clean Indonesian identity twins (both modes!)
    for r in fw_id_rows[idx : idx + args.clean_id_n]:
        clean = r["text"]
        for m in ("norm", "formal"):
            add_record(clean, clean, m, "4_identity_id", f"dom_{r['domain']}", "ODC-By-1.0")
    print(f"After Layer 2a + clean ID identity: {len(all_records)} records")

    # Clean English identity twins (both modes!)
    fw_en_path = DATA_DIR / "fineweb_en_clean.jsonl"
    if fw_en_path.exists():
        fw_en_rows = [json.loads(l) for l in fw_en_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(fw_en_rows)
        for r in fw_en_rows[: args.clean_en_n]:
            clean = r["text"]
            for m in ("norm", "formal"):
                add_record(clean, clean, m, "4_identity_en", f"dom_{r['domain']}", "ODC-By-1.0")

    # Clean technical/entity identity twins (both modes!)
    for t_idx, txt in enumerate(make_synthetic_clean_tech(args.clean_tech_n, rng)):
        for m in ("norm", "formal"):
            add_record(txt, txt, m, "4_identity_tech", f"tech_{t_idx % 80}", "Apache-2.0")

    # Entity-hardened synthetic messages (Rp XXjt, XXrb, RS Hospital, dr. Name, flight codes, acronyms)
    for e_idx, (msrc, n_tgt, f_tgt) in enumerate(make_synthetic_entity_hardening(args.entity_harden_n, rng)):
        add_record(msrc, n_tgt, "norm", "3b_entity_harden", f"eh_{e_idx % 80}", "Apache-2.0")
        add_record(msrc, f_tgt, "formal", "3b_entity_harden", f"eh_{e_idx % 80}", "Apache-2.0")
    print(f"After clean EN + tech identity + entity hardening: {len(all_records)} records")

    # --- Layer 2b: Reverse Back-Translation (STIF-train -> FineWeb-2) ---
    bt_path = args.backtrans_path
    if bt_path is None:
        cands = sorted((ROOT / "runs").glob("rev-*/backtrans_pairs.jsonl"))
        bt_path = cands[-1] if cands else None
    if bt_path and bt_path.exists():
        bt_rows = [json.loads(l) for l in bt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in bt_rows:
            add_record(r["source"], r["target"], "formal", "2b_backtrans", f"dom_{r.get('domain', 'unknown')}", "ODC-By-1.0+MIT")
        print(f"After Layer 2b (backtrans from {bt_path}): {len(all_records)} records")
    else:
        print("Note: No Layer 2b backtrans_pairs.jsonl found yet; skipping Layer 2b.")

    # --- Layer 3: Apache-2.0 Qwen3 Dual-Mode Triplets ---
    triplet_files = args.triplets_paths
    if triplet_files is None:
        triplet_files = [
            p for p in sorted((DATA_DIR / "gen").glob("*/triplets.jsonl"))
            if not p.parent.name.startswith("_")
        ]
    qwen_triplets = 0
    for tf in triplet_files:
        if not tf.exists():
            continue
        for line in tf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            slice_t = r.get("slice_type", "general")
            cluster = f"qwen_{r.get('seed_id', r.get('id', 'x'))}"
            add_record(r["messy"], r["norm"], "norm", f"3_qwen_{slice_t}", cluster, "Apache-2.0")
            add_record(r["messy"], r["formal"], "formal", f"3_qwen_{slice_t}", cluster, "Apache-2.0")
            qwen_triplets += 1
    print(f"After Layer 3 ({qwen_triplets} Qwen3 triplets): {len(all_records)} records | dropped_leaks={dropped_leaks}")

    # Optional extra pairs (e.g. teacher-distilled pseudo-labels)
    if args.extra_pairs:
        extra_cnt = 0
        for ep in args.extra_pairs:
            if not ep.exists():
                continue
            for line in ep.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                add_record(
                    r["source"],
                    r["target"],
                    r["mode"],
                    r.get("layer", "kd_teacher"),
                    r.get("cluster", "kd_0"),
                    r.get("license", "ODC-By-1.0+Apache-2.0"),
                )
                extra_cnt += 1
        print(f"After extra pairs ({extra_cnt}): {len(all_records)} records")

    # Deduplicate strictly by (mode, norm_source, norm_target)
    deduped: list[dict] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for rec in all_records:
        key = (rec["mode"], norm_key(rec["source"]), norm_key(rec["target"]))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        deduped.append(rec)

    # Cluster-disjoint split: ~96% train, ~4% val (keeping all STIF train rows in train; STIF dev is separate)
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for rec in deduped:
        if rec["layer"].startswith("1_stif"):
            train_rows.append(rec)
        elif stable_bucket(rec["cluster"]) < 4:
            val_rows.append(rec)
        else:
            train_rows.append(rec)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    stats = {
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "dropped_leaks": dropped_leaks,
        "train_by_mode": dict(Counter(r["mode"] for r in train_rows)),
        "val_by_mode": dict(Counter(r["mode"] for r in val_rows)),
        "train_by_layer": dict(Counter(r["layer"] for r in train_rows).most_common()),
        "identity_pct": round(
            100.0 * sum(1 for r in train_rows if r["layer"].startswith("4_identity")) / max(1, len(train_rows)),
            2,
        ),
    }
    (args.out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

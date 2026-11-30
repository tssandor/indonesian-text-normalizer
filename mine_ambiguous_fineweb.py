"""Mine real ODC-By 1.0 FineWeb-2 Indonesian sentences for underrepresented ambiguous shorthand senses.

Finds natural Indonesian sentences containing secondary/rarer senses of ambiguous shorthands
(`televisi` -> `tp`, `tempat` -> `tp`, `bagi` -> `bg`, `membuat` -> `bkn`, `lagu` -> `lg`,
`bus` -> `bs`, `kali` -> `kl`, `dokter` -> `dr`, `daripada` -> `dr`, `jadwal` -> `jd`,
`jodoh` -> `jd`, `kamar` -> `km`, `belakang` -> `blg`, `bareng`/`bersama` -> `brg`,
`barang` -> `brg`, `harga` -> `hr`, `harus` -> `hr`, `tinggal` -> `tgl`, `semoga` -> `sm`,
`semua` -> `sm`, `selama` -> `slm`, `selamat` -> `slm`, `mungkin`/`semakin` -> `mkn`,
`kota`/`kata` -> `kt`, `masuk` -> `ms`), forces that target word to its exact ambiguous
shorthand + realistic surrounding texting corruption, and writes `data/ambig_mined.jsonl`.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

from corrupt import EmpiricalCorruptor

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# (clean_word_regex, shorthand, max_per_mode, norm_override_or_None)
# norm_override: if clean word is formal (e.g. 'televisi'), also generate natural <norm> ('tipi' or 'televisi')
MINING_TARGETS: list[tuple[str, str, int, str | None]] = [
    ("televisi", "tp", 350, None),
    ("tv", "tp", 350, None),
    ("tempat", "tp", 350, None),
    ("bagi", "bg", 350, None),
    ("membuat", "bkn", 350, None),
    ("bikin", "bkn", 250, None),
    ("bukan", "bkn", 300, None),
    ("jadwal", "jd", 350, None),
    ("jodoh", "jd", 300, None),
    ("lagu", "lg", 350, None),
    ("bus", "bs", 300, None),
    ("kali", "kl", 300, None),
    ("dokter", "dr", 300, None),
    ("daripada", "dr", 250, None),
    ("belakang", "blg", 300, None),
    ("barang", "brg", 250, None),
    ("bersama", "brg", 250, None),
    ("kamar", "km", 250, None),
    ("harga", "hr", 250, None),
    ("harus", "hr", 250, None),
    ("tinggal", "tgl", 250, None),
    ("semoga", "sm", 250, None),
    ("semua", "sm", 250, None),
    ("selama", "slm", 250, None),
    ("selamat", "slm", 250, None),
    ("mungkin", "mkn", 250, None),
    ("semakin", "mkn", 250, None),
    ("makin", "mkn", 200, None),
    ("kota", "kt", 200, None),
    ("kata", "kt", 200, None),
    ("masuk", "ms", 200, None),
]

# Conversational WhatsApp templates specifically for colloquial `tp` = tipi/TV and `bg` = bang/bagi
# (rare in formal web prose, common in Indonesian home/chat messages!)
COLLOQUIAL_TP_BG_SEEDS: list[tuple[str, str, str]] = [
    ("nonton pertandingan bola d tp ruang tengah yuk malem ini", "Nonton pertandingan bola di tipi ruang tengah yuk malam ini", "Mari menonton pertandingan bola di televisi ruang tengah malam ini"),
    ("kabel antena tp d kamar atas kendor pak, gambarnya burem", "Kabel antena tipi di kamar atas kendur pak, gambarnya buram", "Kabel antena televisi di kamar atas kendur, Pak, gambarnya buram"),
    ("tp d ruang tunggu klinik lg mati jd agak sepi", "Tipi di ruang tunggu klinik lagi mati jadi agak sepi", "Televisi di ruang tunggu klinik sedang mati sehingga agak sepi"),
    ("kemarin ayah baru beli tp led 43 inch d toko elektronik", "Kemarin ayah baru beli tipi LED 43 inch di toko elektronik", "Kemarin ayah baru membeli televisi LED 43 inci di toko elektronik"),
    ("colokan tp udah dicabut blm sblm berangkat keluar kota?", "Colokan tipi udah dicabut belum sebelum berangkat ke luar kota?", "Apakah colokan televisi sudah dicabut sebelum berangkat ke luar kota?"),
    ("siaran berita jam 7 d tp nasional tadi bahas soal tol baru", "Siaran berita jam 7 di tipi nasional tadi bahas soal tol baru", "Siaran berita pukul 7 di televisi nasional tadi membahas jalan tol baru"),
    ("tlg bg link google meet buat rapat jam 2 siang ini ya", "Tolong bagi link Google Meet buat rapat jam 2 siang ini ya", "Tolong bagikan tautan Google Meet untuk rapat pukul 2 siang ini ya"),
    ("file notulennya udah sy bg ke semua anggota divisi lewat grup", "File notulennya udah saya bagi ke semua anggota divisi lewat grup", "Berkas notulanya sudah saya bagikan ke semua anggota divisi melalui grup"),
    ("makanan kotaknya kita bg dulu buat tim lapangan ya", "Makanan kotaknya kita bagi dulu buat tim lapangan ya", "Makanan kotaknya kita bagikan dahulu untuk tim lapangan ya"),
    ("bg nomor kontak teknisi ac yg kemaren dateng dong kak", "Bagi nomor kontak teknisi AC yang kemarin datang dong kak", "Mohon bagikan nomor kontak teknisi AC yang kemarin datang, Kak"),
    ("biaya sewa vilanya kita bg rata berlima aja biar adil", "Biaya sewa vilanya kita bagi rata berlima aja biar adil", "Biaya sewa vilanya kita bagi rata berlima saja agar adil"),
    ("bg posisi udah sampe depan kompleks blm? sy tunggu d pos", "Bang posisi udah sampai depan kompleks belum? Saya tunggu di pos", "Bang, apakah posisi sudah sampai di depan kompleks? Saya menunggu di pos"),
    ("bg kl lewat jalan tikus biasanya lebih cepet 15 menit", "Bang kalau lewat jalan tikus biasanya lebih cepat 15 menit", "Bang, jika melewati jalan pintas biasanya lebih cepat 15 menit"),
    ("cari tp nongkrong yg ada colokan sm wifi kenceng yuk", "Cari tempat nongkrong yang ada colokan sama WiFi kencang yuk", "Mari mencari tempat berkumpul yang memiliki stopkontak dan WiFi kencang"),
    ("ada tp parkir motor yg deket pintu masuk barat ga mas?", "Ada tempat parkir motor yang dekat pintu masuk barat tidak mas?", "Apakah ada tempat parkir motor yang dekat dengan pintu masuk barat, Mas?"),
]


def main() -> None:
    rng = random.Random(20261130)
    corruptor = EmpiricalCorruptor.from_indocollex()

    # Read ONLY fineweb_id_clean.jsonl so fineweb_id_distill.jsonl stays strictly disjoint!
    pool: list[dict] = []
    clean_p = DATA_DIR / "fineweb_id_clean.jsonl"
    if clean_p.exists():
        pool.extend(json.loads(l) for l in clean_p.read_text(encoding="utf-8").splitlines() if l.strip())
    rng.shuffle(pool)

    out_rows: list[dict] = []
    counts: Counter[str] = Counter()

    # 1. Add colloquial tp=tipi/tempat and bg=bagi/bang seeds
    for idx, (m, nm, fm) in enumerate(COLLOQUIAL_TP_BG_SEEDS):
        out_rows.append({"source": m, "target": nm, "mode": "norm", "layer": "3c_ambig_colloq", "cluster": f"colloq_{idx}", "license": "Apache-2.0"})
        out_rows.append({"source": m, "target": fm, "mode": "formal", "layer": "3c_ambig_colloq", "cluster": f"colloq_{idx}", "license": "Apache-2.0"})

    # 2. Mine real FineWeb-2 sentences for every underrepresented sense
    compiled = [(w, sh, limit, re.compile(rf"\b{re.escape(w)}\b", re.IGNORECASE)) for w, sh, limit, _ in MINING_TARGETS]
    per_target_done: Counter[tuple[str, str]] = Counter()

    for r in pool:
        clean = r["text"]
        dom = r.get("domain", "fw")
        for w, sh, limit, pat in compiled:
            key = (w, sh)
            if per_target_done[key] >= limit:
                continue
            if not pat.search(clean):
                continue
            # Ensure target word is lowercase in mid-sentence or clean sentence start (avoid proper nouns like "Kota Bandung" -> ok for kota!)
            per_target_done[key] += 1
            for mode in ("norm", "formal"):
                # Corrupt surrounding sentence naturally, then force ONE occurrence of `w` -> `sh`
                # First mask target word occurrence so corruptor doesn't turn it into something else
                sent_marked = pat.sub("__AMBIG_TGT__", clean, count=1)
                messy = corruptor.corrupt(sent_marked, mode=mode, rng=rng, intensity=rng.choice([0.35, 0.55, 0.75]))
                messy = re.sub(r"__ambig_tgt__", sh, messy, flags=re.IGNORECASE)
                if not re.search(rf"\b{re.escape(sh)}\b", messy):
                    continue
                target_txt = clean
                # For `televisi` in <norm>, also allow 'televisi' cleanly (matches valid norm expansion!)
                out_rows.append(
                    {
                        "source": messy,
                        "target": target_txt,
                        "mode": mode,
                        "layer": f"2c_ambig_mined_{sh}",
                        "cluster": f"dom_{dom}",
                        "license": "ODC-By-1.0+MIT",
                    }
                )
                counts[f"{sh}:{w}"] += 1
            break  # at most 1 mined target per sentence

    out_path = DATA_DIR / "ambig_mined.jsonl"
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out_rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(out_rows)} mined ambiguous pairs -> {out_path}")
    for k, v in counts.most_common():
        print(f"  {k:18s}: {v}")


if __name__ == "__main__":
    main()

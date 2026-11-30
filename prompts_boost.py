"""Surgical Layer 3b Booster Prompts targeting exact v01-byt5-small failure modes.

Focuses 100% of batches on the three highest-leverage improvements found by `analyze_errors.py`:
  1. 55% Hard Ambiguous Shorthand Contrast Pairs — heavily weighted on the exact keys that
     missed in v01 (`tp` [tapi/tipi/tempat], `jd` [jadi/jodoh/jadwal], `bg` [bang/bagi],
     `bkn` [bukan/bikin], `mkn` [makan/makin/mungkin], `dr` [dari/dokter/daripada],
     `slm` [salam/selama/selamat], `sm` [sama/semua/semoga]) plus all other contrasting keys.
  2. 25% Entity-Hardened Messages — specifically drilling `Rp XXjt`, `Rp XX,Xjt`, `Rp XXrb`,
     `XXrb`, `RS <Hospital>`, `dr. <Doctor>`, `Jl. <Street>`, `PT/CV <Company>`, flight/train
     codes (`GA-xxx`, `KA-xx`), and Indonesian acronyms (`GBK`, `MRT`, `KRL`, `PLN`, `DP`, `WFH`, `COD`).
  3. 20% Crisp <norm> vs <formal> Register Contrast — Jaksel, marketplace, WhatsApp, and
     casual banter where `<norm>` keeps casual tone + English words untouched while `<formal>`
     rewrites cleanly into idiomatic Bahasa Baku (no literal calques, no leftover `wkwk`/`hahaha`).
"""

from __future__ import annotations

import random

from prompts import (
    CITIES,
    NAMES,
    STREETS,
    SYSTEM_PROMPT,
    PromptSeed,
    extract_json_object,
    validate_triplet,
)

# Weighted toward exact hard ambiguous keys observed in v01 error analysis
HARD_AMBIGUOUS_SPECS = [
    # Extra weight on tp, jd, bg, bkn, mkn, dr, slm, sm
    ("tp", "tipi/televisi vs tempat vs tapi", "2 triplets where 'tp' means 'tipi' (formal: 'televisi', e.g., nonton tp, remote tp, matiin tp, kabel tp), 1 where 'tp' means 'tempat', and 1 where 'tp' means 'tapi'."),
    ("tp", "tempat vs tipi/televisi vs tapi", "2 triplets where 'tp' means 'tempat' (e.g., tp makan, tp parkir, tp duduk, tp kerja), 1 where 'tp' means 'tipi' (formal: 'televisi'), and 1 where 'tp' means 'tapi'."),
    ("jd", "jadwal vs jodoh vs jadi", "2 triplets where 'jd' means 'jadwal' (e.g., jd kereta, jd meeting, jd dokter, jd pesawat, jd ujian), 1 where 'jd' means 'jodoh', and 1 where 'jd' means 'jadi'."),
    ("jd", "jodoh vs jadwal vs jadi", "2 triplets where 'jd' means 'jodoh' (e.g., urusan jd, dapat jd, sudah jd), 1 where 'jd' means 'jadwal', and 1 where 'jd' means 'jadi'."),
    ("bg", "bang vs bagi", "2 triplets where 'bg' means 'bang' (addressing a driver/man, e.g. 'makasih ya bg', 'bg posisi dimana?') and 2 where 'bg' means 'bagi' (verb: bagi/bagikan, e.g. 'bg linknya', 'bg rata kuenya')."),
    ("bg", "bagi vs bang", "2 triplets where 'bg' means 'bagi' (bagikan link/dokumen/makanan/tugas) and 2 where 'bg' means 'bang' (sapaan mas/abang)."),
    ("bkn", "bikin vs bukan", "2 triplets where 'bkn' means 'bikin' (formal: membuat, e.g. 'lg bkn kopi', 'bkn laporan', 'bkn macet', 'bkn desain') and 2 where 'bkn' means 'bukan' (negation, e.g. 'bkn warna hitam', 'bkn salah kamu')."),
    ("bkn", "bukan vs bikin", "2 triplets where 'bkn' means 'bukan' (explicit contrast 'X bkn Y') and 2 where 'bkn' means 'bikin' (formal: membuat)."),
    ("mkn", "mungkin vs makin vs makan", "2 triplets where 'mkn' means 'mungkin', 1 where 'mkn' means 'makin' (formal: semakin), and 1 where 'mkn' means 'makan'."),
    ("mkn", "makin vs makan vs mungkin", "2 triplets where 'mkn' means 'makin' (formal: semakin, e.g. 'mkn deres', 'mkn mahal', 'mkn ramai'), 1 where 'mkn' means 'makan', and 1 where 'mkn' means 'mungkin'."),
    ("dr", "dokter vs daripada vs dari", "2 triplets where 'dr' means 'dokter' (e.g., dr gigi, dr anak, dr spesialis, ke dr), 1 where 'dr' means 'daripada' (comparison), and 1 where 'dr' means 'dari'."),
    ("dr", "daripada vs dokter vs dari", "2 triplets where 'dr' means 'daripada' (e.g., lebih murah dr, mending naik mrt dr macet), 1 where 'dr' means 'dokter', and 1 where 'dr' means 'dari'."),
    ("slm", "selamat vs selama vs salam", "2 triplets where 'slm' means 'selamat' (slm pagi, slm sore, slm ulang tahun, slm jalan), 1 where 'slm' means 'selama' (duration), and 1 where 'slm' means 'salam'."),
    ("slm", "selama vs salam vs selamat", "2 triplets where 'slm' means 'selama' (slm 3 hari, slm libur), 1 where 'slm' means 'salam', and 1 where 'slm' means 'selamat'."),
    ("sm", "semua vs semoga vs sama", "2 triplets where 'sm' means 'semua' (sm dokumen, sm pesanan, sm peserta), 1 where 'sm' means 'semoga', and 1 where 'sm' means 'sama'."),
    ("sm", "semoga vs semua vs sama", "2 triplets where 'sm' means 'semoga' (sm cepat sembuh, sm lancar), 1 where 'sm' means 'semua', and 1 where 'sm' means 'sama'."),
    ("blg", "belakang vs bilang", "2 triplets where 'blg' means 'belakang' (halaman blg, pintu blg, baris blg) and 2 where 'blg' means 'bilang' (formal: mengatakan)."),
    ("d", "dan vs di", "2 triplets where 'd' means 'dan' (connecting two nouns, e.g. 'ktp d sim', 'nasi d teh', 'ongkir d packing') and 2 where 'd' means 'di' (location)."),
    ("kt", "kata vs kota vs kita", "2 triplets where 'kt' means 'kata' (kt ibu, kt pak rt, kt dokter), 1 where 'kt' means 'kota' (pusat kt, luar kt), and 1 where 'kt' means 'kita'."),
    ("brg", "bareng vs barang", "2 triplets where 'brg' means 'bareng' (formal: bersama) and 2 where 'brg' means 'barang'."),
    ("bs", "bus vs bisa", "2 triplets where 'bs' means 'bus' (bs transjakarta, bs pariwisata, terminal bs) and 2 where 'bs' means 'bisa'."),
    ("lg", "lagu vs lagi", "2 triplets where 'lg' means 'lagu' (judul lg, dengar lg, playlist lg) and 2 where 'lg' means 'lagi' (formal: sedang/kembali)."),
    ("km", "kamar vs km vs kamu", "2 triplets where 'km' means 'kamar' (ac d km 304, 10 km mandi dalam), 1 where 'km' means 'km' (distance: '5 km', '12 km'), and 1 where 'km' means 'kamu'."),
    ("hr", "harga vs harus vs hari", "2 triplets where 'hr' means 'harga' (potongan hr, hr grosir), 1 where 'hr' means 'harus', and 1 where 'hr' means 'hari'."),
    ("tgl", "tinggal vs tanggal", "2 triplets where 'tgl' means 'tinggal' (tgl d bandung, stok tgl 3 pcs) and 2 where 'tgl' means 'tanggal'."),
    ("ms", "mas vs masuk vs masih", "2 triplets where 'ms' means 'mas' (sapaan), 1 where 'ms' means 'masuk', and 1 where 'ms' means 'masih'."),
    ("kl", "kali vs kalau", "2 triplets where 'kl' means 'kali' (3 kl, pertama kl) and 2 where 'kl' means 'kalau' (formal: jika)."),
    ("bnt", "sebentar vs bantu", "2 triplets where 'bnt' means 'sebentar' and 2 where 'bnt' means 'bantu'."),
]

HOSPITALS = [
    "RS Pondok Indah", "RS Cipto Mangunkusumo", "RS Siloam", "RS Medistra",
    "RS Sanglah", "RS Kasih Ibu", "RS Hasan Sadikin", "RS Dr. Soetomo",
    "RSUP Sardjito", "RS Premier Bintaro", "RS Mitra Keluarga", "RS Hermina",
]

ACRONYMS = [
    "GBK", "MRT", "KRL", "PLN", "PAM", "KTP", "SIM", "WIB", "WITA", "WIT",
    "BCA", "BRI", "BNI", "BSI", "OVO", "WFH", "COD", "DP", "AC", "HP", "VA",
]

COMPANIES = [
    "PT Nusantara Maju", "PT Sinar Abadi", "CV Karya Mandiri", "PT Merah Teknologi",
    "PT Sentosa Logistik", "CV Bintang Jaya", "PT Cipta Persada", "PT Makmur Sejahtera",
]


def build_seeds(count: int, seed: int = 20261130, start_index: int = 0) -> list[PromptSeed]:
    rng = random.Random(seed)
    seeds: list[PromptSeed] = []

    for i in range(start_index + count):
        r = rng.random()
        city = rng.choice(CITIES)
        street = rng.choice(STREETS)
        name = rng.choice(NAMES)
        hosp = rng.choice(HOSPITALS)
        comp = rng.choice(COMPANIES)
        acr1, acr2 = rng.sample(ACRONYMS, 2)
        shorthand_key: str | None = None

        if r < 0.56:
            key, senses, instr = HARD_AMBIGUOUS_SPECS[i % len(HARD_AMBIGUOUS_SPECS)]
            shorthand_key = key
            slice_type = "ambiguous"
            topic = f"boost_ambig_{key}"
            user_prompt = (
                f"Boost Batch #{i} ({city}, contact {name}): Generate 4 natural Indonesian WhatsApp/chat triplets.\n"
                f"REQUIRED AMBIGUOUS SHORTHAND ('{key}' = {senses}): {instr}\n"
                f"RULES:\n"
                f"- Use standalone '{key}' ONCE in each 'messy' message in crystal-clear everyday context.\n"
                f"- In 'norm', expand '{key}' to the exact intended casual word (keep 'km' for distance).\n"
                f"- In 'formal', expand '{key}' to standard Bahasa Baku.\n"
                f"- Include other natural shorthand (yg, ga/gk, bs, krn, dgn, udh, blm, bgt, sblm, tlg, org2, hati2) "
                f"and expand ALL of them cleanly in both 'norm' and 'formal'."
            )
        elif r < 0.80:
            slice_type = "entity_heavy"
            topic = "boost_entity_hard"
            price_jt = f"Rp {rng.choice(['2jt', '5jt', '12jt', '15jt', '25jt', '3,5jt', '7,5jt'])}"
            price_rb = f"Rp {rng.choice(['25rb', '50rb', '75rb', '150rb', '250rb', '350rb', '500rb'])}"
            bare_rb = f"{rng.choice(['50rb', '100rb', '200rb', '500rb', '750rb'])}"
            flight = f"{rng.choice(['GA', 'JT', 'QG', 'ID', 'KA'])}-{rng.randint(10, 999)}"
            phone = f"+62 8{rng.randint(11,59)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"
            user_prompt = (
                f"Boost Batch #{i} ({city}): Generate 4 entity-packed Indonesian WhatsApp triplets.\n"
                f"CRITICAL ENTITY RULE: Copy EVERY entity, abbreviated unit ('{price_jt}', '{price_rb}', '{bare_rb}'), "
                f"hospital ('{hosp}'), doctor title ('dr. {name}'), street ('{street} No. {rng.randint(1,190)}'), "
                f"company ('{comp}'), flight/train code ('{flight}'), phone ('{phone}'), or acronym ('{acr1}', '{acr2}') "
                f"VERBATIM in 'norm', 'formal', and 'messy'! NEVER turn 'Rp 25jt' into 'Rp 25.000', NEVER turn '500rb' "
                f"into '500.000', NEVER corrupt 'RS Pondok Indah' or 'dr. Agus' or '{acr1}'!"
            )
        else:
            slice_type = "jaksel_register"
            topic = "boost_register"
            user_prompt = (
                f"Boost Batch #{i} ({city}): Generate 4 Indonesian WhatsApp/marketplace/Jaksel triplets highlighting crisp "
                f"<norm> vs <formal> separation.\n"
                f"In 'norm': expand all Indonesian shorthand cleanly, keep casual pronouns (gue/lu/aku/kak/mas) and KEEP "
                f"English words (literally, sorry, please, ready, refund, unboxing, support, charger, feedback, meeting, "
                f"deadline, reschedule, router, laptop, spreadsheet, finance) untouched (and keep 'unboxingnya'/'refundnya'/'routernya' clean!).\n"
                f"In 'formal': write natural, idiomatic Bahasa Baku (sorry -> mohon maaf, please -> mohon, support -> mendukung, "
                f"refund -> pengembalian dana, ok sip -> Baik, drop wkwk/hahaha/nih/sih/dong completely, never produce awkward literal translations!)."
            )

        if i >= start_index:
            seeds.append(
                PromptSeed(
                    seed_id=f"boost_{i:05d}",
                    slice_type=slice_type,
                    topic=topic,
                    shorthand_key=shorthand_key,
                    user_prompt=user_prompt,
                )
            )
    return seeds


__all__ = [
    "SYSTEM_PROMPT",
    "PromptSeed",
    "build_seeds",
    "extract_json_object",
    "validate_triplet",
]

"""Prompts, diverse scenario seeds, and strict validators for Apache-2.0 Qwen3-32B triplet generation.

Generates `(norm, formal, messy)` Indonesian triplets — generating clean `norm` FIRST,
then `formal`, then compressing into realistic `messy` WhatsApp texting — which eliminates
gibberish inputs and ensures strict 1-to-1 semantic alignment.

Covers:
  1. Ambiguous shorthand contrast pairs (exact standalone shorthand once per message)
  2. Jaksel English-Indonesian code-switching (English kept in <norm>, formalized in <formal>)
  3. Entity-packed messages (Rp prices, phones, order IDs, URLs, emails, @handles, addresses)
  4. Daily Indonesian domains: delivery, marketplace, landlord, support, work, casual.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

from metrics import compute_entity_preservation, extract_entities

SYSTEM_PROMPT = """You are a native Indonesian linguist creating Apache-2.0 training data for a dual-mode Indonesian texting normalizer.

Output ONLY a valid JSON object: {"triplets": [...]}. No markdown, no commentary.
Each triplet MUST have keys in this exact order: "norm", "formal", "messy".

Definitions & strict rules:
1. "norm" (<norm> mode — Clean Readable Indonesian):
   - Natural, realistic Indonesian chat message (8–22 words), starting with a capital letter.
   - NO abbreviations, NO texting shorthand (no yg/gk/ga/gak/tdk/udh/sdh/blm/bgt/lg/sm/jd/jg/tp/kl/klo/krn/dgn/utk/bs/bsk/dtg/skrg/kmrn/tlg/sblm/stlh/trs/trus/gatau/gabisa/dirumah/disini), NO "2" reduplications (write orang-orang, teman-teman, hati-hati, kira-kira), NO stretched letters (no yaaa/bgttt/makasiiihh).
   - Use "tidak" for negation (never ga/gk/gak/nggak) and "gue" (never "gw").
   - KEEP casual register words naturally when fitting (gue, lu, aku, lagi, banget, sama, udah, gimana, aja, nih, sih, dong, wkwk, kak, mas, mbak, bang) and KEEP intentional English (Jaksel) words untouched!
2. "formal" (<formal> mode — Standard Bahasa Baku):
   - Exact same meaning and facts as "norm" (1-to-1 rewrite — NEVER invent extra sentences or change speaker honorifics like Kak/Mas/Mbak/Pak/Bu).
   - Full standard Bahasa Indonesia: gue/aku -> saya, lu -> Anda/kamu, banget -> sangat, lagi -> sedang, udah -> sudah, gimana -> bagaimana, bikin -> membuat, bilang -> mengatakan, aja -> saja, cuma -> hanya, buat -> untuk, kerjaan -> pekerjaan, makasih -> terima kasih, tapi -> tetapi, kalau -> jika/apabila.
   - Drop casual fillers & laughter (wkwk, nih, sih, dong, deh). Formalize casual English verbs/adjectives where natural.
3. "messy" (input WhatsApp/chat texting):
   - Authentic Indonesian mobile texting compression of "norm" keeping the exact same words/pronouns/facts (do NOT drop words like "Silakan" or "WIB" that appear in norm/formal): vowel-dropped shorthand (bsk, krn, dgn, utk, yg, gk/ga, bs, dtg, skrg, kmrn, blm, udh, bgt, lg, sm, d, k, tp, kl, tlg), 2-reduplication (org2, hati2, tmn2, kira2), merged words (gatau, gabisa, gbs, dirumah, disini, dikantor), occasional stretched letters (yaaa, makasiiihh, bgttt), casual lowercasing, dropped trailing period.
   - NEVER repeat the same shorthand word nonsensically (no "trs trs", no "tp ... tp ... tp").
   - NEVER use placeholder digits like "0812xxxxx" — always use realistic full numbers.
4. STRICT ENTITY FIDELITY:
   - Numbers, Rp prices, times, dates, phone numbers, account numbers, order/tracking codes, URLs, emails, @handles, street addresses, and personal names MUST appear verbatim in norm, formal, and messy!

Examples of EXACT expected quality:
{
  "triplets": [
    {
      "norm": "Besok gue tidak bisa datang karena lagi sibuk banget sama kerjaan, maaf ya",
      "formal": "Besok saya tidak dapat datang karena sedang sangat sibuk dengan pekerjaan, mohon maaf",
      "messy": "bsk gw ga bs dtg krn lg sibuk bgt sm kerjaan, maaf yaa"
    },
    {
      "norm": "Literally lagi stuck di traffic nih, mungkin telat 15 menit dari jadwal",
      "formal": "Saya sedang terjebak kemacetan, mungkin terlambat 15 menit dari jadwal",
      "messy": "literally lg stuck d traffic nih, mkn telat 15 menit dr jd"
    },
    {
      "norm": "Bukan saya yang bikin masalah itu, tolong cek ulang resi SPXID9041827 ya kak",
      "formal": "Bukan saya yang membuat masalah itu, tolong periksa ulang resi SPXID9041827 ya, Kak",
      "messy": "bkn sy yg bkn masalah itu, tlg cek ulang resi SPXID9041827 ya kak"
    },
    {
      "norm": "Totalnya Rp 175.000 transfer ke BCA 4490182736 sebelum jam 14.30 WIB ya pak",
      "formal": "Totalnya Rp 175.000, silakan transfer ke BCA 4490182736 sebelum pukul 14.30 WIB ya, Pak",
      "messy": "totalnya Rp 175.000 tr ke BCA 4490182736 sblm jam 14.30 WIB ya pak"
    }
  ]
}"""

AMBIGUOUS_SPECS = [
    ("bkn", "bukan vs bikin", "2 triplets where 'bkn' means 'bukan' and 2 where 'bkn' means 'bikin' (formal: membuat)."),
    ("sm", "sama vs semua vs semoga", "1 triplet where 'sm' means 'sama', 2 where 'sm' means 'semua', and 1 where 'sm' means 'semoga'."),
    ("sm", "semoga vs semua vs sama", "2 triplets where 'sm' means 'semoga', 1 where 'sm' means 'semua', and 1 where 'sm' means 'sama'."),
    ("jd", "jadi vs jodoh vs jadwal", "1 triplet where 'jd' means 'jadi', 1 where 'jd' means 'jodoh', and 2 where 'jd' means 'jadwal'."),
    ("jd", "jodoh vs jadi vs jadwal", "2 triplets where 'jd' means 'jodoh', 1 where 'jd' means 'jadi', and 1 where 'jd' means 'jadwal'."),
    ("d", "di vs dan", "2 triplets where 'd' means 'di' (preposition) and 2 where 'd' means 'dan' (connecting two nouns, e.g. 'kopi d teh')."),
    ("tp", "tapi vs tipi/televisi vs tempat", "1 triplet where 'tp' means 'tapi', 2 where 'tp' means 'tipi' (formal: televisi), and 1 where 'tp' means 'tempat'."),
    ("tp", "tempat vs tapi vs tipi", "2 triplets where 'tp' means 'tempat', 1 where 'tp' means 'tapi', and 1 where 'tp' means 'tipi' (formal: televisi)."),
    ("blg", "bilang vs belakang", "2 triplets where 'blg' means 'bilang' (formal: mengatakan) and 2 where 'blg' means 'belakang'."),
    ("dr", "dari vs dokter vs daripada", "1 triplet where 'dr' means 'dari', 2 where 'dr' means 'dokter', and 1 where 'dr' means 'daripada'."),
    ("dr", "daripada vs dokter vs dari", "2 triplets where 'dr' means 'daripada', 1 where 'dr' means 'dokter', and 1 where 'dr' means 'dari'."),
    ("kt", "kita vs kata vs kota", "1 triplet where 'kt' means 'kita', 2 where 'kt' means 'kata', and 1 where 'kt' means 'kota'."),
    ("kt", "kota vs kita vs kata", "2 triplets where 'kt' means 'kota', 1 where 'kt' means 'kita', and 1 where 'kt' means 'kata'."),
    ("mkn", "makan vs makin vs mungkin", "1 triplet where 'mkn' means 'makan', 2 where 'mkn' means 'makin' (formal: semakin), and 1 where 'mkn' means 'mungkin'."),
    ("mkn", "mungkin vs makan vs makin", "2 triplets where 'mkn' means 'mungkin', 1 where 'mkn' means 'makan', and 1 where 'mkn' means 'makin'."),
    ("brg", "barang vs bareng", "2 triplets where 'brg' means 'barang' and 2 where 'brg' means 'bareng' (formal: bersama)."),
    ("bs", "bisa vs bus", "2 triplets where 'bs' means 'bisa' and 2 where 'bs' means 'bus' (e.g. bus Transjakarta / bus pariwisata)."),
    ("lg", "lagi vs lagu", "2 triplets where 'lg' means 'lagi' (formal: sedang/kembali) and 2 where 'lg' means 'lagu'."),
    ("slm", "salam vs selama vs selamat", "1 triplet where 'slm' means 'salam', 2 where 'slm' means 'selama', and 1 where 'slm' means 'selamat'."),
    ("slm", "selamat vs salam vs selama", "2 triplets where 'slm' means 'selamat', 1 where 'slm' means 'salam', and 1 where 'slm' means 'selama'."),
    ("km", "kamu vs kamar vs kilometer", "1 triplet where 'km' means 'kamu', 2 where 'km' means 'kamar', and 1 where 'km' means 'km' (distance, e.g. '5 km')."),
    ("hr", "hari vs harga vs harus", "1 triplet where 'hr' means 'hari', 2 where 'hr' means 'harga', and 1 where 'hr' means 'harus'."),
    ("hr", "harus vs harga vs hari", "2 triplets where 'hr' means 'harus', 1 where 'hr' means 'harga', and 1 where 'hr' means 'hari'."),
    ("tgl", "tanggal vs tinggal", "2 triplets where 'tgl' means 'tanggal' and 2 where 'tgl' means 'tinggal'."),
    ("ms", "mas vs masih vs masuk", "1 triplet where 'ms' means 'mas', 1 where 'ms' means 'masih', and 2 where 'ms' means 'masuk'."),
    ("ms", "mas vs masuk vs masih", "2 triplets where 'ms' means 'mas', 1 where 'ms' means 'masih', and 1 where 'ms' means 'masuk'."),
    ("kl", "kalau vs kali", "2 triplets where 'kl' means 'kalau' (formal: jika) and 2 where 'kl' means 'kali' (e.g. '3 kali', 'pertama kali')."),
    ("bg", "bang vs bagi", "2 triplets where 'bg' means 'bang' and 2 where 'bg' means 'bagi' (formal: bagikan/bagi)."),
    ("bnt", "bantu vs sebentar", "2 triplets where 'bnt' means 'bantu' and 2 where 'bnt' means 'sebentar'."),
    ("plg", "pulang vs paling", "2 triplets where 'plg' means 'pulang' and 2 where 'plg' means 'paling'."),
    ("ttp", "tetap vs tutup", "2 triplets where 'ttp' means 'tetap' and 2 where 'ttp' means 'tutup'."),
]

DOMAINS = [
    ("delivery", "WhatsApp chat with Gojek/Grab drivers, food couriers, or parcel couriers (titik jemput, satpam, gerbang, hujan, macet, sambal pisah, paket pecah belah)."),
    ("marketplace", "Tokopedia/Shopee/Instagram shop buyer-seller chats (stok, warna, ukuran, ongkir, bubble wrap, video unboxing, retur, resi, grosir, garansi)."),
    ("landlord", "WhatsApp chats with kos/apartment landlords, building management, security, or handymen/tukang (AC bocor, WiFi putus, air PAM, sewa bulanan, deposit, teknisi, token PLN)."),
    ("support", "Customer service messages for Indonesian banks, e-wallets, telco, airlines, or utilities (BCA/Mandiri/BRI, GoPay/OVO/Dana, Telkomsel/IndiHome, PLN, tiket KAI/pesawat, transaksi gagal)."),
    ("work", "Indonesian office WhatsApp/Slack/Teams messages (izin WFH/sakit, rapat diundur, revisi dokumen, laporan bulanan, dinas luar, koordinasi tim, notulen)."),
    ("casual", "Casual Indonesian friend/family WhatsApp chats (janji ketemu, bukber, macet, hujan deras, rekomendasi kafe/makanan, liburan, olahraga, oleh-oleh)."),
    ("jaksel", "Authentic South Jakarta (Jaksel) & startup tech Indonesian-English code-switched chats (literally, stuck, traffic, deadline, overwhelmed, sync, align, reschedule, feedback, deploy, staging, budget, burnout, healing, vibes, cozy, actionable, meeting, review, sprint, backup). KEEP English words untouched in 'norm' mode!"),
    ("entity_heavy", "Indonesian messages packed with realistic entities: Rp prices, Indonesian phone numbers, times, dates, order/tracking codes, URLs, emails, @handles, and Indonesian/Balinese street addresses. Copy EVERY entity verbatim in norm, formal, and messy!"),
]

CITIES = [
    "Jakarta Selatan", "Jakarta Pusat", "Bandung", "Surabaya", "Yogyakarta", "Canggu, Bali",
    "Ubud, Bali", "Seminyak, Bali", "Medan", "Makassar", "Semarang", "Tangerang Selatan",
    "Bekasi", "Depok", "Bogor", "Malang", "Denpasar", "Solo", "Balikpapan", "Palembang",
]

STREETS = [
    "Jl. Kemang Raya", "Jl. Senopati", "Jl. Braga", "Jl. Dago", "Jl. Tunjungan",
    "Jl. Malioboro", "Jl. Raya Canggu", "Jl. Sunset Road", "Jl. Bypass Ngurah Rai",
    "Jl. Ahmad Yani", "Jl. Sudirman", "Jl. Gatot Subroto", "Jl. Margonda Raya",
    "Jl. Bintaro Utama", "Jl. Pantai Berawa", "Jl. Diponegoro", "Jl. Asia Afrika",
]

NAMES = [
    "Budi", "Rina", "Hendra", "Dewi", "Agus", "Siti", "Andi", "Nadia", "Fajar",
    "Lestari", "Wawan", "Dika", "Putri", "Rizky", "Yuni", "Bayu", "Tania", "Reza",
]

# Unexpanded shorthand tokens that MUST NOT survive into `norm` or `formal`
FORBIDDEN_IN_CLEAN_RE = re.compile(
    r"\b(?:yg|gk|ga|gak|nggak|tdk|krn|karna|dgn|utk|bsk|dtg|skrg|kmrn|kpn|knp|gmn|gmna|"
    r"blm|udh|sdh|bgt|bgtt|lg|sm|jd|jg|tp|tpi|kl|klo|klu|tlg|sblm|stlh|trs|trus|msh|dpt|byk|"
    r"bkn|blg|brg|mkn|slm|tgl|bnt|plg|ttp|gatau|gabisa|gbs|dirumah|disini|disana|dikantor|dijalan|"
    r"org|tmn|rmh|jln|mlm|bln|thn|sy|gw|d|k)\b",
    re.IGNORECASE,
)

# Casual slang/fillers that MUST NOT survive into `formal`
FORBIDDEN_IN_FORMAL_RE = re.compile(
    r"\b(?:wkwk\w*|haha\w*|hehe\w*|nih|sih|dong|deh|kok|banget|gue|gua|lu|lo|elo|"
    r"udah|aja|ajah|gimana|kayak|bikin|bilang|makasih|bro|gan|sis|otw|emg|emang|gpp|gapapa)\b",
    re.IGNORECASE,
)

REDUPL_DIGIT_RE = re.compile(r"\b[a-z]{3,}2[a-z]*\b", re.IGNORECASE)
STRETCHED_RE = re.compile(r"([a-zA-Z])\1{2,}")
DUMMY_X_RE = re.compile(r"x{3,}", re.IGNORECASE)


@dataclass(frozen=True)
class PromptSeed:
    seed_id: str
    slice_type: str
    topic: str
    shorthand_key: str | None
    user_prompt: str


def build_seeds(count: int, seed: int = 20261129, start_index: int = 0) -> list[PromptSeed]:
    """Build deterministic diverse prompt seeds (4 triplets per prompt).

    Distribution:
      - 32% ambiguous shorthand contrast batches
      - 20% Jaksel English-Indonesian code-switching
      - 18% entity-heavy messages (with unique random numbers/IDs/addresses per prompt)
      - 30% daily Indonesian domains (delivery, marketplace, landlord, support, work, casual)
    """
    rng = random.Random(seed)
    seeds: list[PromptSeed] = []
    non_special_domains = [d for d in DOMAINS if d[0] not in ("jaksel", "entity_heavy")]
    jaksel_desc = dict(DOMAINS)["jaksel"]
    entity_desc = dict(DOMAINS)["entity_heavy"]

    for i in range(start_index + count):
        r = rng.random()
        city = rng.choice(CITIES)
        street = rng.choice(STREETS)
        name = rng.choice(NAMES)
        price = f"Rp {rng.choice(['35.000', '75.000', '125.000', '185.000', '240.000', '450.000', '1.350.000', '2.800.000'])}"
        phone = f"08{rng.randint(11,59)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"
        code = f"{rng.choice(['INV-2026-', 'ORD-', 'SPXID', 'JNE', 'TRX-'])}{rng.randint(100000, 999999)}"
        shorthand_key: str | None = None

        if r < 0.32:
            key, senses, instr = AMBIGUOUS_SPECS[i % len(AMBIGUOUS_SPECS)]
            shorthand_key = key
            dom_name, dom_desc = rng.choice(non_special_domains)
            slice_type = "ambiguous"
            topic = f"ambig_{key}"
            user_prompt = (
                f"Batch #{i} ({city}, speaker/contact e.g. {name}): Generate 4 natural Indonesian chat triplets "
                f"(setting: {dom_desc}).\n"
                f"AMBIGUOUS SHORTHAND FOCUS ('{key}' = {senses}): {instr}\n"
                f"CRITICAL: Use the exact standalone token '{key}' ONCE per 'messy' message in a clear, natural sentence "
                f"so the surrounding context uniquely determines its meaning. Never repeat '{key}' awkwardly. "
                f"Expand '{key}' properly in both 'norm' and 'formal' (except keep 'km' when meaning kilometer)."
            )
        elif r < 0.52:
            slice_type = "jaksel"
            topic = "jaksel"
            user_prompt = (
                f"Batch #{i} ({city}): Generate 4 natural Indonesian-English code-switched (Jaksel) chat triplets.\n"
                f"Setting: {jaksel_desc}\n"
                f"Include 2–3 natural English words per message. Keep those English words intact in 'norm' mode, "
                f"while expanding all Indonesian shorthand cleanly."
            )
        elif r < 0.70:
            slice_type = "entity_heavy"
            topic = "entity_heavy"
            user_prompt = (
                f"Batch #{i} ({city}): Generate 4 natural entity-heavy Indonesian chat triplets.\n"
                f"Setting: {entity_desc}\n"
                f"Vary entities across all 4 messages (for inspiration only, use fresh values like {price}, {phone}, "
                f"{code}, {street} No. {rng.randint(5, 199)}, emails, URLs, @handles, dates, times, or {name}). "
                f"Every entity MUST be copied verbatim in 'norm', 'formal', and 'messy'."
            )
        else:
            dom_name, dom_desc = non_special_domains[i % len(non_special_domains)]
            slice_type = dom_name
            topic = dom_name
            user_prompt = (
                f"Batch #{i} ({city}): Generate 4 diverse everyday Indonesian chat triplets.\n"
                f"Setting: {dom_desc}\n"
                f"Use natural Indonesian texting compression in 'messy' (shorthand, 2-reduplications like org2/hati2/kira2, "
                f"merged words like gatau/gabisa/dirumah, occasional stretched vowels like yaaa/makasiiihh). "
                f"Vary topics across all 4 messages."
            )

        if i >= start_index:
            seeds.append(
                PromptSeed(
                    seed_id=f"seed_{i:05d}",
                    slice_type=slice_type,
                    topic=topic,
                    shorthand_key=shorthand_key,
                    user_prompt=user_prompt,
                )
            )
    return seeds


def extract_json_object(raw: str) -> dict | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def validate_triplet(item: dict, slice_type: str, shorthand_key: str | None = None) -> tuple[bool, str]:
    if not isinstance(item, dict):
        return False, "not_dict"
    for k in ("messy", "norm", "formal"):
        v = item.get(k)
        if not isinstance(v, str) or not v.strip():
            return False, f"missing_{k}"

    messy = re.sub(r"\s+", " ", item["messy"]).strip()
    norm = re.sub(r"\s+", " ", item["norm"]).strip()
    formal = re.sub(r"\s+", " ", item["formal"]).strip()

    # Reject dummy placeholder digits like 0812xxxxx
    if DUMMY_X_RE.search(messy) or DUMMY_X_RE.search(norm) or DUMMY_X_RE.search(formal):
        return False, "dummy_xxxx"

    # Length and expansion ratio checks (prevents hallucinated extra paragraphs in formal)
    if not (18 <= len(messy) <= 240 and 20 <= len(norm) <= 280 and 20 <= len(formal) <= 300):
        return False, "bad_length"
    if not (0.85 <= len(norm) / len(messy) <= 2.15):
        return False, "bad_norm_ratio"
    if not (0.78 <= len(formal) / len(norm) <= 1.50):
        return False, "bad_formal_ratio"
    if messy.lower() == formal.lower() or messy.lower() == norm.lower():
        return False, "messy_unchanged"

    # Clean capitalization and no leaked tags
    if not norm[0].isupper() or not formal[0].isupper():
        return False, "uncapitalized_target"
    for val in (messy, norm, formal):
        if "<norm>" in val or "<formal>" in val or "```" in val:
            return False, "prefix_leak"

    # Strict cleanliness checks on `norm` and `formal`
    if FORBIDDEN_IN_CLEAN_RE.search(norm):
        return False, "unexpanded_in_norm"
    if FORBIDDEN_IN_CLEAN_RE.search(formal):
        return False, "unexpanded_in_formal"
    if FORBIDDEN_IN_FORMAL_RE.search(formal):
        return False, "slang_in_formal"
    if REDUPL_DIGIT_RE.search(norm) or REDUPL_DIGIT_RE.search(formal):
        return False, "unexpanded_redupl2"
    if STRETCHED_RE.search(norm) or STRETCHED_RE.search(formal):
        return False, "unstretched_letters"

    # Ambiguous shorthand placement verification
    if slice_type == "ambiguous" and shorthand_key:
        pat = re.compile(rf"(?<!\w){re.escape(shorthand_key)}(?!\w)", re.IGNORECASE)
        m_hits = len(pat.findall(messy))
        if m_hits == 0 or m_hits > 2:
            return False, "bad_ambig_count_messy"
        if shorthand_key != "km":
            if pat.search(norm) or pat.search(formal):
                return False, "unexpanded_ambig_key"

    # Strict 100% entity preservation check on BOTH norm and formal
    src_ents = extract_entities(messy)
    if slice_type == "entity_heavy" and len(src_ents) < 1:
        return False, "no_entities_in_entity_heavy"
    if src_ents:
        ef_norm = compute_entity_preservation([messy], [norm])
        ef_for = compute_entity_preservation([messy], [formal])
        if ef_norm["entity_preservation_pct"] < 100.0:
            return False, "entity_drift_norm"
        if ef_for["entity_preservation_pct"] < 100.0:
            return False, "entity_drift_formal"

    return True, "ok"

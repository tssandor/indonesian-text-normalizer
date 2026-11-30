"""Step 3a: Empirical IndoCollex-grounded forward corruptor (clean Indonesian -> messy texting).

Generates realistic messy Indonesian texting inputs from clean FineWeb-2 sentences while:
  1. Grounding lexical/morphological probabilities in MIT `haryoa/indo-collex`.
  2. Explicitly targeting ambiguous shorthands (both/all senses!) whenever their clean
     words naturally appear in context (e.g., `bukan` & `bikin` -> `bkn`; `sama`, `semua`,
     `semoga` -> `sm`; `dari`, `dokter`, `daripada` -> `dr`; `kamar`, `kamu` -> `km`, etc.).
  3. Applying realistic WhatsApp formatting: `2`-reduplication (`orang-orang` -> `org2`),
     merged negations/prepositions (`tidak tahu` -> `gatau`, `di rumah` -> `dirumah`),
     vowel/consonant stretching (`banget` -> `bgttt`), dropped punctuation, and lowercasing.
  4. Strictly protecting URLs, emails, handles, prices, phone numbers, dates, times,
     and numeric entities so entity fidelity stays 100%.

Supports two corruption targets:
  - `formal` pairs: clean formal sentence -> messy casual texting (includes pronoun &
    register corruption like `saya` -> `gw/aku/sy`, `sangat` -> `bgt`, `sedang` -> `lg`).
  - `norm` pairs: clean casual-or-neutral sentence -> messy shorthand texting (ONLY applies
    abbreviation/orthography/reduplication/stretching/merging corruptions that `<norm>`
    is supposed to undo — NEVER corrupts `saya` -> `gw` or `sangat` -> `bgt` when the target
    still says `saya` / `sangat`!).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# High-frequency Indonesian texting abbreviations grouped by whether they preserve register
# (safe for BOTH <norm> and <formal> targets) vs register-shifting (ONLY for <formal> targets).

# Safe for BOTH <norm> and <formal>: expanding the shorthand produces the exact same word
ORTHO_ABBREV: dict[str, list[tuple[str, float]]] = {
    "yang": [("yg", 0.70), ("yng", 0.15)],
    "tidak": [("tdk", 0.35), ("gk", 0.25), ("ga", 0.25), ("gak", 0.15)],
    "dengan": [("dgn", 0.75), ("dg", 0.25)],
    "karena": [("krn", 0.60), ("karna", 0.30), ("krna", 0.10)],
    "untuk": [("utk", 0.65), ("tuk", 0.20), ("u/", 0.15)],
    "sudah": [("sdh", 0.45), ("udh", 0.40), ("udah", 0.15)],
    "belum": [("blm", 0.80), ("blum", 0.20)],
    "bisa": [("bs", 0.75), ("bsa", 0.25)],
    "besok": [("bsk", 0.80), ("besok", 0.20)],
    "datang": [("dtg", 0.75), ("dtng", 0.25)],
    "orang": [("org", 0.85), ("orng", 0.15)],
    "teman": [("tmn", 0.75), ("temen", 0.25)],
    "tolong": [("tlg", 0.75), ("tlng", 0.25)],
    "sekarang": [("skrg", 0.70), ("skg", 0.20), ("skrang", 0.10)],
    "kemarin": [("kmrn", 0.70), ("kmrin", 0.15), ("kemaren", 0.15)],
    "kapan": [("kpn", 0.85)],
    "kenapa": [("knp", 0.80), ("knpa", 0.20)],
    "bagaimana": [("gmn", 0.50), ("bgmn", 0.35), ("bgmna", 0.15)],
    "juga": [("jg", 0.80), ("jga", 0.20)],
    "jadi": [("jd", 0.75), ("jdi", 0.25)],
    "tetapi": [("tp", 0.75), ("tpi", 0.25)],
    "tapi": [("tp", 0.80), ("tpi", 0.20)],
    "kalau": [("kl", 0.50), ("klo", 0.35), ("klu", 0.15)],
    "saya": [("sy", 0.85), ("sya", 0.15)],
    "masih": [("msh", 0.70), ("ms", 0.20), ("msih", 0.10)],
    "sebelum": [("sblm", 0.85), ("sblum", 0.15)],
    "setelah": [("stlh", 0.85)],
    "banyak": [("byk", 0.70), ("bnyk", 0.30)],
    "dapat": [("dpt", 0.85)],
    "sampai": [("smp", 0.40), ("smpe", 0.35), ("sampe", 0.25)],
    "terima kasih": [("makasih", 0.35), ("mksh", 0.35), ("trims", 0.20), ("tq", 0.10)],
    "sebentar": [("sbntr", 0.45), ("bntr", 0.35), ("bentar", 0.20)],
    "langsung": [("lgsg", 0.70), ("lngsng", 0.30)],
    "memang": [("mmg", 0.50), ("emg", 0.50)],
    "mungkin": [("mgkn", 0.50), ("mkn", 0.35), ("mngkn", 0.15)],
    "seperti": [("sprt", 0.50), ("spt", 0.50)],
    "tersebut": [("tsb", 0.85)],
    "dalam": [("dlm", 0.85)],
    "atau": [("ato", 0.50), ("atw", 0.50)],
    "kalimat": [("klmt", 0.50)],
    "kembali": [("kmbl", 0.60)],
    "perlu": [("prlu", 0.60)],
    "rumah": [("rmh", 0.80)],
    "kantor": [("kntr", 0.70)],
    "jalan": [("jln", 0.80)],
    "malam": [("mlm", 0.75), ("malem", 0.25)],
    "siang": [("sng", 0.50)],
    "pagi": [("pg", 0.45), ("pgi", 0.55)],
    "bulan": [("bln", 0.85)],
    "tahun": [("thn", 0.85)],
    "minggu": [("mgg", 0.55), ("mggu", 0.45)],
    "sekitar": [("sktr", 0.65), ("skt", 0.35)],
    "semua": [("sm", 0.45), ("smua", 0.55)],
    "semoga": [("sm", 0.45), ("smg", 0.55)],
    "sama": [("sm", 0.75), ("sma", 0.25)],
    "bukan": [("bkn", 0.85), ("bkan", 0.15)],
    "bikin": [("bkn", 0.85)],
    "bilang": [("blg", 0.85)],
    "belakang": [("blg", 0.50), ("blkg", 0.50)],
    "jodoh": [("jd", 0.65)],
    "jadwal": [("jd", 0.45), ("jdwl", 0.55)],
    "di": [("d", 0.80)],
    "dan": [("d", 0.40), ("dn", 0.30), ("&", 0.30)],
    "ke": [("k", 0.75)],
    "dari": [("dr", 0.85), ("dri", 0.15)],
    "dokter": [("dr", 0.70)],
    "daripada": [("dr", 0.45), ("drpd", 0.55)],
    "televisi": [("tp", 0.50), ("tv", 0.50)],
    "tempat": [("tp", 0.45), ("tmpt", 0.55)],
    "kita": [("kt", 0.65), ("kta", 0.35)],
    "kata": [("kt", 0.60)],
    "kota": [("kt", 0.55)],
    "makan": [("mkn", 0.80)],
    "makin": [("mkn", 0.80)],
    "barang": [("brg", 0.85)],
    "bareng": [("brg", 0.80)],
    "bus": [("bs", 0.65)],
    "lagi": [("lg", 0.85), ("lgi", 0.15)],
    "lagu": [("lg", 0.65)],
    "salam": [("slm", 0.80)],
    "selama": [("slm", 0.75)],
    "selamat": [("slm", 0.50), ("slmt", 0.50)],
    "kamu": [("km", 0.75), ("kmu", 0.25)],
    "kamar": [("km", 0.50), ("kmr", 0.50)],
    "hari": [("hr", 0.70), ("hri", 0.30)],
    "harga": [("hr", 0.45), ("hrg", 0.55)],
    "harus": [("hr", 0.45), ("hrs", 0.55)],
    "tanggal": [("tgl", 0.85)],
    "tinggal": [("tgl", 0.65), ("tggl", 0.35)],
    "masuk": [("ms", 0.45), ("msk", 0.55)],
    "mas": [("ms", 0.75)],
    "kali": [("kl", 0.55), ("kli", 0.45)],
    "bang": [("bg", 0.80)],
    "bagi": [("bg", 0.60), ("bgi", 0.40)],
    "bantu": [("bnt", 0.60), ("bntu", 0.40)],
    "sangat": [("sgt", 0.80)],
    "sebagai": [("sbg", 0.85)],
    "sebagian": [("sbg", 0.55), ("sbgn", 0.45)],
    "kirim": [("krm", 0.80)],
    "kerja": [("krj", 0.80)],
    "punya": [("pny", 0.80)],
    "tunggu": [("tgg", 0.60), ("tggu", 0.40)],
    "paling": [("plg", 0.75)],
    "pulang": [("plg", 0.75)],
    "tetap": [("ttp", 0.80)],
    "tutup": [("ttp", 0.65)],
    "salah": [("slh", 0.75)],
    "silakan": [("slhkn", 0.45), ("silahkan", 0.55)],
    "sendiri": [("sndr", 0.55), ("sndiri", 0.45)],
    "hujan": [("ujan", 0.85)],
    "deras": [("deres", 0.85)],
    "cepat": [("cpt", 0.55), ("cepet", 0.45)],
    "benar": [("bnr", 0.60), ("bener", 0.40)],
    "dengan": [("dgn", 0.75), ("dg", 0.25)],
    "segera": [("sgr", 0.75)],
    "terlalu": [("trll", 0.50), ("trlalu", 0.50)],
    "saja": [("sj", 0.80)],
    "hanya": [("hny", 0.80)],
    "oleh": [("olh", 0.75)],
    "pada": [("pd", 0.80)],
    "antara": [("antr", 0.55)],
    "tentang": [("ttg", 0.75), ("tng", 0.25)],
    "tenang": [("tng", 0.75)],
    "tengah": [("tng", 0.50), ("tgh", 0.50)],
    "telepon": [("tlp", 0.50), ("telpon", 0.50)],
    "nomor": [("no", 0.50), ("nmr", 0.50)],
    "pesan": [("psn", 0.60), ("pesen", 0.40)],
    "bayar": [("byr", 0.75)],
    "uang": [("duid", 0.20), ("uang", 0.80)],
}

# Register-shifting corruptions ONLY used when supervising <formal> targets
REGISTER_CORRUPTIONS: dict[str, list[tuple[str, float]]] = {
    "saya": [("gw", 0.25), ("gue", 0.20), ("aku", 0.25), ("sy", 0.30)],
    "anda": [("lu", 0.25), ("lo", 0.20), ("km", 0.30), ("kamu", 0.25)],
    "sangat": [("bgt", 0.65), ("banget", 0.25), ("sgt", 0.10)],
    "sedang": [("lg", 0.70), ("lagi", 0.30)],
    "saja": [("aja", 0.65), ("aj", 0.20), ("sj", 0.15)],
    "hanya": [("cuma", 0.65), ("cm", 0.35)],
    "untuk": [("buat", 0.40), ("bt", 0.20), ("utk", 0.40)],
    "dengan": [("sm", 0.40), ("sama", 0.25), ("dgn", 0.35)],
    "jika": [("kl", 0.45), ("klo", 0.35), ("kalau", 0.20)],
    "apabila": [("kl", 0.50), ("klo", 0.50)],
    "seperti": [("kyk", 0.50), ("kayak", 0.30), ("spt", 0.20)],
    "semakin": [("mkn", 0.65), ("makin", 0.35)],
    "membuat": [("bkn", 0.45), ("bikin", 0.55)],
    "mengatakan": [("blg", 0.55), ("bilang", 0.45)],
    "bersama": [("sm", 0.40), ("brg", 0.35), ("bareng", 0.25)],
    "pekerjaan": [("kerjaan", 0.75), ("krjaan", 0.25)],
    "bagaimana": [("gmn", 0.55), ("gimana", 0.45)],
    "memberikan": [("ngasih", 0.50), ("kasih", 0.50)],
    "membalas": [("bales", 0.70), ("bls", 0.30)],
    "tidak": [("ga", 0.30), ("gk", 0.30), ("gak", 0.25), ("tdk", 0.15)],
    "sudah": [("udh", 0.45), ("udah", 0.30), ("sdh", 0.25)],
    "mohon maaf": [("maaf ya", 0.55), ("sori", 0.20), ("maap", 0.25)],
    "tetapi": [("tp", 0.65), ("tapi", 0.35)],
    "namun": [("tp", 0.65), ("tapi", 0.35)],
    "mengapa": [("knp", 0.65), ("kenapa", 0.35)],
}

# Merged multi-word texting collocations
MERGED_PHRASES_BOTH: list[tuple[str, list[str]]] = [
    ("tidak tahu", ["gatau", "gtau", "gatahu"]),
    ("tidak bisa", ["gabisa", "gbs", "gk bs", "ga bs"]),
    ("tidak apa-apa", ["gpp", "gapapa", "gpp kok"]),
    ("di rumah", ["dirumah", "drmh"]),
    ("di kantor", ["dikantor", "dkntr"]),
    ("di jalan", ["dijalan", "djln"]),
    ("di sini", ["disini", "dsini"]),
    ("di sana", ["disana", "dsana"]),
    ("di atas", ["diatas"]),
    ("di bawah", ["dibawah"]),
    ("di dalam", ["didalam", "ddlm"]),
    ("di depan", ["didepan", "ddpn"]),
    ("di belakang", ["dibelakang", "dblg"]),
    ("ke sana", ["kesana"]),
    ("ke sini", ["kesini"]),
    ("terima kasih", ["makasih", "mksh", "trims"]),
]

# High-value ambiguous words get higher corruption probability so the model sees
# tons of contrasting senses in natural FineWeb context!
AMBIGUOUS_TARGET_WORDS = {
    "bukan", "bikin", "membuat",
    "sama", "semua", "semoga",
    "jadi", "jodoh", "jadwal",
    "di", "dan",
    "tapi", "tetapi", "televisi", "tempat",
    "bilang", "mengatakan", "belakang",
    "dari", "dokter", "daripada",
    "kita", "kata", "kota",
    "makan", "makin", "semakin", "mungkin",
    "barang", "bareng", "bersama",
    "bisa", "bus",
    "lagi", "sedang", "lagu",
    "salam", "selama", "selamat",
    "kamu", "kamar",
    "hari", "harga", "harus",
    "tanggal", "tinggal",
    "mas", "masih", "masuk",
    "kalau", "jika", "kali",
    "bang", "bagi",
    "bantu", "sebentar",
    "pulang", "paling",
    "tetap", "tutup",
}

_PROTECTED_RE = re.compile(
    r"(https?://[^\s<>\"']+|www\.[^\s<>\"']+"
    r"|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|(?<!\w)@[A-Za-z0-9_.-]{2,}"
    r"|(?<!\d)(?:\+62|62|08)[\d-]{8,14}\d(?!\d)"
    r"|\bRp\.?\s*\d+(?:[.,]\d+)*(?:\s*(?:rb|ribu|jt|juta|k))?\b"
    r"|\b\d+(?:[.,:/-]\d+)*(?:%|rb|jt|k|km|kg|gr|ml|cm|m)?\b)",
    re.IGNORECASE,
)

_REDUPL_CLEAN_RE = re.compile(r"\b([A-Za-z]{3,})-\1([A-Za-z]{0,5})\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z]+")


def weighted_choice(rng: random.Random, options: list[tuple[str, float]]) -> str:
    total = sum(w for _, w in options)
    r = rng.random() * total
    upto = 0.0
    for val, w in options:
        upto += w
        if r <= upto:
            return val
    return options[-1][0]


def disemvowel_indonesian(word: str, rng: random.Random) -> str:
    """Empirical IndoCollex-style consonant skeleton shortening for words >=5 chars."""
    if len(word) < 5 or not word.isalpha():
        return word
    low = word.lower()
    # Keep first char (and last char if consonant), drop internal vowels selectively
    out = [low[0]]
    vowels_dropped = 0
    for ch in low[1:-1]:
        if ch in "aiueo" and rng.random() < 0.72:
            vowels_dropped += 1
            continue
        out.append(ch)
    out.append(low[-1])
    res = "".join(out)
    if vowels_dropped == 0 or len(res) < 3 or len(res) == len(low):
        return word
    return res


def stretch_word(word: str, rng: random.Random) -> str:
    """Add natural texting elongation (e.g. banget -> bangeeet, maaf -> maaaf, ya -> yaaa)."""
    if len(word) < 2 or not word.isalpha():
        return word
    low = word.lower()
    if low in {"ya", "iya", "maaf", "makasih", "banget", "bgt", "lama", "jauh", "banyak", "tolong", "halo", "hai", "oke", "sip", "yuk", "dong", "deh", "sih", "nih"}:
        # Stretch last vowel or final char by 2-3x
        idx = max((i for i, c in enumerate(low) if c in "aiueo"), default=len(low) - 1)
        if rng.random() < 0.5:
            idx = len(low) - 1
        rep = rng.randint(2, 3)
        return low[: idx + 1] + low[idx] * rep + low[idx + 1 :]
    return word


class EmpiricalCorruptor:
    """IndoCollex-grounded Indonesian texting corruptor."""

    def __init__(self, indocollex_for_to_inf: dict[str, list[str]]):
        self.collex_map = indocollex_for_to_inf

    @classmethod
    def from_indocollex(cls, path: Path = DATA_DIR / "indocollex_mappings.json") -> "EmpiricalCorruptor":
        from rapidfuzz import fuzz

        ic = json.loads(path.read_text(encoding="utf-8"))
        allowed_types = {"disemvoweling", "shorten", "sound-alter", "space-dash"}
        combined: dict[str, list[str]] = {}

        def _is_clean_indo_variant(orig: str, var: str) -> bool:
            if var == orig or not var.isalpha() or " " in var:
                return False
            if not (2 <= len(var) <= len(orig) + 1):
                return False
            # Exclude English/foreign/unrelated dictionary entries via char similarity
            # or strict consonant-subsequence check
            if fuzz.ratio(orig, var) >= 58.0:
                return True
            # Accept pure subsequence shortenings (e.g. dengan -> dgn, untuk -> utk)
            it = iter(orig)
            return all(c in it for c in var)

        for k, entries in ic["for_to_inf_morph"].items():
            for e in entries:
                if e.get("type") not in allowed_types:
                    continue
                v = e["transformed"]
                if _is_clean_indo_variant(k, v):
                    combined.setdefault(k, [])
                    if v not in combined[k]:
                        combined[k].append(v)

        for k, vals in ic["for_to_inf_dict"].items():
            for v in vals:
                if _is_clean_indo_variant(k, v) and len(v) <= len(k):
                    combined.setdefault(k, [])
                    if v not in combined[k]:
                        combined[k].append(v)

        return cls(combined)

    def corrupt(
        self,
        clean_text: str,
        *,
        mode: str,
        rng: random.Random,
        intensity: float | None = None,
    ) -> str:
        """Corrupt clean Indonesian sentence into realistic messy texting.

        Args:
            clean_text: Clean Indonesian target sentence.
            mode: 'formal' (allows register shifting + abbreviations) or
                  'norm' (ONLY orthography/abbreviation/reduplication/stretching/merging).
            rng: Deterministic random instance.
            intensity: Optional corruption rate in [0.25, 0.90]; sampled if None.
        """
        if intensity is None:
            # Mix light (1-2 typos/shorthands), medium, and heavy WhatsApp compression
            intensity = rng.choice([0.30, 0.50, 0.70, 0.85])

        # 1. Protect entities strictly
        placeholders: list[str] = []

        def _mask(m: re.Match[str]) -> str:
            idx = len(placeholders)
            placeholders.append(m.group(0))
            return f"__ENT{idx}__"

        s = _PROTECTED_RE.sub(_mask, clean_text)

        # 2. Phrase-level merges (e.g. tidak bisa -> gabisa/gbs, di rumah -> dirumah)
        if rng.random() < min(0.85, intensity + 0.15):
            for phrase, variants in MERGED_PHRASES_BOTH:
                if phrase in s.lower() and rng.random() < intensity:
                    rep = rng.choice(variants)
                    s = re.sub(rf"\b{re.escape(phrase)}\b", rep, s, count=1, flags=re.IGNORECASE)

        # 3. Reduplication `X-X` -> `X2` (with optional abbreviation of X: orang-orang -> org2)
        def _corrupt_redupl(m: re.Match[str]) -> str:
            if rng.random() > min(0.92, intensity + 0.2):
                return m.group(0)
            stem = m.group(1).lower()
            suffix = m.group(2)
            if stem in ORTHO_ABBREV and rng.random() < 0.6:
                stem = weighted_choice(rng, ORTHO_ABBREV[stem])
            return f"{stem}2{suffix}"

        s = _REDUPL_CLEAN_RE.sub(_corrupt_redupl, s)

        # 4. Word-level empirical corruption (protected spans untouched)
        parts = re.split(r"(__ENT\d+__)", s)
        out_parts: list[str] = []

        for part in parts:
            if re.fullmatch(r"__ENT\d+__", part):
                out_parts.append(part)
                continue

            def _corrupt_word(m: re.Match[str]) -> str:
                orig = m.group(0)
                low = orig.lower()
                # Preserve mid-sentence capitalized proper nouns (cities, people, brands)
                if orig[0].isupper() and m.start() > 0:
                    return orig

                # Boost corruption probability for ambiguous shorthand words so training
                # strongly covers every sense!
                p_word = min(0.92, intensity + 0.25) if low in AMBIGUOUS_TARGET_WORDS else intensity
                if rng.random() > p_word:
                    return orig

                # Formal mode allows register-shifting corruptions
                if mode == "formal" and low in REGISTER_CORRUPTIONS and rng.random() < 0.70:
                    return weighted_choice(rng, REGISTER_CORRUPTIONS[low])

                if low in ORTHO_ABBREV:
                    cand = weighted_choice(rng, ORTHO_ABBREV[low])
                    if rng.random() < 0.08:
                        cand = stretch_word(cand, rng)
                    return cand

                # IndoCollex empirical table (only safe orthographic ones for <norm>)
                if low in self.collex_map and rng.random() < 0.55:
                    cand = rng.choice(self.collex_map[low])
                    if mode == "formal" or len(cand) < len(low):
                        return cand

                # Occasional novel disemvoweling of longer common words (teaches byte generalization!)
                if len(low) >= 6 and rng.random() < 0.08 * intensity:
                    return disemvowel_indonesian(low, rng)

                # Occasional vowel stretching
                if rng.random() < 0.12 * intensity:
                    return stretch_word(low, rng)

                return orig

            out_parts.append(_WORD_RE.sub(_corrupt_word, part))

        s = "".join(out_parts)

        # 5. Casual WhatsApp formatting: lowercasing & dropped trailing punctuation
        if rng.random() < 0.78:
            # Lowercase non-entity text while keeping placeholder tokens uppercase
            parts = re.split(r"(__ENT\d+__)", s)
            s = "".join(p if re.fullmatch(r"__ENT\d+__", p) else p.lower() for p in parts)
        if rng.random() < 0.72 and s.endswith("."):
            s = s[:-1]
        if rng.random() < 0.30:
            s = s.replace(",", "")

        # 6. Optional casual filler/laughter ONLY in <formal> mode (since <formal> drops them)
        if mode == "formal" and rng.random() < 0.12:
            filler = rng.choice([" wkwk", " wkwkwk", " nih", " sih", " dong", " ya"])
            if not s.endswith(("?", "!")):
                s = s + filler

        # 7. Restore protected entities verbatim
        for idx, original in enumerate(placeholders):
            s = s.replace(f"__ENT{idx}__", original)

        s = re.sub(r"\s+", " ", s).strip()
        return s

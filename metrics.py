"""Evaluation metrics for MerahModels Indonesian Texting Normalizer.

Covers all benchmark slices with strict whole-span, signed-currency, and source-aware checks:
  1. test_stif_real: chrF++, BLEU, exact match, alignment-based word accuracy, paired bootstrap CIs
  2. ambiguous_shorthand: source-aware sense disambiguation accuracy (rejects unchanged copies)
  3. whatsapp_jaksel: chrF++, BLEU, English (Jaksel) preservation rate
  4. fidelity_and_identity: strict verbatim & canonical typed-span entity preservation (signed
     prices/currencies, dates, times + timezones/time-of-day, phones, case-sensitive order IDs,
     numbers + units + alphanumeric room/gate codes, exact multiplicity & unexpected additions)
     & exact-string NFC clean false-edit rate
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from typing import Callable, Iterable, Sequence

# Entity extraction regexes ordered from most specific to least specific.
# NOTE: `_PRICE_RE` MUST precede `_PHONE_RE` so amounts like `Rp 62000000000` are typed
# as prices rather than Indonesian `62...` phone numbers.
_URL_RE = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])")
_HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.-]{2,}")
# Require at least one digit inside order/tracking/ticket/flight IDs so plain Indonesian
# phrases like "no resi" or "jnt sediain" are never misclassified as order IDs.
_ORDER_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:INV|ORD|TRX|RESI|AWB|JNE|JNT|SPX|TKP|SHP|TKT|DEV|GA|ID|NO|POS|VCH|KA)[-/#:](?=[A-Za-z0-9-]*\d)[A-Za-z0-9-]{2,}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(?:INV|ORD|TRX|RESI|AWB|JNE|JNT|SPX|TKP|SHP|TKT)(?=[A-Z0-9]*\d)[A-Z0-9]{4,}(?![A-Za-z0-9])"
    r"|#[A-Z0-9-]*\d[A-Z0-9-]*(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_CURR_CODE_PAT = r"Rp\.?|IDR|USD|SGD|AUD|CAD|HKD|EUR|GBP|JPY|CNY|RMB|KRW|INR|THB|MYR|CHF"
_CURR_SYM_PAT = r"\$|€|£|¥|₩|₹|฿"
_PRICE_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?:[+\-\u2212]\s*)?(?:{_CURR_CODE_PAT})\s*(?:[+\-\u2212]\s*)?\d+(?:[.,]\d+)*(?:\s*(?:rb|ribu|jt|juta|miliar|milyar|triliun)|k)?(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])(?:[+\-\u2212]\s*)?(?-i:RM)\s*(?:[+\-\u2212]\s*)?\d+(?:[.,]\d+)*(?:\s*(?:rb|ribu|jt|juta|miliar|milyar|triliun)|k)?(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])(?:[+\-\u2212]\s*)?(?:{_CURR_SYM_PAT})\s*(?:[+\-\u2212]\s*)?\d+(?:[.,]\d+)*(?:\s*(?:rb|ribu|jt|juta|miliar|milyar|triliun)|k|m|b)?(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])(?:[+\-\u2212]\s*)?\d+(?:[.,]\d+)*\s*(?:IDR|USD|SGD|AUD|CAD|HKD|EUR|GBP|JPY|CNY|RMB|KRW|INR|THB|MYR|CHF)(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])(?:[+\-\u2212]\s*)?\d+(?:[.,]\d+)*\s*(?-i:RM)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(r"(?<![A-Za-z0-9])(?:\+62|62|08)[\d\s-]{8,14}\d(?![A-Za-z0-9])")
# Universal letter+digit alphanumeric codes (BOTH letter-first `JP1234567890`/`HEMAT50`/`A12`
# AND digit-leading `123jkt`/`12aB`/`081234567890jkt`). Runs AFTER `_NUMBER_RE` for digit-leading tokens so known
# quantity/duration units (`10mnt`, `5km`, `4jam`) are typed as numbers while `123jkt`/`12aB`/`4G` are protected.
_ALNUM_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Za-z0-9-]*[A-Za-z])(?=[A-Za-z0-9-]*\d)[A-Za-z][A-Za-z0-9-]{1,}(?![A-Za-z0-9])"
)
_DIGIT_LEAD_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])\d+(?!an(?![A-Za-z0-9]))[A-Za-z][A-Za-z0-9-]*(?![A-Za-z0-9])"
)
# Lowercase and sentence-initial Title-Case Indonesian `2`-reduplications (`org2`, `hati2`,
# `temen2ku`, `Sama2`, `Hati2`, `Temen2`) are skipped; ALL-CAPS / short codes (`HEMAT2`, `AB2`, `Ab2`) stay protected!
_INDO_REDUPL_2_RE = re.compile(r"^[A-Z]?[a-z]{2,}2(?:nya|an|in|kan|ku|mu)?$")

_MONTH_PAT = (
    r"Jan(?:uari|uary)?|Feb(?:ruari|ruary)?|Mar(?:et|ch)?|Apr(?:il)?|Mei|May|"
    r"Jun(?:i|e)?|Jul(?:i|y)?|Agu(?:stus)?|Agt|Aug(?:ust)?|Sep(?:t(?:ember)?)?|"
    r"Okt(?:ober)?|Oct(?:ober)?|Nov(?:ember)?|Des(?:ember)?|Dec(?:ember)?"
)
_DATE_RE = re.compile(
    rf"(?<![A-Za-z0-9])\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])\d{{4}}-\d{{2}}-\d{{2}}(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])\d{{1,2}}\s+(?:{_MONTH_PAT})(?:\s+\d{{2,4}})?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_TOD_PAT = r"(?:pagi|pg|siang|sg|sore|sr|malam|mlm|subuh|am|pm)"
_TZ_PAT = r"(?:WIB|WITA|WIT)"
_TIME_QUAL_PAT = rf"(?:\s*{_TZ_PAT}|\s*{_TOD_PAT})"
_TIME_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?:jam|jm\.?|pukul|pkl\.?)\s*\d{{1,2}}(?:[.:]\d{{2}}{_TIME_QUAL_PAT}{{0,2}}|-?an{_TIME_QUAL_PAT}{{0,2}}|{_TIME_QUAL_PAT}{{1,2}})(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])(?<!\d\s)(?:jam|jm\.?|pukul|pkl\.?)\s*\d{{1,2}}(?!\s*(?:mnt|menit|dtk|detik|jam|jm|hr|hari|mgg|minggu|bln|bulan|thn|tahun)\b)(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])\d{{1,2}}(?:[:.]\d{{2}})?\s*{_TZ_PAT}(?:\s*{_TOD_PAT})?(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])\d{{1,2}}(?:[:.]\d{{2}})?\s*{_TOD_PAT}(?:\s*{_TZ_PAT})?(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])\d{{1,2}}:\d{{2}}{_TIME_QUAL_PAT}{{0,2}}(?![A-Za-z0-9:])",
    re.IGNORECASE,
)
# Numbers with optional leading sign (when preceded by start/space/paren, never range hyphens)
# and Indonesian duration/magnitude/measurement units (glued or spaced).
# `_JAM_NOT_CLOCK` prevents `gate 4 jam 11.20`, `tgl 5 jam 7 pagi`, `no 15 jam 10 WIB`, or
# `no 3 jam 7an` from swallowing the preceding number, while `2 jam 5 menit` matches cleanly!
_JAM_NOT_CLOCK = rf"(?!\s*\d{{1,2}}(?:[.:]\d{{2}}|-?an\b|\s*(?:{_TOD_PAT}|{_TZ_PAT})\b))"
_SPACED_UNIT_PAT = (
    r"%|rb|ribu|jt|juta|miliar|milyar|triliun|"
    rf"mnt|menit|dtk|detik|jam{_JAM_NOT_CLOCK}|jm{_JAM_NOT_CLOCK}|hr|hari|mgg|minggu|bln|bulan|thn|th|tahun|"
    r"org|orang|kilometer|km|meter|kilogram|kg|mg|mcg|gr|gram|(?-i:g)|mililiter|ml|l|liter|cc|sentimeter|cm|milimeter|mm|mAh|gb|mb|tb"
)
_GLUED_UNIT_PAT = rf"{_SPACED_UNIT_PAT}|k|m|w|x"
_NUMBER_RE = re.compile(
    rf"(?:(?<=^)|(?<=[\s(\[:,=]))[+\-\u2212]\d+(?:[.,]\d+)*(?:\s+(?:{_SPACED_UNIT_PAT})|(?:{_GLUED_UNIT_PAT}))?(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?:\s+(?:{_SPACED_UNIT_PAT})|(?:{_GLUED_UNIT_PAT}))(?![A-Za-z0-9])"
    rf"|(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_MONTH_CANON = {
    "jan": "01", "januari": "01", "january": "01",
    "feb": "02", "februari": "02", "february": "02",
    "mar": "03", "maret": "03", "march": "03",
    "apr": "04", "april": "04",
    "mei": "05", "may": "05",
    "jun": "06", "juni": "06", "june": "06",
    "jul": "07", "juli": "07", "july": "07",
    "agu": "08", "agt": "08", "agustus": "08", "aug": "08", "august": "08",
    "sep": "09", "sept": "09", "september": "09",
    "okt": "10", "oktober": "10", "oct": "10", "october": "10",
    "nov": "11", "november": "11",
    "des": "12", "desember": "12", "dec": "12", "december": "12",
}
_TOD_CANON = {
    "pg": "pagi", "pagi": "pagi",
    "sg": "siang", "siang": "siang",
    "sr": "sore", "sore": "sore",
    "mlm": "malam", "malam": "malam",
    "subuh": "subuh", "am": "am", "pm": "pm",
}
_UNIT_CANON = {
    "ribu": "rb", "rb": "rb",
    "juta": "jt", "jt": "jt",
    "milyar": "miliar", "miliar": "miliar",
    "triliun": "triliun",
    "mnt": "menit", "menit": "menit",
    "dtk": "detik", "detik": "detik",
    "jm": "jam", "jam": "jam",
    "hr": "hari", "hari": "hari",
    "mgg": "minggu", "minggu": "minggu",
    "bln": "bulan", "bulan": "bulan",
    "thn": "tahun", "th": "tahun", "tahun": "tahun",
    "org": "orang", "orang": "orang",
    "gram": "g", "gr": "g", "g": "g",
    "kilogram": "kg", "kg": "kg",
    "kilometer": "km", "km": "km",
    "sentimeter": "cm", "cm": "cm",
    "milimeter": "mm", "mm": "mm",
    "mililiter": "ml", "ml": "ml",
    "liter": "l", "l": "l",
    "meter": "m", "m": "m",
    "kali": "x", "x": "x",
}

_WORD_RE = re.compile(r"[A-Za-z0-9À-ÖØ-öø-ÿ]+(?:[-'][A-Za-z0-9À-ÖØ-öø-ÿ]+)*")


def normalize_ws(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _boundary_pattern(span: str) -> str:
    """Strict whole-span regex closing prefix/suffix/sign/decimal/path/email/handle partial-match loopholes."""
    esc = re.escape(span)
    low = span.lower()
    is_url = low.startswith(("http://", "https://", "www."))
    is_handle = span.startswith("@")
    is_email = not is_url and not is_handle and bool(_EMAIL_RE.fullmatch(span))
    is_unsigned_price = not span.startswith(("+", "-", "\u2212")) and bool(_PRICE_RE.fullmatch(span))

    if not span:
        return esc
    if is_email:
        pre = r"(?<![A-Za-z0-9._%+-])"
    elif is_unsigned_price:
        pre = r"(?<![A-Za-z0-9+\-\u2212])(?<![+\-\u2212]\s)(?<!\d[.,])"
    elif span[0].isdigit():
        pre = r"(?<![A-Za-z0-9+\-\u2212])(?<!\d[.,])"
    elif is_handle:
        pre = r"(?<!\w)"
    elif span[0].isalnum():
        pre = r"(?<![A-Za-z0-9])"
    else:
        pre = ""

    if is_url:
        # Allow trailing sentence punctuation (`. `, `!!!`, `?!`, `),`, `).`, `.$`), NEVER domain/port/path/query/token continuations
        post = r"(?=[.,;:!?)\]]*(?:[\s<>\"']|$))"
    elif is_email:
        post = r"(?![A-Za-z0-9._%+-])"
    elif is_handle:
        post = r"(?![A-Za-z0-9_.-])"
    elif span[-1].isdigit():
        post = r"(?![A-Za-z0-9])(?![.,:]\d)(?!\s*(?:rb|ribu|jt|juta|miliar|milyar|triliun)\b)"
    elif span[-1].isalnum():
        post = r"(?![A-Za-z0-9])"
    else:
        post = ""
    return f"{pre}{esc}{post}"


def _count_span(text: str, span: str, *, case_sensitive: bool = True) -> int:
    if not span:
        return 0
    flags = 0 if case_sensitive else re.IGNORECASE
    return len(re.findall(_boundary_pattern(span), text, flags=flags))


def compute_chrf(preds: Sequence[str], refs: Sequence[str]) -> float:
    if not preds:
        return 0.0
    import sacrebleu

    metric = sacrebleu.CHRF(word_order=2)
    return float(metric.corpus_score(list(preds), [list(refs)]).score)


def compute_bleu(preds: Sequence[str], refs: Sequence[str]) -> float:
    if not preds:
        return 0.0
    import sacrebleu

    return float(sacrebleu.corpus_bleu(list(preds), [list(refs)]).score)


def paired_bootstrap_ci(
    preds_model: Sequence[str],
    preds_base: Sequence[str],
    refs: Sequence[str],
    metric_fn: Callable[[Sequence[str], Sequence[str]], float],
    *,
    n_boot: int = 2000,
    seed: int = 20261129,
) -> dict[str, float]:
    """Paired bootstrap 95% confidence interval for (model - baseline) delta.

    For `compute_chrf` and `compute_bleu`, uses sacrebleu's exact additive segment
    statistics (`_extract_corpus_statistics` + `_compute_score_from_stats`), producing
    bit-for-bit identical corpus scores at ~100ms per 5,000 resamples.
    """
    n = len(refs)
    assert len(preds_model) == len(preds_base) == n
    if n == 0:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_model_gt_base": 0.0}
    point = metric_fn(preds_model, refs) - metric_fn(preds_base, refs)
    rng = random.Random(seed)

    if metric_fn in (compute_chrf, compute_bleu):
        import numpy as np
        import sacrebleu

        sb_metric = sacrebleu.CHRF(word_order=2) if metric_fn is compute_chrf else sacrebleu.BLEU()
        ref_list = [list(refs)]
        stats_m = np.asarray(sb_metric._extract_corpus_statistics(list(preds_model), ref_list), dtype=np.int64)
        stats_b = np.asarray(sb_metric._extract_corpus_statistics(list(preds_base), ref_list), dtype=np.int64)
        deltas: list[float] = []
        for _ in range(n_boot):
            idxs = [rng.randrange(n) for _ in range(n)]
            sm = sb_metric._compute_score_from_stats(stats_m[idxs].sum(axis=0).tolist()).score
            sb = sb_metric._compute_score_from_stats(stats_b[idxs].sum(axis=0).tolist()).score
            deltas.append(float(sm - sb))
    else:
        deltas = []
        for _ in range(n_boot):
            idxs = [rng.randrange(n) for _ in range(n)]
            pm = [preds_model[i] for i in idxs]
            pb = [preds_base[i] for i in idxs]
            rf = [refs[i] for i in idxs]
            deltas.append(metric_fn(pm, rf) - metric_fn(pb, rf))

    deltas.sort()
    lo = deltas[int(0.025 * (n_boot - 1))]
    hi = deltas[int(0.975 * (n_boot - 1))]
    p_gt = sum(1 for d in deltas if d > 0) / n_boot
    return {
        "delta": round(point, 2),
        "ci_low": round(lo, 2),
        "ci_high": round(hi, 2),
        "bootstrap_win_rate": round(p_gt, 4),
        "p_model_gt_base": round(p_gt, 4),
    }


def compute_exact_match(preds: Sequence[str], refs: Sequence[str], *, case_sensitive: bool = False) -> float:
    if not preds:
        return 0.0
    matches = 0
    for p, r in zip(preds, refs):
        pn, rn = normalize_ws(p), normalize_ws(r)
        if not case_sensitive:
            pn, rn = pn.lower(), rn.lower()
        if pn == rn:
            matches += 1
    return 100.0 * matches / len(preds)


def compute_word_accuracy(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Alignment-based word accuracy (LCS matching over reference words)."""
    total_ref = 0
    matched = 0
    for p, r in zip(preds, refs):
        pt = tokenize_words(p)
        rt = tokenize_words(r)
        total_ref += len(rt)
        if not rt:
            continue
        sm = SequenceMatcher(None, pt, rt, autojunk=False)
        matched += sum(block.size for block in sm.get_matching_blocks())
    if total_ref == 0:
        return 100.0
    return 100.0 * matched / total_ref


def _canon_entity(kind: str, raw: str) -> str:
    s = raw.strip().rstrip(".,;:!?)")
    if kind == "url":
        # Preserve exact path/query case & Unicode characters (only lowercase scheme+host)
        m = re.match(r"^(https?://[^/?#]+|www\.[^/?#]+)(.*)$", s, re.IGNORECASE)
        if m:
            return m.group(1).lower() + m.group(2)
        return s
    if kind == "email":
        return s.lower()
    if kind == "handle":
        return s.lower()
    if kind == "phone":
        return re.sub(r"\D", "", s)
    if kind == "price":
        # Preserve BOTH sign (-/+ including Unicode minus) AND currency symbol/code (prefix OR suffix)!
        s_norm = s.replace("\u2212", "-")
        sign = ""
        m_sign = re.match(r"^\s*([+-])\s*(.*)$", s_norm)
        if m_sign:
            sign = m_sign.group(1)
            s_norm = m_sign.group(2)
        compact = re.sub(r"\s+", "", s_norm.lower()).replace("rp.", "rp")
        # Handle sign placed between currency and digits (e.g. "Rp -20.000", "$-180.49")
        m_inner = re.match(r"^([a-z$€£¥₩₹฿]+)([+-])(\d.*)$", compact)
        if m_inner:
            sign = m_inner.group(2)
            compact = m_inner.group(1) + m_inner.group(3)
        # Canonicalize suffix currency (`100usd` -> `usd100`) so prefix/suffix share one currency-checked key
        m_suf = re.match(r"^(\d+(?:[.,]\d+)*)(idr|usd|sgd|aud|cad|hkd|eur|gbp|jpy|cny|rmb|krw|inr|thb|myr|rm|chf)$", compact)
        if m_suf:
            compact = f"{m_suf.group(2)}{m_suf.group(1)}"
        compact = re.sub(r"^(rp\d+(?:[.,]\d+)*)ribu$", r"\1rb", compact)
        compact = re.sub(r"^(rp\d+(?:[.,]\d+)*)juta$", r"\1jt", compact)
        compact = re.sub(r"^(rp\d+(?:[.,]\d+)*)milyar$", r"\1miliar", compact)
        return f"{sign}{compact}"
    if kind in ("order_id", "code"):
        # Keep exact letter casing so `JNE90817263` / `INV-ABCD-123` / `HEMAT50` / `A12` cannot mutate or lowercase
        return re.sub(r"\s+", "", s)
    if kind == "date":
        low = re.sub(r"\s+", " ", s.lower())
        m_mon = re.match(rf"^(\d{{1,2}})\s+({_MONTH_PAT})(?:\s+(\d{{2,4}}))?$", low, re.IGNORECASE)
        if m_mon:
            day = str(int(m_mon.group(1)))
            mon = _MONTH_CANON.get(m_mon.group(2).lower(), m_mon.group(2).lower())
            yr = m_mon.group(3) or ""
            return f"{day}-{mon}-{yr}" if yr else f"{day}-{mon}"
        return low
    if kind == "time":
        # Preserve clock value, timezone (incl. glued `7WIB`), AND time-of-day (in ANY order!)
        m = re.search(r"(\d{1,2}(?:[.:]\d{2})?)", s)
        clock = m.group(1).replace(".", ":") if m else s.lower()
        tz_m = re.search(r"(?<![A-Za-z])(WIB|WITA|WIT)(?![A-Za-z])", s, re.IGNORECASE)
        tz = tz_m.group(1).lower() if tz_m else ""
        tod_m = re.search(rf"(?<![A-Za-z])({_TOD_PAT})(?![A-Za-z])", s, re.IGNORECASE)
        tod = _TOD_CANON.get(tod_m.group(1).lower(), "") if tod_m else ""
        parts = [clock]
        if tz:
            parts.append(tz)
        if tod:
            parts.append(tod)
        return "|".join(parts)
    if kind == "number":
        s_norm = s.replace("\u2212", "-")
        compact = re.sub(r"\s+", "", s_norm.lower())
        m_u = re.match(rf"^([+-]?\d+(?:[.,]\d+)*)({_GLUED_UNIT_PAT})$", compact, re.IGNORECASE)
        if m_u:
            val, unit = m_u.group(1), m_u.group(2).lower()
            return f"{val}{_UNIT_CANON.get(unit, unit)}"
        return compact
    return s.lower()


def extract_entities(text: str) -> list[tuple[str, str, str]]:
    """Extract non-overlapping protected entities: list of (kind, raw, canonical)."""
    occupied: list[tuple[int, int]] = []
    found: list[tuple[str, str, str]] = []

    def overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    patterns = [
        ("url", _URL_RE),
        ("email", _EMAIL_RE),
        ("handle", _HANDLE_RE),
        ("order_id", _ORDER_ID_RE),
        ("price", _PRICE_RE),
        ("phone", _PHONE_RE),
        ("date", _DATE_RE),
        ("time", _TIME_RE),
        ("code", _ALNUM_CODE_RE),
        ("number", _NUMBER_RE),
        ("code", _DIGIT_LEAD_CODE_RE),
    ]
    for kind, pat in patterns:
        for m in pat.finditer(text):
            raw = m.group(0).rstrip(".,;:!?)")
            start = m.start()
            end = start + len(raw)
            if end <= start or overlaps(start, end):
                continue
            # Skip Indonesian `2`-reduplication (org2, hati2, barang2nya, masing2)
            if kind == "code" and _INDO_REDUPL_2_RE.match(raw):
                continue
            if kind == "number" and raw == "2" and start > 0 and text[start - 1].isalpha():
                continue
            occupied.append((start, end))
            found.append((kind, raw, _canon_entity(kind, raw)))
    return found


def _canonical_price_variants(canon: str) -> set[str]:
    """Allowed meaning-preserving price equivalents (never alters sign, numeric value, or currency)."""
    out = {canon}
    sign = ""
    body = canon
    if body.startswith(("+", "-")):
        sign, body = body[0], body[1:]
    m = re.match(r"^rp(\d+)rb$", body)
    if m:
        v = m.group(1)
        out.add(f"{sign}rp{v}.000")
        out.add(f"{sign}rp{v},000")
    m2 = re.match(r"^rp(\d+)\.000$", body)
    if m2:
        out.add(f"{sign}rp{m2.group(1)}rb")
    return out


def _match_canonical_entity_counts(
    src_entities: list[tuple[str, str, str]],
    pred_entities: list[tuple[str, str, str]],
    *,
    pred_text: str | None = None,
) -> tuple[int, list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Match typed canonical entities with exact multiplicity (no substring loopholes)."""
    pred_pool = list(pred_entities)
    matched = 0
    missing: list[tuple[str, str, str]] = []
    kamar_used: Counter[str] = Counter()

    for s_kind, s_raw, s_canon in src_entities:
        hit_idx: int | None = None
        used_kamar_val: str | None = None
        for idx, (p_kind, _p_raw, p_canon) in enumerate(pred_pool):
            if p_kind == s_kind and p_canon == s_canon:
                hit_idx = idx
                break
            if s_kind == "price" and p_kind == "price" and p_canon in _canonical_price_variants(s_canon):
                hit_idx = idx
                break
            # Allow `2x` -> `2 kali` (numeric value unchanged; `2x` extracted with glued `x`, `2 kali` as `2`)
            if s_kind == "number" and p_kind == "number" and s_canon == f"{p_canon}x":
                hit_idx = idx
                break
            # Allow ambiguous shorthand `12 km` -> `12 kamar` ONLY up to the actual count of `<val> kamar` in `pred_text`
            if (
                s_kind == "number"
                and p_kind == "number"
                and s_canon == f"{p_canon}km"
                and " " in s_raw
                and pred_text is not None
            ):
                kamar_total = len(
                    re.findall(rf"(?<![A-Za-z0-9]){re.escape(p_canon)}\s+kamar(?![A-Za-z0-9])", pred_text, re.IGNORECASE)
                )
                if kamar_used[p_canon] < kamar_total:
                    hit_idx = idx
                    used_kamar_val = p_canon
                    break
            # Allow bare Indonesian Rupiah amount (`150rb`, `500rb`, `2jt`) -> explicit `Rp 150rb`/`Rp 2jt` (exact amount & magnitude preserved, never sign or foreign currency)
            if (
                s_kind == "number"
                and p_kind == "price"
                and not s_canon.startswith(("+", "-"))
                and re.match(r"^\d+(?:[.,]\d+)*(?:rb|jt)$", s_canon)
                and p_canon in _canonical_price_variants(f"rp{s_canon}")
            ):
                hit_idx = idx
                break
            # Allow bare clock number (e.g. `11.00`) to match prefixed time (`pukul 11.00`) ONLY when clock matches & no tz added
            if s_kind == "number" and p_kind == "time" and "|" not in p_canon and s_canon.replace(".", ":") == p_canon:
                hit_idx = idx
                break
            # Allow bare time without prefix to match prefixed time ONLY when clock + tz match identically
            if {s_kind, p_kind} <= {"time"} and p_canon == s_canon:
                hit_idx = idx
                break
        if hit_idx is not None:
            matched += 1
            if used_kamar_val is not None:
                kamar_used[used_kamar_val] += 1
            pred_pool.pop(hit_idx)
        else:
            missing.append((s_kind, s_raw, s_canon))

    unexpected = pred_pool
    return matched, missing, unexpected


def entity_present_in_text(kind: str, raw: str, canon: str, pred: str) -> bool:
    """Strict whole-span / typed-entity check (no substring or partial fallback loopholes)."""
    if _count_span(pred, raw, case_sensitive=False) > 0:
        # For URLs, verify exact path/query Unicode & case too
        if kind != "url" or _count_span(pred, raw, case_sensitive=True) > 0:
            return True
    pred_entities = extract_entities(pred)
    matched, _, _ = _match_canonical_entity_counts([(kind, raw, canon)], pred_entities)
    return matched == 1


def compute_entity_preservation(
    sources: Sequence[str],
    preds: Sequence[str],
    explicit_entities: Sequence[Sequence[str]] | None = None,
) -> dict[str, float | int | list]:
    """Compute strict verbatim AND canonical whole-span entity preservation + unexpected additions."""
    total = 0
    preserved_canon = 0
    preserved_verbatim = 0
    unexpected_total = 0
    failures: list[dict[str, str]] = []
    verbatim_failures: list[dict[str, str]] = []

    for idx, (src, pred) in enumerate(zip(sources, preds)):
        src_auto = extract_entities(src)
        pred_auto = extract_entities(pred)
        _, _, unexp = _match_canonical_entity_counts(src_auto, pred_auto, pred_text=pred)
        unexpected_total += len(unexp)

        if explicit_entities is not None and explicit_entities[idx]:
            # Track exact multiplicity of each explicit entity in the row
            ent_counts = Counter(e.strip() for e in explicit_entities[idx] if e.strip())
            for ent_clean, req_count in ent_counts.items():
                total += req_count
                verb_hits = min(req_count, _count_span(pred, ent_clean, case_sensitive=True))
                preserved_verbatim += verb_hits
                if verb_hits < req_count:
                    verbatim_failures.append(
                        {"idx": str(idx), "entity": ent_clean, "source": src, "pred": pred}
                    )

                ci_total = _count_span(pred, ent_clean, case_sensitive=False)
                ci_src_total = _count_span(src, ent_clean, case_sensitive=False)
                ci_hits = min(req_count, ci_total)
                # Track unexpected duplication of explicit non-auto spans only when count exceeds source occurrences
                if ci_total > max(req_count, ci_src_total) and not extract_entities(ent_clean):
                    unexpected_total += ci_total - max(req_count, ci_src_total)
                # For URLs and case-sensitive order/tracking/alphanumeric codes, require exact case match
                is_url_ent = ent_clean.lower().startswith(("http://", "https://", "www."))
                extracted_ent = extract_entities(ent_clean)
                is_case_code_ent = (
                    len(extracted_ent) == 1
                    and extracted_ent[0][1].strip() == ent_clean
                    and extracted_ent[0][0] in ("order_id", "code")
                )
                if is_url_ent:
                    canon_hits = verb_hits
                    if canon_hits < req_count:
                        s_c = _canon_entity("url", ent_clean)
                        p_urls = [c for k, _, c in pred_auto if k == "url" and c == s_c]
                        canon_hits = min(req_count, len(p_urls))
                elif is_case_code_ent:
                    canon_hits = verb_hits
                elif ci_hits >= req_count:
                    canon_hits = req_count
                else:
                    # ONLY fall back to typed canonical matching when the ENTIRE explicit span
                    # is a single typed entity (never match "Jl. Melati No. 42" via bare "42"!).
                    if len(extracted_ent) == 1 and extracted_ent[0][1].strip() == ent_clean:
                        k, r, c = extracted_ent[0]
                        m_cnt, _, _ = _match_canonical_entity_counts([(k, r, c)] * req_count, pred_auto)
                        canon_hits = max(ci_hits, m_cnt)
                    else:
                        canon_hits = ci_hits

                preserved_canon += canon_hits
                if canon_hits < req_count:
                    failures.append({"idx": str(idx), "entity": ent_clean, "source": src, "pred": pred})
        else:
            total += len(src_auto)
            m_cnt, missing, _ = _match_canonical_entity_counts(src_auto, pred_auto, pred_text=pred)
            preserved_canon += m_cnt
            # Verbatim count on auto entities
            pred_raw_counts = Counter(raw for _, raw, _ in pred_auto)
            for k, raw, _c in src_auto:
                if pred_raw_counts[raw] > 0:
                    preserved_verbatim += 1
                    pred_raw_counts[raw] -= 1
                else:
                    verbatim_failures.append({"idx": str(idx), "entity": f"{k}:{raw}", "source": src, "pred": pred})
            for k, raw, _c in missing:
                failures.append({"idx": str(idx), "entity": f"{k}:{raw}", "source": src, "pred": pred})

    rate_canon = 100.0 * preserved_canon / total if total else 100.0
    rate_verb = 100.0 * preserved_verbatim / total if total else 100.0
    return {
        "entity_preservation_pct": round(rate_canon, 2),
        "entity_preservation_verbatim_pct": round(rate_verb, 2),
        "entities_preserved": preserved_canon,
        "entities_preserved_verbatim": preserved_verbatim,
        "entities_total": total,
        "unexpected_entities_added": unexpected_total,
        "sample_failures": failures[:10],
        "sample_verbatim_failures": verbatim_failures[:10],
    }


def compute_false_edit_rate(
    sources: Sequence[str],
    preds: Sequence[str],
    *,
    ignore_case_first_char: bool = False,
) -> dict[str, float | int]:
    """Fraction of already-clean / English / technical messages altered by the normalizer.

    Uses exact string comparison (preserving newlines, indentation, and internal multi-spaces)
    so flattening `'A  B' -> 'A B'` or indented code blocks is properly counted as a false edit.
    """
    if not sources:
        return {"false_edit_sentence_pct": 0.0, "false_edit_word_pct": 0.0, "edited_sentences": 0, "total_sentences": 0}
    edited_sents = 0
    total_words = 0
    edited_words = 0
    for src, pred in zip(sources, preds):
        s_raw = unicodedata.normalize("NFC", src)
        p_raw = unicodedata.normalize("NFC", pred)
        if ignore_case_first_char and s_raw and p_raw:
            s_cmp = s_raw[0].lower() + s_raw[1:]
            p_cmp = p_raw[0].lower() + p_raw[1:]
        else:
            s_cmp, p_cmp = s_raw, p_raw
        if s_cmp != p_cmp:
            edited_sents += 1
        sw = tokenize_words(s_raw)
        pw = tokenize_words(p_raw)
        total_words += len(sw)
        sm = SequenceMatcher(None, sw, pw, autojunk=False)
        matched = sum(b.size for b in sm.get_matching_blocks())
        edited_words += max(len(sw), len(pw)) - matched

    return {
        "false_edit_sentence_pct": round(100.0 * edited_sents / len(sources), 2),
        "false_edit_word_pct": round(100.0 * edited_words / max(1, total_words), 2),
        "edited_sentences": edited_sents,
        "total_sentences": len(sources),
    }


def _count_phrase(text: str, phrase: str) -> int:
    p = phrase.strip().lower()
    if not p:
        return 0
    pre = r"(?<!\w)" if p[0].isalnum() else ""
    post = r"(?!\w)" if p[-1].isalnum() else r"(?=$|\s|[,;:!?)])"
    return len(re.findall(f"{pre}{re.escape(p)}{post}", text.lower()))


def _contains_phrase(text: str, phrase: str) -> bool:
    return _count_phrase(text, phrase) > 0


def compute_disambiguation_accuracy(
    preds: Sequence[str],
    expected_terms: Sequence[Sequence[str]],
    forbidden_terms: Sequence[Sequence[str]] | None = None,
    *,
    sources: Sequence[str] | None = None,
    shorthands: Sequence[str] | None = None,
) -> dict[str, float | int]:
    """Measure context-dependent shorthand disambiguation accuracy.

    When `sources` (and optionally `shorthands`) are provided, rejects copying the raw
    shorthand unchanged when the expected word already happened to occur elsewhere in the
    source (e.g. `12 km dgn kamar mandi` must resolve `km` -> `kamar`, raising the count of
    `kamar` from 1 to 2 or removing `km`).
    """
    if not preds:
        return {"disambiguation_acc_pct": 0.0, "correct": 0, "total": 0}
    correct = 0
    for i, pred in enumerate(preds):
        exp = expected_terms[i]
        forb = forbidden_terms[i] if forbidden_terms is not None else []
        src = sources[i] if sources is not None else None
        sh = shorthands[i].strip().lower() if (shorthands is not None and shorthands[i]) else None

        if src is not None:
            # Check if the shorthand itself (or its dotted title form, e.g. `dr.`) is an expected surface form
            sh_is_expected = sh is not None and any(t.strip().rstrip(".").lower() == sh for t in exp)
            if sh_is_expected:
                has_expected = any(_contains_phrase(pred, t) for t in exp)
            else:
                # Require either: expected term count increased over source, OR shorthand was removed and expected appears
                exp_increased = any(_count_phrase(pred, t) > _count_phrase(src, t) for t in exp)
                sh_resolved = (sh is None) or (_count_phrase(pred, sh) < _count_phrase(src, sh))
                has_expected = exp_increased and sh_resolved
            # Only penalize forbidden terms that were newly introduced (or exceed source count)
            has_forbidden = any(_count_phrase(pred, t) > _count_phrase(src, t) for t in forb)
        else:
            has_expected = any(_contains_phrase(pred, t) for t in exp)
            has_forbidden = any(_contains_phrase(pred, t) for t in forb)

        if has_expected and not has_forbidden:
            correct += 1
    return {
        "disambiguation_acc_pct": round(100.0 * correct / len(preds), 2),
        "correct": correct,
        "total": len(preds),
    }


def compute_english_preservation(
    preds: Sequence[str],
    english_words_list: Sequence[Sequence[str]],
) -> dict[str, float | int]:
    """Measure % of intentional English (Jaksel) words preserved untouched in <norm>."""
    total = 0
    kept = 0
    for pred, words in zip(preds, english_words_list):
        for w in words:
            total += 1
            if _contains_phrase(pred, w):
                kept += 1
    return {
        "english_preservation_pct": round(100.0 * kept / max(1, total), 2),
        "kept": kept,
        "total": total,
    }


def evaluate_predictions(rows: Iterable[dict], preds: Sequence[str]) -> dict:
    """Compute core quality metrics given dataset rows and aligned predictions."""
    row_list = list(rows)
    assert len(row_list) == len(preds), f"Length mismatch: {len(row_list)} vs {len(preds)}"
    refs = [r["target"] for r in row_list]
    sources = [r["source"] for r in row_list]
    out: dict = {
        "n": len(row_list),
        "chrf": round(compute_chrf(preds, refs), 2),
        "bleu": round(compute_bleu(preds, refs), 2),
        "word_acc": round(compute_word_accuracy(preds, refs), 2),
        "exact_match": round(compute_exact_match(preds, refs), 2),
    }
    if any(r.get("expected_terms") for r in row_list):
        sub_p, sub_e, sub_f, sub_s, sub_sh = [], [], [], [], []
        for r, p in zip(row_list, preds):
            if r.get("expected_terms"):
                sub_p.append(p)
                sub_e.append(r["expected_terms"])
                sub_f.append(r.get("forbidden_terms", []))
                sub_s.append(r["source"])
                sub_sh.append(r.get("shorthand", ""))
        out["disambiguation"] = compute_disambiguation_accuracy(
            sub_p, sub_e, sub_f, sources=sub_s, shorthands=sub_sh
        )
    if any(r.get("english_words") for r in row_list):
        sub_p, sub_ew = [], []
        for r, p in zip(row_list, preds):
            if r.get("english_words"):
                sub_p.append(p)
                sub_ew.append(r["english_words"])
        out["english_preservation"] = compute_english_preservation(sub_p, sub_ew)
    if any(r.get("entities") for r in row_list):
        sub_s, sub_p, sub_ent = [], [], []
        for r, p in zip(row_list, preds):
            if r.get("entities"):
                sub_s.append(r["source"])
                sub_p.append(p)
                sub_ent.append(r["entities"])
        out["entity_fidelity"] = compute_entity_preservation(sub_s, sub_p, sub_ent)
    else:
        ent_all = compute_entity_preservation(sources, preds)
        if ent_all["entities_total"] > 0:
            out["entity_fidelity_auto"] = {
                k: v for k, v in ent_all.items() if k not in ("sample_failures", "sample_verbatim_failures")
            }
    if any(r.get("is_identity") for r in row_list):
        id_s = [r["source"] for r in row_list if r.get("is_identity")]
        id_p = [p for r, p in zip(row_list, preds) if r.get("is_identity")]
        out["clean_false_edit"] = compute_false_edit_rate(id_s, id_p)
    return out

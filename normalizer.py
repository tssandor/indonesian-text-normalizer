"""Clean user-facing Python API for MerahModels Indonesian Texting Normalizer.

Supports both ONNX Runtime (CPU/edge, fp32 or int8 with KV-cache) and PyTorch checkpoints,
with deterministic production safety guards:
  - Sentence & newline chunking (preserves line breaks, indentation, and long messages >350 chars)
  - Conservative pass-through for common SQL, CLI commands, code statements, CommonMark fenced
    Markdown blocks (0–3 leading spaces), pure HTML markup, non-Latin lines, multi-space quoted
    literals, and overlength unbroken tokens
  - Collision-safe verbatim mask-and-restore for URLs (including Unicode/full-width), emails,
    HTML/special tags (`<div ...>`, `</s>`), signed/non-ASCII currency amounts (`-Rp 20.000`, `¥1200`),
    standalone ALL-CAPS codes (mixed-case text) & `kode`/`voucher`/`kupon`-introduced codes (ALL-CAPS
    shouting, incl. stacked `KODE VOUCHER ...`), uppercase Indonesian license plates (mixed-case text
    or `plat`/`nopol`/`stnk`-introduced in ALL-CAPS shouting), non-ASCII/accented words (`São`, `Łódź`,
    `¿`, `¡`), emojis, and NFKC symbols (`m²`, `½`, `™`)
  - ALL-CAPS soft-lowercasing preserving acronyms, hyphenated/alphanumeric IDs, and voucher codes
  - Post-verifier checking signed & prefix/suffix currencies, dates, times (with combined time-of-day
    & timezone), phones, case-preserved order/tracking & digit-bearing alphanumeric codes (`123jkt`,
    `081234567890jkt`, `12aB`, `4G`, `HEMAT50`, `HEMAT2`, `A12`), numbers/units, repetition/clause
    loops, severe truncation, max_new_tokens cutoffs, and leaked STIF placeholders
    (`on_guard_failure="fallback"|"raise"`)

Example:
    from normalizer import IndonesianNormalizer

    norm = IndonesianNormalizer("runs/v05-mt5-small-pruned/onnx_int8", num_threads=4)
    print(norm.normalize("bsk gw ga bs mampir k bengkel krn lg ribet bgt sm pindahan, maaf yaa", mode="norm"))
    print(norm.normalize("bsk gw ga bs mampir k bengkel krn lg ribet bgt sm pindahan, maaf yaa", mode="formal"))
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import time
from typing import Literal, Sequence
import unicodedata

from metrics import _match_canonical_entity_counts, extract_entities

Mode = Literal["norm", "formal"]
GuardAction = Literal["fallback", "raise"]


class NormalizationGuardError(RuntimeError):
    """Raised when `on_guard_failure='raise'` and output fails safety verification."""

    def __init__(self, reason: str, source: str, raw_prediction: str) -> None:
        super().__init__(f"Normalization guard failed ({reason}): {source!r} -> {raw_prediction!r}")
        self.reason = reason
        self.source = source
        self.raw_prediction = raw_prediction


@dataclass
class NormalizationResult:
    text: str
    mode: Mode
    chunks: int
    fell_back_chunks: int
    fallback_reasons: list[str]
    bypassed_chunks: int
    gen_ms: float = 0.0
    gen_tokens: int = 0


def max_new_tokens_for(text: str, *, is_byte_tokenizer: bool = True) -> int:
    """Hard output-length cap preventing runaway repetition loops."""
    if is_byte_tokenizer:
        return min(256, int(len(text.encode("utf-8")) * 1.8) + 32)
    return min(224, max(int(len(text.split()) * 3.5) + 40, int(len(text.encode("utf-8")) * 1.2) + 32))


# --- Conservative SQL / CLI / code / HTML bypass detectors ---
# Designed to catch real technical lines while NEVER swallowing Indonesian chat like
# "cat tembok rmh gw...", "return brgnya gmn...", "helm motor ilang", or "bs order by wa ga kak?".

_SQL_RE = re.compile(
    r"^\s*(?:"
    r"SELECT\s+(?:['\"*]|DISTINCT\b|[A-Za-z_]\w*\s*\(.*\)|\d+\s*(?:;|$|[+\-*/]|AS\b|FROM\b)|\S+.+(?:\bFROM\b|;))"
    r"|INSERT\s+INTO\b"
    r"|UPDATE\s+[A-Za-z_][\w.]*\s+SET\b"
    r"|DELETE\s+FROM\b"
    r"|TRUNCATE\s+(?:TABLE\s+)?[A-Za-z_][\w.]*"
    r"|CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|INDEX|VIEW|DATABASE|SCHEMA)\b"
    r"|ALTER\s+(?:TABLE|INDEX|VIEW|DATABASE)\b"
    r"|DROP\s+(?:TABLE|INDEX|VIEW|DATABASE)\b"
    r"|SHOW\s+(?:TABLES|DATABASES|COLUMNS|INDEX|CREATE|VARIABLES)\b"
    r"|SHOW\s+STATUS\s*(?:;|LIKE\b|WHERE\b|$)"
    r"|EXPLAIN\s+(?:ANALYZE\s+)?SELECT\b"
    r")",
    re.IGNORECASE,
)

# Dev CLI binaries that require a realistic subcommand, flag, URL, user@host, or path argument
_CLI_STRICT_RE = re.compile(
    r"^\s*(?:\$\s*)?(?:"
    r"(?:git|docker|docker-compose|kubectl|terraform|brew|apt-get|yum|dnf|"
    r"npm|npx|pnpm|yarn|uv|pip|pip3|pytest|python3|rustc|cmake|"
    r"curl|wget|ssh|scp|rsync|psql|sqlite3|mysql|redis-cli|chmod|chown|"
    r"mkdir|grep|rg|awk|sed|jq|xargs|sudo|gcloud|aws|az)\s+"
    r"(?:--?[A-Za-z0-9]|https?://|\S+@\S+|~|\.?/|/\S|"
    r"(?:install|uninstall|upgrade|update|remove|add|run|build|test|check|lock|sync|exec|ps|logs|pull|push|commit|checkout|branch|merge|rebase|status|diff|log|clone|init|apply|plan|destroy|get|describe|delete|start|stop|restart|compose|fmt|clippy|doc)\b)"
    r"|cargo\s+(?:--?[A-Za-z0-9]|(?:build|test|run|check|add|remove|fmt|clippy|doc|new|init|install|bench)\b)"
    r"|(?:pytest|python3|ls|pwd)\s*$"
    r")"
)
# Shell commands whose names overlap Indonesian/English words (`cat` = paint, `cp` = contact person,
# `helm` = helmet, `apt`, `go`, `make`, `find`, `head`, `tail`, `ls`, `rm`, `mv`, `cd`, `pwd`, `echo`,
# `printf`, `node`, `python`, `export`, `env`) — REQUIRE explicit CLI syntax (prompt `$ `, flag `-x`,
# real path starting with `/` / `./` / `../` / `~/` [never `2/3` or `food/grab`], pipe/redirect `|`/`>`/`<`,
# assignment `KEY=VAL`, or quoted arg).
_CLI_AMBIG_CMD_RE = re.compile(
    r"^\s*(?:\$\s*)?(?:ls|cd|pwd|cat|head|tail|find|cp|mv|rm|echo|printf|helm|apt|go|make|node|python|export|env)\b(?:\s|$)"
)
_CLI_SYNTAX_SIGNAL_RE = re.compile(
    r"^\s*\$\s|\s--?[A-Za-z0-9]|\s(?:~/|\.\.?/|/[A-Za-z0-9._-]+)|[|><]|['\"].*['\"]|\b[A-Z_][A-Z0-9_]*=\S"
)
_CLI_BREW_HELM_SUB_RE = re.compile(
    r"^\s*(?:\$\s*)?(?:helm|apt|go|make)\s+(?:install|upgrade|uninstall|update|lint|template|repo|run|build|test|mod|get|clean|all)\b"
)

# Code syntax detector — requires real syntax tokens (`:`, `=`, `(`, `;`, operators), never bare prose words or `>= 50rb`
_CODE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"def\s+[A-Za-z_]\w*\s*\("
    r"|async\s+def\s+[A-Za-z_]\w*\s*\("
    r"|class\s+[A-Z][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*:\s*$"
    r"|import\s+[A-Za-z_][\w.]*(?:\s+as\s+[A-Za-z_]\w*)?\s*$"
    r"|from\s+[A-Za-z_.][\w.]*\s+import\s+"
    r"|for\s+[A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*\s+in\s+.+:\s*$"
    r"|while\s+.+:\s*$"
    r"|if\s+.+:\s*$"
    r"|elif\s+.+:\s*$"
    r"|else\s*:\s*$"
    r"|try\s*:\s*$"
    r"|except\b.*:\s*$"
    r"|finally\s*:\s*$"
    r"|const\s+[A-Za-z_]\w*\s*="
    r"|let\s+[A-Za-z_]\w*\s*="
    r"|var\s+[A-Za-z_]\w*\s*="
    r"|function\s+[A-Za-z_]\w*\s*\("
    r"|(?:print|console\.\w+|fmt\.\w+|System\.out\.\w+)\s*\(.*\)\s*;?\s*$"
    r"|return\s+(?:True|False|None|\d+\s*(?:[+\-*/;]|$)|[A-Za-z_]\w*\s*(?:\(|\[|\s+[+\-*/=])|['\"\{\[])"
    r")"
    r"|(?:==|&&|\|\||::|\{\s*\"[^\"]+\"\s*:|\)\s*=>)"
)
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_INDENTED_CODE_SIGNAL_RE = re.compile(r"[=(){}\[\];:'\"#]|//|->")
_QUOTED_MULTISPACE_RE = re.compile(r"(['\"]).*?\s{2,}.*?\1")
_PURE_HTML_LINE_RE = re.compile(r"^\s*<[a-zA-Z][\w-]*(?:\s+[^<>]*)?>.*</[a-zA-Z][\w-]*>\s*$")
_HAS_LATIN_RE = re.compile(r"[A-Za-z]")

# Maskable verbatim spans that SentencePiece NFKC / byte-fallback / subwords can perturb
_URL_MASK_RE = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", re.IGNORECASE)
_EMAIL_MASK_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])")
_HTML_OR_SPECIAL_TAG_RE = re.compile(
    r"</?(?:s|pad|unk|norm|formal)>|</?[a-zA-Z][\w-]*(?:\s+[^<>]*)?/?>",
    re.IGNORECASE,
)
# Mask signed currency amounts (`-Rp 20.000`, `−Rp 20.000`, `-$180.49`) and non-ASCII currency
# amounts (`¥1200`, `€1200`, `£50`, `₩5000`) verbatim so signs and symbols can never be dropped/mangled.
_SIGNED_OR_SYM_PRICE_MASK_RE = re.compile(
    r"(?<![A-Za-z0-9])[+\-\u2212]\s*(?:Rp\.?|IDR|USD|SGD|AUD|CAD|HKD|EUR|GBP|JPY|CNY|RMB|KRW|INR|THB|MYR|CHF|\$|€|£|¥|₩|₹|฿)\s*\d+(?:[.,]\d+)*(?:\s*(?:rb|ribu|jt|juta|miliar|milyar|triliun)|k|m|b)?(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(?:Rp\.?|IDR|USD|SGD|AUD|CAD|HKD|EUR|GBP|JPY|CNY|RMB|KRW|INR|THB|MYR|CHF|\$|€|£|¥|₩|₹|฿)\s*[+\-\u2212]\s*\d+(?:[.,]\d+)*(?:\s*(?:rb|ribu|jt|juta|miliar|milyar|triliun)|k|m|b)?(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(?:€|£|¥|₩|₹|฿)\s*\d+(?:[.,]\d+)*(?:\s*(?:rb|ribu|jt|juta)|k|m|b)?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
# Indonesian vehicle license plates: unintroduced in mixed-case text (`AB 4321 KL`), and
# introducer-scoped in ALL-CAPS shouting text (`CEK PLAT AB 4321 HR YA KAK`, `STNK MOTOR AB 4321 KL`)
# so explicit `plat`/`nopol` always takes precedence while `GW 2 HR` and `STNK GW 2 THN` stay unmasked.
_PLATE_MASK_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{1,2}\s+\d{1,4}\s+[A-Z]{1,3}(?![A-Za-z0-9])")
_SHOUTING_PLATE_MASK_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:plat|nopol)(?:\s+(?:nomor|no\.?|mobil|motor))?\s+)([A-Z]{1,2}\s+\d{1,4}\s+[A-Z]{1,3})(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])(stnk(?:\s+(?:nomor|no\.?|mobil|motor))?\s+)"
    r"((?!(?:GW|SY|AK|KM)\s)[A-Z]{1,2}\s+\d{1,4}\s+(?!(?:THN|BLN|MGG|HR)(?![A-Za-z0-9]))[A-Z]{1,3})(?![A-Za-z0-9])",
    re.IGNORECASE,
)
# Introduced voucher / coupon / code tokens (both mixed-case & ALL-CAPS shouting), including stacked
# introducers (`PAKE KODE VOUCHER BSK YA KAK`, `PAKE KODE VOUCHER ONGKIR YA KAK`, `kode voucher Hemat2`).
_INTRO_CODE_MASK_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:kode|voucher|kupon)(?:\s+(?:kode|voucher|kupon|promo))*\s+)(#?[A-Za-z0-9][A-Za-z0-9_-]{1,})(?![A-Za-z0-9_@-])",
    re.IGNORECASE,
)
# Standalone >=4-letter ALL-CAPS tokens in non-shouting text (e.g. `kodenya HEMATBGT`, `kupon diskonnya SERBUHEMAT`, `pswd wifinya RUMAHKITA`)
_STANDALONE_ALLCAPS_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{4,}(?![A-Za-z0-9])")
_SHOUTING_NON_CODE_WORDS = frozenset({
    "KODE", "VOUCHER", "PROMO", "KUPON", "YANG", "UNTUK", "TIDAK", "SUDAH", "BELUM",
    "DARI", "SAMA", "BISA", "LAGI", "HARI", "JADI", "KALAU", "KALO", "MASIH", "ANDA",
    "SAYA", "KAMI", "MEREKA", "TERIMA", "KASIH", "TOLONG", "MOHON", "SILAKAN", "CEK",
    "LIHAT", "PAKAI", "PAKE", "GUNAKAN", "BAYAR", "TRANSFER", "MASUK", "NOMOR", "BIAR",
    "AGAR", "DAPAT", "BUAT", "TERSEBUT", "NYA", "NYA,", "YA", "KAK",
    "GA", "GAK", "GK", "TDK", "BLM", "UDH", "GW", "GUE", "SY", "AK", "AKU", "KM", "LU",
    "LO", "YG", "DR", "DI", "KE", "INI", "ITU", "KOK", "AJA", "AJ", "JG", "TP", "KL",
    "SM", "JD", "LG", "BS", "BG", "HR", "DONG", "NIH", "SIH", "KAN", "NAH", "LAH",
    "PUN", "ADA", "APA", "BKN", "MINTA", "COBA", "GIMANA", "GMN", "KENAPA", "KNP",
})
_LIST_PREFIX_RE = re.compile(r"^(\s*(?:\d{1,3}[.)]|[-*•]|>+)\s+)")
_STIF_PLACEHOLDER_RE = re.compile(
    r"\bxxx(?:number|user|phone|date|percent|time|money|email)xxx\b",
    re.IGNORECASE,
)

# Common Indonesian acronyms to keep uppercase when lowercasing ALL-CAPS shouting text
_KEEP_UPPER = frozenset({
    "BCA", "BRI", "BNI", "BSI", "BTN", "PLN", "PDAM", "BPJS", "KTP", "SIM", "NPWP", "STNK",
    "WIB", "WITA", "WIT", "RS", "RSUD", "CV", "PDF", "CSV", "JSON", "SQL", "API", "URL", "HTTP",
    "HTTPS", "HR", "HRD", "IT", "QA", "UI", "UX", "CEO", "CTO", "CFO", "SOP", "KPI", "SLA",
    "OTW", "DP", "COD", "MRT", "LRT", "KRL", "CGK", "SUB", "DPS", "JKT", "BDG", "SBY", "ATM",
    "QRIS", "PIN", "OTP", "SMS", "WA", "IG", "HP", "AC", "TV", "LED", "VIP", "SPX", "JNE",
    "JNT", "POS", "USD", "IDR", "SGD", "EUR", "GBP", "AUD", "JPY", "PT", "TBK", "RT", "RW",
})
_CODE_INTRODUCERS = frozenset({"KODE", "VOUCHER", "KUPON", "REF", "SKU", "PLAT", "ID"})
_STREET_INTRODUCERS = frozenset({"JALAN", "JL", "JL."})
_TYPO_PUNCT_OK = frozenset({"\u2018", "\u2019", "\u201c", "\u201d", "\u2013", "\u2014", "\u2026"})


def _is_maskable_nonascii_char(ch: str) -> bool:
    """True for non-ASCII chars that SentencePiece NFKC or pruned byte-fallback can mangle.

    Includes emojis, non-Latin scripts, NFKC symbols (m², ½, ™), non-ASCII currencies (¥, €, £),
    inverted punctuation (¿, ¡), and accented Latin letters (São, Łódź).
    """
    o = ord(ch)
    if o < 128:
        return False
    if ch in _TYPO_PUNCT_OK:
        return False
    return True


def _looks_like_code_or_cli(line: str, *, in_code_block: bool = False) -> bool:
    """Conservative detector for SQL, CLI commands, code blocks, pure HTML, non-Latin, or multi-space literals."""
    if not line.strip():
        return True
    if not _HAS_LATIN_RE.search(line):
        return True
    if _PURE_HTML_LINE_RE.match(line):
        return True
    if _QUOTED_MULTISPACE_RE.search(line):
        return True
    if _SQL_RE.search(line) or _CLI_STRICT_RE.match(line) or _CODE_LINE_RE.search(line):
        return True
    if _CLI_AMBIG_CMD_RE.match(line) and (_CLI_SYNTAX_SIGNAL_RE.search(line) or _CLI_BREW_HELM_SUB_RE.match(line)):
        return True
    # Indented line with code syntax (or inside a multi-line code block), NEVER plain indented chat
    if line.startswith(("  ", "\t")) and (in_code_block or _INDENTED_CODE_SIGNAL_RE.search(line)):
        return True
    # Single unbroken token > 120 chars (hashes, base64, JWTs, pathological repeats)
    toks = line.strip().split()
    if len(toks) == 1 and len(toks[0]) > 120:
        return True
    return False


def _is_all_caps_shouting(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 6:
        return False
    words = re.findall(r"[A-Za-z]+", text)
    if len(words) < 3:
        return False
    upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
    return upper_ratio >= 0.85


def _soft_lowercase_shouting(text: str) -> str:
    """Convert ALL-CAPS shouting Indonesian text to lowercase while protecting acronyms, IDs, codes, and street `Dr.`."""
    parts = re.split(r"(\s+)", text)
    out: list[str] = []
    prev_word = ""
    for part in parts:
        if not part or part.isspace():
            out.append(part)
            continue
        # Separate leading/trailing simple punctuation
        m = re.match(r"^([^A-Za-z0-9]*)([A-Za-z0-9-]+)([^A-Za-z0-9]*)$", part)
        if not m:
            out.append(part)
            prev_word = part.strip(".,;:!?").upper()
            continue
        pre, core, post = m.group(1), m.group(2), m.group(3)
        core_up = core.upper()
        # Keep placeholders, hyphenated/alphanumeric IDs (`INV-ABCD-123`, `13A`), acronyms, and voucher codes intact!
        if (
            re.match(r"^XPH\d+X$", core)
            or any(c.isdigit() for c in core)
            or "-" in core
            or (core_up in _KEEP_UPPER and not (core_up == "HR" and prev_word.isdigit()))
            or (
                prev_word in _CODE_INTRODUCERS
                and core_up not in _CODE_INTRODUCERS
                and core_up not in _SHOUTING_NON_CODE_WORDS
                and len(core) >= 4
            )
        ):
            out.append(part)
        elif core_up == "DR" and prev_word in _STREET_INTRODUCERS:
            out.append(f"{pre}Dr{post}" if post.startswith(".") else f"{pre}Dr.{post}")
        elif core.isupper() and len(core) >= 2:
            out.append(f"{pre}{core.lower()}{post}")
        else:
            out.append(part)
        prev_word = core_up
    return "".join(out)


def _split_line_into_chunks(line: str, max_chars: int = 220) -> list[str]:
    """Split a long single line into <= max_chars sentence/clause chunks without dropping text."""
    stripped = line.strip()
    if len(stripped) <= max_chars:
        return [stripped] if stripped else []

    sents = re.split(r"(?<=[.!?])\s+", stripped)
    chunks: list[str] = []
    buf = ""
    for s in sents:
        if not s:
            continue
        if len(s) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            sub_parts = re.split(r"(?<=[,;:])\s+", s)
            sub_buf = ""
            for sp in sub_parts:
                if len(sp) > max_chars:
                    if sub_buf:
                        chunks.append(sub_buf)
                        sub_buf = ""
                    w_buf = ""
                    for w in sp.split():
                        if len(w) > max_chars:
                            if w_buf:
                                chunks.append(w_buf)
                                w_buf = ""
                            # Keep overlength unbroken tokens isolated (bypassed verbatim downstream!)
                            chunks.append(w)
                        elif w_buf and len(w_buf) + 1 + len(w) > max_chars:
                            chunks.append(w_buf)
                            w_buf = w
                        else:
                            w_buf = f"{w_buf} {w}".strip() if w_buf else w
                    if w_buf:
                        chunks.append(w_buf)
                elif sub_buf and len(sub_buf) + 1 + len(sp) > max_chars:
                    chunks.append(sub_buf)
                    sub_buf = sp
                else:
                    sub_buf = f"{sub_buf} {sp}".strip() if sub_buf else sp
            if sub_buf:
                chunks.append(sub_buf)
        elif buf and len(buf) + 1 + len(s) > max_chars:
            chunks.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip() if buf else s
    if buf:
        chunks.append(buf)
    return chunks


def _mask_verbatim_spans(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace URLs, emails, HTML/special tags, signed/non-ASCII prices, and non-ASCII runs/words with ASCII placeholders."""
    replacements: list[tuple[str, str]] = []
    used_idx = 0
    text_low = text.lower()

    def next_ph(kind: str) -> str:
        nonlocal used_idx
        while True:
            idx = used_idx
            used_idx += 1
            if kind == "url":
                ph = f"https://u{idx}.invalid"
            elif kind == "email":
                ph = f"u{idx}@u.invalid"
            else:
                ph = f"XPH{idx}X"
            if ph.lower() not in text_low:
                return ph

    def sub_re(s: str, pat: re.Pattern[str], kind: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            raw = m.group(0)
            trail = ""
            if kind == "url":
                stripped = raw.rstrip(".,;:!?)")
                trail = raw[len(stripped):]
                raw = stripped
                if not raw:
                    return m.group(0)
            ph = next_ph(kind)
            replacements.append((ph, raw))
            return ph + trail
        return pat.sub(_repl, s)

    is_shouting = _is_all_caps_shouting(text)
    masked = text
    masked = sub_re(masked, _URL_MASK_RE, "url")
    masked = sub_re(masked, _EMAIL_MASK_RE, "email")
    masked = sub_re(masked, _HTML_OR_SPECIAL_TAG_RE, "tag")
    masked = sub_re(masked, _SIGNED_OR_SYM_PRICE_MASK_RE, "price")
    def _mask_intro_code(m: re.Match[str]) -> str:
        intro, code = m.group(1), m.group(2)
        code_up = code.upper()
        if re.match(r"^XPH\d+X$", code) or code.isdigit() or code_up in _SHOUTING_NON_CODE_WORDS:
            return m.group(0)
        if is_shouting:
            if code.isupper():
                ph = next_ph("code")
                replacements.append((ph, code))
                return f"{intro}{ph}"
            return m.group(0)
        # In mixed-case text, explicit introducers take precedence for ALL-CAPS codes (>=2 chars, not common acronyms),
        # digit-bearing alphanumeric codes (`Hemat2`, `123jkt`, `081234567890jkt`, `MERAH2026`), and `#`-prefixed codes,
        # while leaving ordinary lowercase prose words (`voucher gratis`, `kode promo grab`) untouched!
        if (code.isupper() and code not in _KEEP_UPPER) or any(c.isdigit() for c in code) or code.startswith("#"):
            ph = next_ph("code")
            replacements.append((ph, code))
            return f"{intro}{ph}"
        return m.group(0)

    if not is_shouting:
        masked = sub_re(masked, _PLATE_MASK_RE, "code")
        masked = _INTRO_CODE_MASK_RE.sub(_mask_intro_code, masked)

        # In non-shouting text, protect any standalone >=4-letter ALL-CAPS token (e.g. `HEMATBGT`,
        # `SERBUHEMAT`, `RUMAHKITA`, `ONGKIR`) not already in common acronyms `_KEEP_UPPER`!
        def _mask_caps_code(m: re.Match[str]) -> str:
            tok = m.group(0)
            if tok in _KEEP_UPPER or re.match(r"^XPH\d+X$", tok):
                return tok
            ph = next_ph("code")
            replacements.append((ph, tok))
            return ph

        masked = _STANDALONE_ALLCAPS_CODE_RE.sub(_mask_caps_code, masked)
    else:
        # In ALL-CAPS shouting text:
        # 1. Mask vehicle plates directly introduced by `plat`/`nopol`/`stnk` (`CEK PLAT AB 4321 HR YA KAK`)
        def _mask_shouting_plate(m: re.Match[str]) -> str:
            intro = m.group(1) or m.group(3)
            plate = m.group(2) or m.group(4)
            ph = next_ph("code")
            replacements.append((ph, plate))
            return f"{intro}{ph}"

        masked = _SHOUTING_PLATE_MASK_RE.sub(_mask_shouting_plate, masked)

        # 2. Mask tokens directly introduced by `kode`/`voucher`/`kupon` (including stacked introducers
        #    and short codes like `PAKE KODE VOUCHER BSK YA KAK` or `PAKE KODE VOUCHER ONGKIR YA KAK`).
        masked = _INTRO_CODE_MASK_RE.sub(_mask_intro_code, masked)

    # Mask whole words containing accented/non-ASCII letters (e.g. `São`, `Łódź`) so we never split a word
    def _mask_nonascii_word(m: re.Match[str]) -> str:
        tok = m.group(0)
        if any(_is_maskable_nonascii_char(c) and unicodedata.category(c).startswith("L") for c in tok):
            ph = next_ph("uni")
            replacements.append((ph, tok))
            return ph
        return tok

    masked = re.sub(r"[^\s.,;:!?()\"']+", _mask_nonascii_word, masked)

    # Mask remaining contiguous non-ASCII symbols/emojis/NFKC chars/inverted punct (🚗💨🙏, m², ½, ™, ¿, ¡)
    out_chars: list[str] = []
    i = 0
    n = len(masked)
    while i < n:
        if _is_maskable_nonascii_char(masked[i]):
            j = i + 1
            while j < n and (
                _is_maskable_nonascii_char(masked[j])
                or masked[j] in ("\u200d", "\ufe0f", "\ufe0e")
                or unicodedata.category(masked[j]) in ("Mn", "Mc", "Me")
            ):
                j += 1
            span = masked[i:j]
            ph = next_ph("uni")
            replacements.append((ph, span))
            out_chars.append(ph)
            i = j
        else:
            out_chars.append(masked[i])
            i += 1
    return "".join(out_chars), replacements


def _restore_verbatim_spans(pred: str, replacements: list[tuple[str, str]]) -> tuple[str, bool]:
    """Restore all placeholders exactly once; returns (restored_text, all_restored_ok)."""
    if not replacements:
        return pred, True
    out = pred
    for ph, raw in replacements:
        pat = re.compile(re.escape(ph), re.IGNORECASE)
        matches = pat.findall(out)
        if len(matches) != 1:
            return pred, False
        out = pat.sub(lambda _m, r=raw: r, out, count=1)
    return out, True


def _has_repetition_loop(src: str, pred: str) -> bool:
    src_words = re.findall(r"\w+", src.lower())
    pred_words = re.findall(r"\w+", pred.lower())
    if not pred_words:
        return True
    # Runaway length expansion vs source
    if len(pred_words) > max(12, int(len(src_words) * 2.5) + 8):
        return True
    # Same token repeated >= 4 times consecutively when absent from source
    run = 1
    for i in range(1, len(pred_words)):
        if pred_words[i] == pred_words[i - 1]:
            run += 1
            if run >= 4:
                tok = pred_words[i]
                if f"{tok} {tok} {tok}" not in " ".join(src_words):
                    return True
        else:
            run = 1
    # Back-to-back duplicated multi-word phrase (3..10 words repeated consecutively, e.g. duplicated clause)
    n_p = len(pred_words)
    src_joined = " ".join(src_words)
    for k in range(3, min(11, n_p // 2 + 1)):
        for i in range(0, n_p - 2 * k + 1):
            seg = pred_words[i : i + k]
            if seg == pred_words[i + k : i + 2 * k]:
                phrase = " ".join(seg)
                if f"{phrase} {phrase}" not in src_joined:
                    return True
    return False


def _verify_chunk_guard(src: str, pred: str, *, hit_token_cap: bool = False) -> str | None:
    """Return failure reason string if `pred` violated deterministic guard checks, else None."""
    if not pred.strip():
        return "empty_output"
    if hit_token_cap:
        return "hit_max_new_tokens"
    if len(src) >= 35 and len(pred) < int(len(src) * 0.45):
        return "severe_truncation"
    if _has_repetition_loop(src, pred):
        return "repetition_loop"
    if _STIF_PLACEHOLDER_RE.search(pred) and not _STIF_PLACEHOLDER_RE.search(src):
        return "leaked_stif_placeholder"

    # Strict typed entity verification (signed & prefix/suffix currencies, dates, times + tz/tod, phones,
    # case-sensitive order IDs & digit-bearing codes, numbers + units; exact multiplicity & no additions)
    src_ents = extract_entities(src)
    pred_ents = extract_entities(pred)
    _, missing, unexpected = _match_canonical_entity_counts(src_ents, pred_ents, pred_text=pred)
    if missing:
        return f"entity_missing_or_altered:{missing[0][0]}:{missing[0][1]}"
    if unexpected:
        return f"entity_unexpected_added:{unexpected[0][0]}:{unexpected[0][1]}"
    return None


class IndonesianNormalizer:
    """Dual-mode (<norm> / <formal>) Indonesian texting normalizer (ONNX Runtime or PyTorch)."""

    def __init__(
        self,
        model_id_or_dir: str | Path,
        *,
        backend: Literal["auto", "onnx", "torch"] = "auto",
        subfolder: str | None = None,
        num_threads: int | None = None,
        device: str = "cpu",
        guard_entities: bool = True,
        on_guard_failure: GuardAction = "fallback",
        max_chunk_chars: int = 220,
    ) -> None:
        from transformers import AutoTokenizer

        if on_guard_failure not in ("fallback", "raise"):
            raise ValueError(f"on_guard_failure must be 'fallback' or 'raise', got {on_guard_failure!r}")

        self.model_id_or_dir = str(model_id_or_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id_or_dir)
        self.is_byte_tokenizer = len(self.tokenizer) <= 512
        self.guard_entities = guard_entities
        self.on_guard_failure = on_guard_failure
        self.max_chunk_chars = max_chunk_chars

        path = Path(self.model_id_or_dir)
        resolved_subfolder = subfolder
        local_onnx_dir: Path | None = None
        if path.is_dir():
            if resolved_subfolder:
                cand = path / resolved_subfolder
                if cand.is_dir() and any(cand.glob("*.onnx")):
                    local_onnx_dir = cand
            elif any(path.glob("*.onnx")):
                local_onnx_dir = path
            elif (path / "onnx").is_dir() and any((path / "onnx").glob("*.onnx")):
                local_onnx_dir = path / "onnx"
                resolved_subfolder = "onnx"

        def _load_onnx(target: str, sub: str | None, local_dir: Path | None) -> None:
            import onnxruntime as ort
            from optimum.onnxruntime import ORTModelForSeq2SeqLM

            sess_opts = ort.SessionOptions()
            if num_threads is not None:
                sess_opts.intra_op_num_threads = num_threads
                sess_opts.inter_op_num_threads = 1
            self.backend = "onnx"
            self.device = "cpu"
            ort_kwargs: dict = {
                "provider": "CPUExecutionProvider",
                "session_options": sess_opts,
            }
            if sub:
                ort_kwargs["subfolder"] = sub
            if local_dir is not None:
                if (
                    (local_dir / "encoder_model.onnx").exists()
                    and (local_dir / "decoder_model.onnx").exists()
                    and (local_dir / "decoder_with_past_model.onnx").exists()
                ):
                    ort_kwargs.update(
                        encoder_file_name="encoder_model.onnx",
                        decoder_file_name="decoder_model.onnx",
                        decoder_with_past_file_name="decoder_with_past_model.onnx",
                    )
            else:
                ort_kwargs.update(
                    encoder_file_name="encoder_model.onnx",
                    decoder_file_name="decoder_model.onnx",
                    decoder_with_past_file_name="decoder_with_past_model.onnx",
                )
            self.model = ORTModelForSeq2SeqLM.from_pretrained(target, **ort_kwargs)

        def _load_torch() -> None:
            from transformers import AutoModelForSeq2SeqLM

            self.backend = "torch"
            self.device = device
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id_or_dir).to(device)
            self.model.eval()

        if backend == "torch":
            _load_torch()
        elif backend == "onnx":
            if path.is_dir():
                _load_onnx(str(local_onnx_dir or path), None, local_onnx_dir or path)
            else:
                _load_onnx(self.model_id_or_dir, resolved_subfolder if resolved_subfolder is not None else "onnx", None)
        else:
            # backend == "auto": prefer local ONNX (root or onnx/), or remote HF ONNX (`onnx/`), else PyTorch
            if local_onnx_dir is not None:
                _load_onnx(str(local_onnx_dir), None, local_onnx_dir)
            elif not path.is_dir():
                try:
                    _load_onnx(
                        self.model_id_or_dir,
                        resolved_subfolder if resolved_subfolder is not None else "onnx",
                        None,
                    )
                except Exception:
                    _load_torch()
            else:
                _load_torch()

    def _generate_raw_chunks(self, chunks: list[str], mode: Mode) -> tuple[list[tuple[str, bool]], float, int]:
        """Run greedy seq2seq generation on non-empty chunks; returns ([(decoded, hit_cap)], gen_ms, gen_tokens)."""
        if not chunks:
            return [], 0.0, 0
        eos_id = self.tokenizer.eos_token_id
        total_gen_ms = 0.0
        total_gen_tokens = 0
        if self.backend == "onnx" or len(chunks) == 1:
            results: list[tuple[str, bool]] = []
            for ch in chunks:
                prefixed = f"<{mode}> {ch}"
                cap = max_new_tokens_for(ch, is_byte_tokenizer=self.is_byte_tokenizer)
                inputs = self.tokenizer(
                    prefixed,
                    max_length=320,
                    truncation=True,
                    return_token_type_ids=False,
                    return_tensors="pt",
                )
                if self.backend == "torch":
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                t0 = time.perf_counter()
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=cap,
                    do_sample=False,
                    num_beams=1,
                )
                total_gen_ms += (time.perf_counter() - t0) * 1000.0
                seq = out_ids[0].tolist()
                start_id = getattr(self.model.config, "decoder_start_token_id", None)
                gen_steps = max(0, len(seq) - (1 if (seq and start_id is not None and seq[0] == start_id) else 0))
                total_gen_tokens += gen_steps
                hit_cap = gen_steps >= cap and (eos_id is None or seq[-1] != eos_id)
                out = self.tokenizer.decode(out_ids[0], skip_special_tokens=True)
                results.append((re.sub(r"\s+", " ", out).strip(), hit_cap))
            return results, total_gen_ms, total_gen_tokens

        # Batched PyTorch path
        prefixed = [f"<{mode}> {ch}" for ch in chunks]
        cap = max(max_new_tokens_for(ch, is_byte_tokenizer=self.is_byte_tokenizer) for ch in chunks)
        inputs = self.tokenizer(
            prefixed,
            max_length=320,
            truncation=True,
            padding=True,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        t0 = time.perf_counter()
        out_ids = self.model.generate(**inputs, max_new_tokens=cap, do_sample=False, num_beams=1)
        total_gen_ms = (time.perf_counter() - t0) * 1000.0
        decoded = self.tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        start_id = getattr(self.model.config, "decoder_start_token_id", None)
        results = []
        for row_ids, txt in zip(out_ids.tolist(), decoded):
            # Strip trailing pad tokens only (preserve leading decoder_start_token_id check)
            end_i = len(row_ids)
            while end_i > 1 and row_ids[end_i - 1] == self.tokenizer.pad_token_id:
                end_i -= 1
            trimmed = row_ids[:end_i]
            gen_steps = max(0, len(trimmed) - (1 if (trimmed and start_id is not None and trimmed[0] == start_id) else 0))
            total_gen_tokens += gen_steps
            hit_cap = gen_steps >= cap and (eos_id is None or (trimmed and trimmed[-1] != eos_id))
            results.append((re.sub(r"\s+", " ", txt).strip(), hit_cap))
        return results, total_gen_ms, total_gen_tokens

    def _normalize_single_with_meta(self, text: str, mode: Mode) -> NormalizationResult:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if mode not in ("norm", "formal"):
            raise ValueError(f"mode must be 'norm' or 'formal', got {mode!r}")
        if not text or not text.strip():
            return NormalizationResult(text="", mode=mode, chunks=0, fell_back_chunks=0, fallback_reasons=[], bypassed_chunks=0)

        lines = text.splitlines(keepends=True)
        line_plans: list[tuple[str, str, str, list[dict]]] = []
        model_inputs: list[str] = []

        bypassed = 0
        total_chunks = 0
        in_code_block = any(_CODE_LINE_RE.search(ln) for ln in lines)
        fence_char: str | None = None
        fence_len: int = 0

        for raw_line in lines:
            m_end = re.search(r"(\r\n|\n|\r)$", raw_line)
            eol = m_end.group(1) if m_end else ""
            body = raw_line[: len(raw_line) - len(eol)] if eol else raw_line

            # Preserve CommonMark-compliant fenced code blocks (tracking exact fence char & length;
            # ignores single-line inline backticks like ```haha```).
            if self.guard_entities:
                if fence_char is not None:
                    bypassed += 1
                    total_chunks += 1
                    line_plans.append(("", body, eol, []))
                    if re.match(rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$", body):
                        fence_char = None
                        fence_len = 0
                    continue
                m_open = _FENCE_OPEN_RE.match(body)
                if m_open:
                    delim, rest = m_open.group(1), m_open.group(2)
                    # Backtick info strings cannot contain backticks (prevents inline ```haha``` opening a fence)
                    if not (delim[0] == "`" and "`" in rest):
                        fence_char = delim[0]
                        fence_len = len(delim)
                        bypassed += 1
                        total_chunks += 1
                        line_plans.append(("", body, eol, []))
                        continue

            if not body.strip():
                line_plans.append(("", body, eol, []))
                continue

            if self.guard_entities and _looks_like_code_or_cli(body, in_code_block=in_code_block):
                bypassed += 1
                total_chunks += 1
                line_plans.append(("", body, eol, []))
                continue

            lead_m = _LIST_PREFIX_RE.match(body) if self.guard_entities else None
            if lead_m is None:
                lead_m = re.match(r"^(\s*)", body)
            lead = lead_m.group(1) if lead_m else ""
            trail_m = re.search(r"(\s*)$", body)
            trail = trail_m.group(1) if trail_m else ""
            core = body[len(lead) : len(body) - len(trail) if trail else len(body)]
            if not core:
                line_plans.append(("", body, eol, []))
                continue

            chunks = _split_line_into_chunks(core, max_chars=self.max_chunk_chars)
            plan_items: list[dict] = []
            for ch in chunks:
                total_chunks += 1
                if self.guard_entities and _looks_like_code_or_cli(ch, in_code_block=in_code_block):
                    bypassed += 1
                    plan_items.append({"orig": ch, "bypass": True})
                    continue

                if self.guard_entities:
                    masked, repls = _mask_verbatim_spans(ch)
                else:
                    masked, repls = ch, []

                model_in = _soft_lowercase_shouting(masked) if (self.guard_entities and _is_all_caps_shouting(masked)) else masked
                if len(self.tokenizer.encode(f"<{mode}> {model_in}", add_special_tokens=True)) > 310:
                    words = ch.split()
                    if len(words) <= 1:
                        bypassed += 1
                        plan_items.append({"orig": ch, "bypass": True})
                        continue
                    mid = max(1, len(words) // 2)
                    sub_chunks = [" ".join(words[:mid]), " ".join(words[mid:])]
                    total_chunks += 1
                    for sc in sub_chunks:
                        if not sc:
                            continue
                        sm, sr = _mask_verbatim_spans(sc) if self.guard_entities else (sc, [])
                        smi = _soft_lowercase_shouting(sm) if (self.guard_entities and _is_all_caps_shouting(sm)) else sm
                        idx = len(model_inputs)
                        model_inputs.append(smi)
                        plan_items.append({"orig": sc, "bypass": False, "idx": idx, "repls": sr})
                else:
                    idx = len(model_inputs)
                    model_inputs.append(model_in)
                    plan_items.append({"orig": ch, "bypass": False, "idx": idx, "repls": repls})
            line_plans.append((lead, trail, eol, plan_items))

        raw_outs, gen_ms, gen_tokens = self._generate_raw_chunks(model_inputs, mode) if model_inputs else ([], 0.0, 0)

        out_lines: list[str] = []
        fell_back = 0
        reasons: list[str] = []

        for lead, trail_or_body, eol, items in line_plans:
            if not items:
                out_lines.append(trail_or_body + eol)
                continue
            rendered_chunks: list[str] = []
            for it in items:
                if it["bypass"]:
                    rendered_chunks.append(it["orig"])
                    continue
                pred_raw, hit_cap = raw_outs[it["idx"]]
                restored, ok_restore = _restore_verbatim_spans(pred_raw, it["repls"])
                if self.guard_entities:
                    reason = None if ok_restore else "placeholder_restore_failed"
                    if reason is None:
                        reason = _verify_chunk_guard(it["orig"], restored, hit_token_cap=hit_cap)
                    if reason is not None:
                        if self.on_guard_failure == "raise":
                            raise NormalizationGuardError(reason, it["orig"], restored)
                        fell_back += 1
                        reasons.append(reason)
                        rendered_chunks.append(it["orig"])
                        continue
                rendered_chunks.append(restored)
            out_lines.append(lead + " ".join(rendered_chunks) + trail_or_body + eol)

        final_text = "".join(out_lines)
        if "\n" not in text and "\r" not in text and not text.startswith(("  ", "\t")):
            final_text = final_text.strip()
        return NormalizationResult(
            text=final_text,
            mode=mode,
            chunks=total_chunks,
            fell_back_chunks=fell_back,
            fallback_reasons=reasons,
            bypassed_chunks=bypassed,
            gen_ms=gen_ms,
            gen_tokens=gen_tokens,
        )

    def normalize_with_meta(self, text: str, mode: Mode = "norm") -> NormalizationResult:
        """Normalize text and return full chunking/guard/fallback/timing metadata."""
        return self._normalize_single_with_meta(text, mode)

    def normalize(self, text: str, mode: Mode = "norm") -> str:
        """Normalize a single Indonesian text message."""
        return self._normalize_single_with_meta(text, mode).text

    def normalize_batch(self, texts: Sequence[str], mode: Mode = "norm") -> list[str]:
        """Normalize a batch of messages with exact scalar/batch parity (including blank and CR/LF inputs)."""
        if texts is None or isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError("normalize_batch expects a sequence of strings, not None, str, or bytes")
        if mode not in ("norm", "formal"):
            raise ValueError(f"mode must be 'norm' or 'formal', got {mode!r}")
        if not texts:
            return []
        for idx_t, item in enumerate(texts):
            if not isinstance(item, str):
                raise TypeError(f"texts[{idx_t}] must be str, got {type(item).__name__}")
        if self.backend == "onnx":
            return [self.normalize(t, mode=mode) for t in texts]

        # Torch path: bypass blank strings cleanly and run identical chunking/guard logic
        out = [""] * len(texts)
        simple_indices: list[int] = []
        simple_inputs: list[tuple[str, list[tuple[str, str]]]] = []

        for i, t in enumerate(texts):
            if not t or not t.strip():
                out[i] = ""
                continue
            if (
                "\n" in t
                or "\r" in t
                or t.startswith(("  ", "\t"))
                or len(t.strip()) > self.max_chunk_chars
                or (self.guard_entities and (_looks_like_code_or_cli(t) or _LIST_PREFIX_RE.match(t)))
            ):
                out[i] = self.normalize(t, mode=mode)
                continue
            core = t.strip()
            masked, repls = _mask_verbatim_spans(core) if self.guard_entities else (core, [])
            model_in = _soft_lowercase_shouting(masked) if (self.guard_entities and _is_all_caps_shouting(masked)) else masked
            if len(self.tokenizer.encode(f"<{mode}> {model_in}", add_special_tokens=True)) > 310:
                out[i] = self.normalize(t, mode=mode)
                continue
            simple_indices.append(i)
            simple_inputs.append((core, repls))
            out[i] = model_in

        if simple_indices:
            batch_in = [out[i] for i in simple_indices]
            raw_outs, _, _ = self._generate_raw_chunks(batch_in, mode)
            for idx, (orig, repls), (pred_raw, hit_cap) in zip(simple_indices, simple_inputs, raw_outs):
                restored, ok_restore = _restore_verbatim_spans(pred_raw, repls)
                if self.guard_entities:
                    reason = None if ok_restore else "placeholder_restore_failed"
                    if reason is None:
                        reason = _verify_chunk_guard(orig, restored, hit_token_cap=hit_cap)
                    if reason is not None:
                        if self.on_guard_failure == "raise":
                            raise NormalizationGuardError(reason, orig, restored)
                        out[idx] = orig
                        continue
                out[idx] = restored
        return out

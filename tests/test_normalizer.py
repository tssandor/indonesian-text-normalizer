"""Unit & end-to-end tests for IndonesianNormalizer safety guards, chunking, and ONNX models."""

from pathlib import Path
import pytest

from normalizer import (
    IndonesianNormalizer,
    NormalizationGuardError,
    _has_repetition_loop,
    _is_all_caps_shouting,
    _looks_like_code_or_cli,
    _mask_verbatim_spans,
    _restore_verbatim_spans,
    _soft_lowercase_shouting,
    _split_line_into_chunks,
    _verify_chunk_guard,
)

ROOT = Path(__file__).resolve().parent.parent
V05_DIR = ROOT / "runs" / "v05-mt5-small-pruned" / "onnx_int8"
V04_DIR = ROOT / "runs" / "v04-mt5-small-pruned" / "onnx_int8"
V04_PT_DIR = ROOT / "runs" / "v04-mt5-small-pruned" / "model"
V05_PT_DIR = ROOT / "runs" / "v05-mt5-small-pruned" / "model"
BYT5_DIR = ROOT / "runs" / "v02-byt5-small" / "onnx_int8"
EDGE_MODEL_DIR = ROOT / "runs" / "v03-mbart-bbpe-8e3d" / "onnx_int8"

FLAGSHIP_DIR = V05_DIR if (V05_DIR / "encoder_model.onnx").exists() else V04_DIR
FLAGSHIP_PT_DIR = V05_PT_DIR if ((V05_PT_DIR / "model.safetensors").exists() or (V05_PT_DIR / "pytorch_model.bin").exists()) else V04_PT_DIR


def _has_onnx(d: Path) -> bool:
    return (d / "encoder_model.onnx").exists() and (d / "decoder_model.onnx").exists()


def _has_pt(d: Path) -> bool:
    return (d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists()


# --- Pure unit tests (run on every clone without needing runs/ weights) ---

def test_chunker_preserves_all_tail_content():
    msg = ("bsk sy mau kirim paket ke kantor pusat ya kak, tolong dicek dulu. " * 35) + "JANGAN TRANSFER. AB-729106."
    chunks = _split_line_into_chunks(msg, max_chars=220)
    assert len(chunks) > 5
    assert all(len(c) <= 220 for c in chunks)
    assert "JANGAN TRANSFER." in chunks[-1] and "AB-729106." in chunks[-1]


def test_mask_and_restore_preserves_urls_emails_emojis_tags_nfkc():
    src = "kode XPH0X cek https://example.id/Ａ?x=① k msqty.ddwo20@example.com harga <s>50rb</s> luas 45 m² otw 🚗💨🙏"
    masked, repls = _mask_verbatim_spans(src)
    assert "XPH0X" in masked  # literal user text stays untouched, placeholders pick non-colliding IDs
    assert "https://example.id/Ａ?x=①" not in masked
    assert "msqty.ddwo20@example.com" not in masked
    assert "<s>" not in masked and "</s>" not in masked
    assert "🚗" not in masked and "m²" not in masked
    restored, ok = _restore_verbatim_spans(masked, repls)
    assert ok and restored == src


def test_code_cli_and_allcaps_helpers():
    # Real code / SQL / CLI / HTML / non-Latin / overlength token MUST bypass
    assert _looks_like_code_or_cli("if x:") is True
    assert _looks_like_code_or_cli("    y = 'A  B'") is True
    assert _looks_like_code_or_cli("brew install ffmpeg jq") is True
    assert _looks_like_code_or_cli("INSERT INTO logs (level, msg) VALUES ('info', 'ok');") is True
    assert _looks_like_code_or_cli("SELECT 'sy ga bs dtg';") is True
    assert _looks_like_code_or_cli("SELECT 'bsk sy ga bs dtg'") is True
    assert _looks_like_code_or_cli("SELECT upper('bsk sy ga bs dtg')") is True
    assert _looks_like_code_or_cli("SHOW TABLES;") is True
    assert _looks_like_code_or_cli("SHOW STATUS;") is True
    assert _looks_like_code_or_cli("TRUNCATE TABLE logs;") is True
    assert _looks_like_code_or_cli("psql -U admin -d toko") is True
    assert _looks_like_code_or_cli('echo "bsk sy ga bs dtg"') is True
    assert _looks_like_code_or_cli("print('halo dunia')") is True
    assert _looks_like_code_or_cli("console.log('sy ga bs dtg')") is True
    assert _looks_like_code_or_cli("class FooBar:") is True
    assert _looks_like_code_or_cli("cargo build --release") is True
    assert _looks_like_code_or_cli('<div class="card">Halo</div>') is True
    assert _looks_like_code_or_cli("السلام عليكم") is True
    assert _looks_like_code_or_cli("x" * 500) is True

    # Ordinary Indonesian chat starting with CLI/SQL-like words, fractions, `>=`, or two spaces MUST NOT bypass
    assert _looks_like_code_or_cli("bsk sy mau makan siang d kantor") is False
    assert _looks_like_code_or_cli("cat tembok rmh gw blm kering jd blm bs pindahan") is False
    assert _looks_like_code_or_cli("cat tembok rmh 2/3 kaleng aja cukup") is False
    assert _looks_like_code_or_cli("return brgnya gmn ya kak, sy udh trf ongkirnya") is False
    assert _looks_like_code_or_cli("return brg-nya gmn kak, sy udh trf ongkirnya") is False
    assert _looks_like_code_or_cli("return brg/refund aja kak, brgnya rusak") is False
    assert _looks_like_code_or_cli("return 2 brg ya kak, yg 1 rusak") is False
    assert _looks_like_code_or_cli("select 2 warna aja ya kak") is False
    assert _looks_like_code_or_cli("show status pesanan sy dong kak") is False
    assert _looks_like_code_or_cli("class yoga: bsk jam 7 ya") is False
    assert _looks_like_code_or_cli("cargo update resinya dong kak") is False
    assert _looks_like_code_or_cli("go food/grab food sm aja ongkirnya") is False
    assert _looks_like_code_or_cli("hrg >= 50rb ga bs kak") is False
    assert _looks_like_code_or_cli("bs order by wa ga kak? sy ga pny aplikasinya") is False
    assert _looks_like_code_or_cli("helm motor gw ilang d parkiran") is False
    assert _looks_like_code_or_cli("  bsk sy ga bs dtg krn ujan") is False

    assert _is_all_caps_shouting("BSK GW GA BS DTG KRN LG SAKIT") is True
    lowered = _soft_lowercase_shouting("BSK TF KE BCA 123456 JAM 10 WIB")
    assert "BCA" in lowered and "WIB" in lowered and "bsk" in lowered
    assert "hr" in _soft_lowercase_shouting("GW 2 HR GA MASUK KERJA")
    assert "HR" in _soft_lowercase_shouting("TIM HR GA MASUK KERJA")
    assert "murah" in _soft_lowercase_shouting("PROMO MURAH BGT")
    voucher = _soft_lowercase_shouting("PAKAI KODE VOUCHER HEMATBGT YA KAK")
    assert "HEMATBGT" in voucher and "pakai" in voucher
    inv = _soft_lowercase_shouting("TOLONG CEK PESANAN INV-ABCD-123 YA")
    assert "INV-ABCD-123" in inv
    street = _soft_lowercase_shouting("KIRIM KE JALAN DR SUTOMO NOMOR 13A YA")
    assert "Dr." in street and "13A" in street
    street_dot = _soft_lowercase_shouting("KIRIM KE JALAN DR. SUTOMO NOMOR 13A YA")
    assert "Dr." in street_dot and ".." not in street_dot


def test_guard_catches_amount_change_repetition_and_stif_leak():
    assert _verify_chunk_guard("total Rp 100000000000 ya", "Total Rp 1000000000 ya") is not None
    assert _verify_chunk_guard("total -Rp 20.000 ya", "Total Rp 20.000 ya") is not None
    assert _verify_chunk_guard("total \u2212Rp 20.000 ya", "Total Rp 20.000 ya") is not None
    assert _verify_chunk_guard("total $180.49", "Total Rp180.49") is not None
    assert _verify_chunk_guard("total 100 USD ya", "total 100 EUR ya") is not None
    assert _verify_chunk_guard("minum 2 mg per hari", "minum 2 g per hari") is not None
    assert _verify_chunk_guard("jadwal tgl 1 Mei 2027, bkn 1 Mar 2027", "Jadwal tanggal 1 Mei 2027, bukan 1 Mei 2027") is not None
    assert _verify_chunk_guard("ketemu jam 7WIB", "ketemu jam 7WITA") is not None
    assert _verify_chunk_guard("mtg jam 7 malam WIB ya", "Meeting jam 7 malam WITA ya") is not None
    assert _verify_chunk_guard("mtg jam 7 malam WIB ya", "Meeting jam 7 malam ya") is not None
    assert _verify_chunk_guard("jam 7 WIB pagi", "Jam 7 WIB malam") is not None
    assert _verify_chunk_guard("ke gate A12 ya", "ke gate B19 ya") is not None
    assert _verify_chunk_guard("resi JP1234567890 blm nyampe", "Resi JP1234567809 belum sampai") is not None
    assert _verify_chunk_guard("kode voucher HEMAT50", "Kode voucher HEMAT5") is not None
    assert _verify_chunk_guard("kmr 12A", "kamar 12B") is not None
    assert _verify_chunk_guard("suhu -5", "suhu 5") is not None
    assert _verify_chunk_guard("bayar 2 juta", "bayar 2 ribu") is not None
    assert _verify_chunk_guard("jam 7 pagi", "jam 7 malam") is not None
    assert _verify_chunk_guard("resi JNE90817263", "resi jne90817263") is not None
    assert _verify_chunk_guard("jam 7 WITA", "pukul 17 WIB") is not None
    assert _verify_chunk_guard("3. konfirmasi k sy", "Xxxnumberxxx 3. Konfirmasi ke saya") == "leaked_stif_placeholder"
    assert _has_repetition_loop("bsk ya", "besok besok besok besok besok") is True
    assert _has_repetition_loop("kl ujan gw ga dtg", "Kalau hujan gue tidak datang kalau hujan gue tidak datang") is True
    assert _verify_chunk_guard("bsk sy dtg jam 7 WIB", "Besok saya datang pukul 7 WIB") is None
    assert _verify_chunk_guard("tunggu 10mnt ya", "Tunggu 10 menit ya") is None
    assert _verify_chunk_guard("ketemu jam 7mlm", "Ketemu jam 7 malam") is None
    assert _verify_chunk_guard("jln tol macet 5km", "Jalan tol macet 5 km") is None
    assert _verify_chunk_guard("kmrn tdr 4jam", "Kemarin tidur 4 jam") is None
    assert _verify_chunk_guard("ada 3org d rmh", "Ada 3 orang di rumah") is None
    assert _verify_chunk_guard("udh tf 150rb", "Sudah transfer Rp 150rb") is None
    # Round 4 guard precision cases
    assert _verify_chunk_guard("kode 123jkt blm bs dipake", "Kode 123jakarta belum dapat digunakan") is not None
    assert _verify_chunk_guard("ke gate 12aB ya", "Ke gate 12AB ya") is not None
    assert _verify_chunk_guard("ketemu 7 malam WIB ya", "ketemu 7 pagi WITA ya") is not None
    assert _verify_chunk_guard("lari 5 km ya", "lari 5 meter ya") is not None
    assert _verify_chunk_guard("rumah 12 km", "rumah 12 kamar") is None
    assert _verify_chunk_guard("tunggu 2 jam 5 menit", "tunggu 5 detik") is not None
    assert _verify_chunk_guard("kode HEMAT2 ya", "kode HEMAT ya") is not None
    assert _verify_chunk_guard("kode Ab2 ya", "kode Ab ya") is not None
    assert _verify_chunk_guard("kode 081234567890jkt blm bs dipake", "Kode 081234567890Jakarta belum dapat digunakan") is not None
    assert _verify_chunk_guard("sama temen2ku", "sama teman-temanku") is None
    assert _verify_chunk_guard("Sama2 kak", "Sama-sama kak") is None
    assert _verify_chunk_guard("Hati2 di jalan", "Hati-hati di jalan") is None
    assert _verify_chunk_guard("tgl 5 jam 7 pagi", "tanggal 15 jam 7 pagi") is not None
    assert _verify_chunk_guard("no 15 jam 10 WIB", "Nomor 15 pukul 10 WIB") is None
    assert _verify_chunk_guard("rumah 5 km dan 5 km", "rumah 5 kamar dan 5 meter") is not None
    assert _verify_chunk_guard("rumah 5 km dan 5 km", "rumah 5 kamar dan 5 kamar") is None
    assert _verify_chunk_guard("ke rm 12 ya", "ke rumah makan 12 ya") is None
    assert _verify_chunk_guard("harga RM 12 ya", "harga Rp 12 ya") is not None

    from verify_onnx_eval import _summarize_latencies

    assert _summarize_latencies([]) == {"n_calls": 0, "p50_ms": None, "mean_ms": None, "p95_ms": None}


# --- End-to-end ONNX & PyTorch inference regression tests ---

@pytest.mark.skipif(not _has_onnx(FLAGSHIP_DIR), reason="Flagship int8 ONNX weights not present")
def test_flagship_normalizer_dual_mode_and_adversarial_guards():
    norm = IndonesianNormalizer(FLAGSHIP_DIR, num_threads=4)
    assert norm.backend == "onnx"
    assert norm.is_byte_tokenizer is False

    # Fresh non-eval dual-mode sentence
    msg = "bsk sy ga bs mampir k toko krn msh nunggu teknisi internet d rumah"
    out_n = norm.normalize(msg, mode="norm")
    out_f = norm.normalize(msg, mode="formal")
    assert "besok" in out_n.lower() and "tidak bisa" in out_n.lower()
    assert "saya" in out_f.lower() and "karena" in out_f.lower()

    # Council C1: 100x payment corruption must NEVER happen (guard preserves exact amount)
    pay = "totalnya Rp 100000000000, bukan Rp 10000000000 ya kak."
    for m in ("norm", "formal"):
        p_out = norm.normalize(pay, mode=m)
        assert "Rp 100000000000" in p_out and "Rp 10000000000" in p_out

    # Council C1: distinct full-width Unicode URLs must stay distinct
    url_msg = "cek link https://example.id/Ａ?x=① sama https://example.id/A?x=1 ya kak"
    u_out = norm.normalize(url_msg, mode="formal")
    assert "https://example.id/Ａ?x=①" in u_out and "https://example.id/A?x=1" in u_out

    # Council C2: 2,682-char long message preserves final warning & ID
    long_msg = ("bsk sy mau kirim paket ke kantor pusat ya kak, tolong dicek dulu. " * 35) + "JANGAN TRANSFER. Nomor terakhir AB-729106."
    l_out = norm.normalize(long_msg, mode="norm")
    assert "JANGAN TRANSFER." in l_out and "AB-729106." in l_out

    # Council H2: ALL-CAPS Indonesian normalizes cleanly
    caps_out = norm.normalize("BSK GW GA BS DTG KRN LG SAKIT", mode="norm")
    assert "besok" in caps_out.lower() and "tidak bisa" in caps_out.lower()

    # Council H3/M3: emojis, Arabic, NFKC symbols, literal </s>, USD, emails preserved verbatim
    assert "🚗💨" in norm.normalize("otw 🚗💨 bntr lg nyampe 🙏", mode="norm")
    assert "🙏" in norm.normalize("otw 🚗💨 bntr lg nyampe 🙏", mode="norm")
    assert norm.normalize("السلام عليكم", mode="norm") == "السلام عليكم"
    assert "45 m²" in norm.normalize("luas ruangan 45 m² diskon ½ Foo™", mode="norm")
    assert "<s>50rb</s>" in norm.normalize("harga <s>50rb</s> jd 40rb aja kak", mode="norm")
    assert "$180.49" in norm.normalize("tagihan $180.49 udah lunas jam 15:07", mode="formal")
    assert "msqty.ddwo20@example.com" in norm.normalize("kirim k msqty.ddwo20@example.com ya", mode="formal")

    # Council H6/H4: indented code, multi-space literals, SQL, CLI pass through verbatim
    code_block = "if x:\n    y = 'A  B'\nelse:\n    y = 'C  D'"
    assert norm.normalize(code_block, mode="norm") == code_block
    assert norm.normalize("brew install ffmpeg jq", mode="formal") == "brew install ffmpeg jq"
    assert norm.normalize("INSERT INTO logs (level, msg) VALUES ('info', 'ok');", mode="norm") == "INSERT INTO logs (level, msg) VALUES ('info', 'ok');"

    # Numbered lists keep line breaks & never leak STIF placeholders
    lst = "1. bsk kirim barang\n2. cek resi SPXID9041827\n3. konfirmasi k sy"
    lst_out = norm.normalize(lst, mode="norm")
    assert lst_out.count("\n") == 2 and "xxxnumberxxx" not in lst_out.lower()

    # Guard on_guard_failure='raise' works explicitly
    strict = IndonesianNormalizer(FLAGSHIP_DIR, num_threads=4, on_guard_failure="raise")
    with pytest.raises(NormalizationGuardError):
        strict.normalize(" ".join(["bsk"] * 16), mode="norm")

    # Round 2 adversarial regressions: signed debits, yen, dates, glued units, non-bypassed chat, HTML/SQL/CLI, accents, types
    assert "-Rp 20.000" in strict.normalize("totalnya -Rp 20.000 ya kak", mode="formal")
    assert "\u2212Rp 20.000" in strict.normalize("totalnya \u2212Rp 20.000 ya kak", mode="formal")
    yen_out = strict.normalize("tlg catat nominal ¥1200 bkn €1200", mode="norm")
    assert "¥1200" in yen_out and "€1200" in yen_out
    assert "1 Mar 2027" in norm.normalize("jadwal tgl 1 Mei 2027, bkn 1 Mar 2027", mode="formal")
    assert "10 menit" in norm.normalize("tunggu 10mnt ya gw lg d jln", mode="norm").lower()
    assert "rumah" in norm.normalize("cat tembok rmh gw blm kering jd blm bs pindahan", mode="norm").lower()
    assert "tidak punya" in norm.normalize("bs order by wa ga kak? sy ga pny aplikasinya", mode="norm").lower()
    assert norm.normalize("SELECT 'sy ga bs dtg';", mode="formal") == "SELECT 'sy ga bs dtg';"
    assert norm.normalize("SHOW TABLES;", mode="formal") == "SHOW TABLES;"
    assert norm.normalize("psql -U admin -d toko", mode="formal") == "psql -U admin -d toko"
    assert norm.normalize('<div class="card">Halo</div>', mode="formal") == '<div class="card">Halo</div>'
    assert "HEMATBGT" in norm.normalize("PAKAI KODE VOUCHER HEMATBGT YA KAK BIAR DAPAT DISKON", mode="norm")
    assert "HEMATBGT" in strict.normalize("PAKE VOUCHER HEMATBGT YA KAK", mode="formal")
    assert "AB 4321 KL" in norm.normalize("stnk motor AB 4321 KL udh mati pajaknya", mode="formal")
    assert ".." not in norm.normalize("KIRIM KE JALAN DR. SUTOMO NOMOR 13A YA", mode="norm")
    assert "INV-ABCD-123" in norm.normalize("TOLONG CEK PESANAN INV-ABCD-123 KRN BLM SAMPE", mode="norm")
    assert strict.normalize("SELECT 'bsk sy ga bs dtg'", mode="formal") == "SELECT 'bsk sy ga bs dtg'"
    fenced = "```python\nmsg = 'bsk sy ga bs dtg'\n```"
    assert strict.normalize(fenced, mode="formal") == fenced
    assert norm.normalize("print('halo dunia')", mode="formal") == "print('halo dunia')"
    assert norm.normalize("console.log('sy ga bs dtg')", mode="formal") == "console.log('sy ga bs dtg')"
    assert norm.normalize("TRUNCATE TABLE logs;", mode="formal") == "TRUNCATE TABLE logs;"
    assert norm.normalize("> bsk sy ga bs dtg", mode="norm").startswith("> ")
    acc_out = norm.normalize("alamat: São Paulo, bkn Łódź ya", mode="norm")
    assert "São" in acc_out and "Łódź" in acc_out

    # Round 4–6 public-API regressions: introducer-precedence codes/plates, digit-leading/mixed-case
    # codes, CommonMark 0–3 space fences, SQL functions, and marketplace chat non-bypass
    assert "123jkt" in strict.normalize("kode 123jkt blm bs dipake", mode="formal")
    assert "081234567890jkt" in strict.normalize("kode 081234567890jkt blm bs dipake", mode="formal")
    assert "081234567890jkt" in strict.normalize("cek 081234567890jkt blm bs dipake", mode="formal")
    assert "12aB" in norm.normalize("ke gate 12aB ya", mode="formal")
    with pytest.raises(NormalizationGuardError):
        strict.normalize("ke gate 12aB ya", mode="formal")
    assert "ONGKIR" in strict.normalize("PAKE VOUCHER ONGKIR YA KAK", mode="formal")
    assert "ONGKIR" in strict.normalize("PAKE KODE VOUCHER ONGKIR YA KAK", mode="formal")
    assert "BSK" in strict.normalize("PAKE KODE VOUCHER BSK YA KAK", mode="formal")
    assert "BSK" in strict.normalize("PAKE KODE VOUCHER BSK YA KAK", mode="norm")
    assert "Hemat2" in strict.normalize("kode voucher Hemat2 blm bs dipake", mode="formal")
    assert "Hemat2" in strict.normalize("kode voucher Hemat2 blm bs dipake", mode="norm")
    assert "AB 4321 KL" in strict.normalize("CEK PLAT AB 4321 KL YA KAK", mode="formal")
    assert "AB 4321 HR" in strict.normalize("CEK PLAT AB 4321 HR YA KAK", mode="formal")
    assert "AB 4321 HR" in strict.normalize("CEK PLAT AB 4321 HR YA KAK", mode="norm")
    assert "AB 4321 KL" in strict.normalize("MOBIL PLAT AB 4321 KL WARNA ITEM PUNYA SIAPA", mode="formal")
    assert "D 1 A" in strict.normalize("PLAT NOMOR D 1 A", mode="formal")
    assert "NOMOR" not in strict.normalize("PLAT NOMOR D 1 A", mode="formal")
    assert "SUDAH" not in strict.normalize("KODE VOUCHER SUDAH TIDAK BERLAKU", mode="formal")
    assert "tidak" in strict.normalize("KODE VOUCHER GA BISA DIPAKE KAK", mode="formal").lower()
    assert "budi@example.com" in strict.normalize("kode budi@example.com blm bs dipake", mode="formal")
    assert "2 tahun" in strict.normalize("STNK GW 2 THN MATI PAJAKNYA", mode="formal").lower()
    assert "sama-sama" in strict.normalize("Sama2 kak", mode="norm").lower()
    assert "hati-hati" in strict.normalize("Hati2 di jalan ya kak", mode="norm").lower()
    assert "15" in strict.normalize("no 15 jam 10 WIB ya kak", mode="formal")
    assert "HEMATBGT" in strict.normalize("kodenya HEMATBGT ya kak", mode="formal")
    assert "SERBUHEMAT" in strict.normalize("kupon diskonnya SERBUHEMAT kak", mode="formal")
    assert "RUMAHKITA" in strict.normalize("pswd wifinya RUMAHKITA ya", mode="formal")
    assert "2 hari" in strict.normalize("GW 2 HR GA MASUK KERJA", mode="formal").lower()
    assert "promo" in strict.normalize("PROMO MURAH BGT", mode="formal").lower()
    assert "MURAH" not in strict.normalize("PROMO MURAH BGT", mode="formal")
    assert strict.normalize("SELECT upper('bsk sy ga bs dtg')", mode="formal") == "SELECT upper('bsk sy ga bs dtg')"
    nested_fence = "````md\n```python\nbsk sy ga bs\n```\n````\nbsk sy ga bs"
    nested_out = strict.normalize(nested_fence, mode="formal")
    assert "````md\n```python\nbsk sy ga bs\n```\n````\n" in nested_out
    assert "besok saya tidak" in nested_out.splitlines()[-1].lower()
    indented_fence = "```python\n    ```\nbsk sy ga bs dtg\n```\nbsk sy ga bs dtg"
    indented_out = strict.normalize(indented_fence, mode="formal").splitlines()
    assert indented_out[2] == "bsk sy ga bs dtg" and "besok saya tidak" in indented_out[4].lower()
    inline_bt = strict.normalize("```haha```\nbsk sy ga bs dtg", mode="formal")
    assert "besok saya tidak" in inline_bt.splitlines()[-1].lower()
    assert "bagaimana" in strict.normalize("return brg-nya gmn kak, sy udh trf ongkirnya", mode="formal").lower()
    assert "saja" in strict.normalize("return brg/refund aja kak, brgnya rusak", mode="formal").lower()
    assert "saja" in strict.normalize("select 2 warna aja ya kak", mode="formal").lower()
    assert "saya" in strict.normalize("show status pesanan sy dong kak", mode="formal").lower()
    assert "besok" in strict.normalize("class yoga: bsk jam 7 ya", mode="formal").lower()
    assert strict.normalize("cargo update resinya dong kak", mode="formal") != "cargo update resinya dong kak"
    with pytest.raises(TypeError):
        norm.normalize(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        norm.normalize_batch("abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        norm.normalize_batch(None)  # type: ignore[arg-type]


@pytest.mark.skipif(not (_has_onnx(FLAGSHIP_DIR) and _has_pt(FLAGSHIP_PT_DIR)), reason="Flagship ONNX/PT weights not present")
def test_scalar_and_batch_blank_parity_onnx_and_torch():
    onnx_n = IndonesianNormalizer(FLAGSHIP_DIR, num_threads=4)
    pt_n = IndonesianNormalizer(FLAGSHIP_PT_DIR, backend="torch", device="cpu")
    cr_text = "bsk sy ga bs dtg.\rTolong simpan catatannya."
    inputs = ["", "bsk gw ga bs dtg", "   ", cr_text]
    b_onnx = onnx_n.normalize_batch(inputs, mode="norm")
    b_pt = pt_n.normalize_batch(inputs, mode="norm")
    assert b_onnx[0] == "" and b_onnx[2] == ""
    assert b_pt[0] == "" and b_pt[2] == ""
    assert "besok" in b_onnx[1].lower() and "besok" in b_pt[1].lower()
    assert b_pt[3] == pt_n.normalize(cr_text, mode="norm") and "\r" in b_pt[3]


@pytest.mark.skipif(not _has_onnx(BYT5_DIR), reason="v02-byt5-small int8 ONNX weights not present")
def test_byt5_teacher_normalizer():
    norm = IndonesianNormalizer(BYT5_DIR)
    assert norm.backend == "onnx"
    assert norm.is_byte_tokenizer is True
    out_n = norm.normalize("bsk sy ga bs mampir k toko krn hujan", mode="norm")
    assert "besok" in out_n.lower() and "tidak bisa" in out_n.lower()


@pytest.mark.skipif(not _has_onnx(EDGE_MODEL_DIR), reason="v03-mbart-bbpe-8e3d int8 ONNX weights not present")
def test_edge_mbart_normalizer():
    norm = IndonesianNormalizer(EDGE_MODEL_DIR, num_threads=4)
    assert norm.backend == "onnx"
    assert norm.is_byte_tokenizer is False
    out_n = norm.normalize("bsk sy ga bs mampir k toko krn hujan", mode="norm")
    assert "besok" in out_n.lower() and "tidak bisa" in out_n.lower()

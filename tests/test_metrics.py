from metrics import (
    compute_chrf,
    compute_disambiguation_accuracy,
    compute_english_preservation,
    compute_entity_preservation,
    compute_false_edit_rate,
    extract_entities,
    paired_bootstrap_ci,
)


def test_entity_extraction_and_preservation():
    src = "Total Rp 150.000 transfer ke 0812-3456-7890 jam 14.30 ya, cek https://example.com/inv/9921 resi SPXID12345 @budi_s"
    ents = extract_entities(src)
    kinds = {k for k, _, _ in ents}
    assert {"url", "handle", "order_id", "phone", "price", "time"} <= kinds

    # Reduplication '2' attached to letters must NOT be treated as numeric entity
    assert extract_entities("org2 d kantor pada hati2 ya") == []
    # Plain Indonesian phrases like "no resi" or "jnt sediain" must NOT be classified as order IDs
    assert extract_entities("no resi blm dikirim, jnt sediain layanan cepat") == []

    # Exact preservation
    res_ok = compute_entity_preservation([src], [src])
    assert res_ok["entity_preservation_pct"] == 100.0
    assert res_ok["entity_preservation_verbatim_pct"] == 100.0
    assert res_ok["unexpected_entities_added"] == 0

    # Altered price fails
    pred_bad = src.replace("150.000", "15.000")
    res_bad = compute_entity_preservation([src], [pred_bad])
    assert res_bad["entity_preservation_pct"] < 100.0


def test_entity_metric_closes_council_loopholes():
    # Substring price loophole: Rp 150 -> Rp 1500 MUST FAIL
    assert compute_entity_preservation(["total Rp 150 kak"], ["total Rp 1500 kak"], [["Rp 150"]])["entities_preserved"] == 0
    # Multi-word address fallback loophole: Jl. Melati No. 42 -> 42 MUST FAIL
    assert compute_entity_preservation(["Jl. Melati No. 42"], ["42"], [["Jl. Melati No. 42"]])["entities_preserved"] == 0
    # Timezone loophole: jam 7 WITA -> 17 WIB MUST FAIL
    assert compute_entity_preservation(["jam 7 WITA"], ["17 WIB"], [["jam 7 WITA"]])["entities_preserved"] == 0
    # Currency swap loophole: $180.49 -> Rp180.49 MUST FAIL
    assert compute_entity_preservation(["harga $180.49"], ["harga Rp180.49"], [["$180.49"]])["entities_preserved"] == 0
    # Time separator corruption: 15:07 -> 15.00:07 MUST FAIL
    assert compute_entity_preservation(["jam 15:07"], ["jam 15.00:07"], [["15:07"]])["entities_preserved"] == 0
    # URL full-width Unicode collapse MUST FAIL
    u_src = "https://example.id/Ａ?x=①"
    u_pred = "https://example.id/A?x=1"
    assert compute_entity_preservation([u_src], [u_pred], [[u_src]])["entities_preserved"] == 0
    # Multiplicity: two distinct occurrences of Rp 50.000 collapsed to one MUST FAIL
    m_res = compute_entity_preservation(
        ["bayar Rp 50.000 dan Rp 50.000"], ["bayar Rp 50.000 saja"], [["Rp 50.000", "Rp 50.000"]]
    )
    assert m_res["entities_preserved"] == 1 and m_res["entities_total"] == 2
    # Unexpected entity insertion tracked
    add_res = compute_entity_preservation(["halo kak"], ["halo kak Rp 999.000"])
    assert add_res["unexpected_entities_added"] == 1

    # Round 2 boundary & signed-currency loopholes (Astra & Fable)
    assert compute_entity_preservation(["harga Rp 150 ya"], ["harga Rp 150.000 ya"], [["Rp 150"]])["entities_preserved"] == 0
    assert compute_entity_preservation(["harga Rp 150 ya"], ["harga Rp 150 ribu ya"], [["Rp 150"]])["entities_preserved"] == 0
    assert compute_entity_preservation(["jam 7 ya"], ["jam 7.30 ya"], [["jam 7"]])["entities_preserved"] == 0
    assert compute_entity_preservation(["cek https://example.com/a ya"], ["cek https://example.com/a/b ya"], [["https://example.com/a"]])["entities_preserved"] == 0
    assert compute_entity_preservation(["dm @budi ya"], ["dm @budi.santoso ya"], [["@budi"]])["entities_preserved"] == 0
    dup_name = compute_entity_preservation(["kirim k Raka Pratama ya"], ["Kirim ke Raka Pratama Raka Pratama ya"], [["Raka Pratama"]])
    assert dup_name["unexpected_entities_added"] == 1

    # Signed prices, foreign currencies, Rp 62... not phone, dates, units, room codes, time-of-day, order_id case
    assert extract_entities("totalnya -Rp 20.000 ya")[0] == ("price", "-Rp 20.000", "-rp20.000")
    assert extract_entities("totalnya \u2212Rp 20.000 ya")[0] == ("price", "\u2212Rp 20.000", "-rp20.000")
    assert extract_entities("tagihan Rp 62000000000 ya")[0][0] == "price"
    assert extract_entities("nominal ¥1200")[0] == ("price", "¥1200", "¥1200")
    assert compute_entity_preservation(["jadwal tgl 1 Mei 2027, bkn 1 Mar 2027"], ["Jadwal tanggal 1 Mei 2027, bukan 1 Mei 2027"])["entities_preserved"] == 1
    assert compute_entity_preservation(["tunggu 10mnt ya"], ["Tunggu 10 menit ya"])["unexpected_entities_added"] == 0
    assert compute_entity_preservation(["cicilan 3bln lg"], ["Cicilan 3 bulan lagi"])["unexpected_entities_added"] == 0
    assert compute_entity_preservation(["ketemu jam 7mlm"], ["Ketemu jam 7 malam"])["unexpected_entities_added"] == 0
    assert compute_entity_preservation(["kmr 12A"], ["kamar 12B"])["entities_preserved"] == 0
    assert compute_entity_preservation(["suhu -5"], ["suhu 5"])["entities_preserved"] == 0
    assert compute_entity_preservation(["bayar 2 juta"], ["bayar 2 ribu"])["entities_preserved"] == 0
    assert compute_entity_preservation(["jam 7 pagi"], ["jam 7 malam"])["entities_preserved"] == 0
    assert compute_entity_preservation(["resi JNE90817263"], ["resi jne90817263"])["entities_preserved"] == 0

    # Round 3 regressions: combined tod+tz, glued tz, suffix currencies, universal alnum codes, explicit sign/URL/email/order_id
    assert compute_entity_preservation(["jam 19.00 malam WITA"], ["Pukul 19.00 malam WIB"], [["jam 19.00 malam WITA"]])["entities_preserved"] == 0
    assert compute_entity_preservation(["bayar Rp 150 ya"], ["bayar -Rp 150 ya"], [["Rp 150"]])["entities_preserved"] == 0
    assert compute_entity_preservation(["cek https://contoh.id ya"], ["cek https://contoh.id.palsu.id ya"], [["https://contoh.id"]])["entities_preserved"] == 0
    assert compute_entity_preservation(["cek https://example.com/a ya"], ["cek https://example.com/a?x=1 ya"], [["https://example.com/a"]])["entities_preserved"] == 0
    assert compute_entity_preservation(["resi JNE90817263"], ["resi jne90817263"], [["JNE90817263"]])["entities_preserved"] == 0
    assert compute_entity_preservation(["email a@b.com"], ["email xa@b.com"], [["a@b.com"]])["entities_preserved"] == 0
    assert compute_entity_preservation(["email a@b.com"], ["email a@b.com.org"], [["a@b.com"]])["entities_preserved"] == 0
    assert compute_entity_preservation(["total 100 USD ya"], ["total 100 EUR ya"])["entities_preserved"] == 0
    assert compute_entity_preservation(["minum 2 mg per hari"], ["minum 2 g per hari"])["entities_preserved"] == 0
    assert compute_entity_preservation(["resi JP1234567890 blm nyampe"], ["Resi JP1234567809 belum sampai"])["entities_preserved"] == 0
    assert compute_entity_preservation(["kode voucher HEMAT50"], ["Kode voucher HEMAT5"])["entities_preserved"] == 0
    assert compute_entity_preservation(["kursi A12 gate B7"], ["Kursi A21 gate B1"])["entities_preserved"] == 0
    assert compute_entity_preservation(["jln tol macet 5km"], ["Jalan tol macet 5 km"])["unexpected_entities_added"] == 0
    assert compute_entity_preservation(["kmrn tdr 4jam"], ["Kemarin tidur 4 jam"])["unexpected_entities_added"] == 0
    assert compute_entity_preservation(["ada 3org d rmh"], ["Ada 3 orang di rumah"])["unexpected_entities_added"] == 0
    assert compute_entity_preservation(["udh tf 150rb k rek"], ["Sudah transfer Rp 150rb ke rekening"])["unexpected_entities_added"] == 0


def test_false_edit_rate_exact_whitespace():
    clean = [
        "Besok saya tidak bisa datang karena sedang sangat sibuk.",
        "Please send the updated invoice before 5 PM.",
        "if x:\n    y = 'A  B'",
    ]
    r0 = compute_false_edit_rate(clean, clean)
    assert r0["false_edit_sentence_pct"] == 0.0
    assert r0["false_edit_word_pct"] == 0.0

    # Collapsing internal multi-spaces or flattening newlines MUST count as a false edit
    r_ws = compute_false_edit_rate(["if x:\n    y = 'A  B'"], ["if x: y = 'A B'"])
    assert r_ws["false_edit_sentence_pct"] == 100.0

    edited = [clean[0], "Tolong kirim invoice terbaru sebelum jam 5 sore.", clean[2]]
    r1 = compute_false_edit_rate(clean, edited)
    assert r1["edited_sentences"] == 1


def test_disambiguation_source_aware_and_bootstrap():
    # Unchanged copy where expected word already appears elsewhere in source MUST NOT pass
    src = "kosan ini punya 12 km dgn kamar mandi dalam semua"
    unchanged = compute_disambiguation_accuracy(
        [src], expected_terms=[["kamar"]], forbidden_terms=[["kilometer"]], sources=[src], shorthands=["km"]
    )
    assert unchanged["correct"] == 0

    resolved = compute_disambiguation_accuracy(
        ["Kosan ini punya 12 kamar dengan kamar mandi dalam semua"],
        expected_terms=[["kamar"]],
        forbidden_terms=[["kilometer"]],
        sources=[src],
        shorthands=["km"],
    )
    assert resolved["correct"] == 1

    # Valid dotted title preservation (`dr.` -> `dr.`) MUST pass (blind_amb_034 gold self-check)
    dr_src = "antrean poli gigi dr. ratna hari ini penuh sampai sore"
    dr_ok = compute_disambiguation_accuracy(
        ["Antrean poli gigi dr. Ratna hari ini penuh sampai sore"],
        expected_terms=[["dr.", "dokter"]],
        forbidden_terms=[["dari", "daripada"]],
        sources=[dr_src],
        shorthands=["dr"],
    )
    assert dr_ok["correct"] == 1

    eng = compute_english_preservation(
        ["Literally lagi stuck di traffic nih"],
        [["literally", "stuck", "traffic"]],
    )
    assert eng["english_preservation_pct"] == 100.0
    assert compute_chrf(["halo dunia"], ["halo dunia"]) == 100.0

    ci = paired_bootstrap_ci(
        ["besok saya pergi", "terima kasih banyak"],
        ["bsk sy prg", "tks bgt"],
        ["besok saya pergi", "terima kasih banyak"],
        compute_chrf,
        n_boot=200,
    )
    assert ci["delta"] > 0 and ci["ci_low"] > 0


def test_round4_metric_edge_cases():
    # Explicit URL boundaries must reject port, comma-domain, semicolon, query, and `!`/`)` continuations
    for bad_pred in (
        "cek https://e.id:8080/evil ya",
        "cek https://e.id,evil.com ya",
        "cek https://e.id;x ya",
        "cek https://e.id?x=1 ya",
        "cek https://e.id!evil ya",
        "cek https://e.id)evil ya",
        "cek https://e.id!!evil ya",
        "cek https://e.id..evil.com ya",
        "cek https://e.id):8080/evil ya",
        "cek https://e.id?!x=1 ya",
    ):
        r = compute_entity_preservation(["cek https://e.id ya"], [bad_pred], [["https://e.id"]])
        assert r["entities_preserved"] == 0 and r["entities_preserved_verbatim"] == 0
    # Valid trailing punctuation at space/EOL (including doubled/grouped punct) stays preserved
    for ok_pred in ("(https://e.id)", "cek https://e.id! mantap", "cek https://e.id!!!", "cek https://e.id?!", "(https://e.id),", "(https://e.id)."):
        r = compute_entity_preservation(["cek https://e.id ya"], [ok_pred], [["https://e.id"]])
        assert r["entities_preserved"] == 1 and r["entities_preserved_verbatim"] == 1

    # Lowercase `rm` ("rumah makan") is NOT Malaysian Ringgit, while uppercase `RM` IS
    rm_low = compute_entity_preservation(["ke rm 12 ya"], ["ke rumah makan 12 ya"], None)
    assert rm_low["entity_preservation_pct"] == 100.0
    rm_up = compute_entity_preservation(["harga RM 12 ya"], ["harga Rp 12 ya"], None)
    assert rm_up["entities_preserved"] == 0

    # `km -> kamar` is allowed ONLY up to actual `<val> kamar` multiplicity in pred, never `meter` or `kamu`
    km_kamar = compute_entity_preservation(["rumah 12 km"], ["rumah 12 kamar"], None)
    assert km_kamar["entity_preservation_pct"] == 100.0
    km_kamar_dup_bad = compute_entity_preservation(["rumah 5 km dan 5 km"], ["rumah 5 kamar dan 5 meter"], None)
    assert km_kamar_dup_bad["entities_preserved"] == 1
    km_kamar_dup_ok = compute_entity_preservation(["rumah 5 km dan 5 km"], ["rumah 5 kamar dan 5 kamar"], None)
    assert km_kamar_dup_ok["entity_preservation_pct"] == 100.0
    km_kilo = compute_entity_preservation(["jarak 3.4 km"], ["jarak 3.4 kilometer"], None)
    assert km_kilo["entity_preservation_pct"] == 100.0
    km_meter = compute_entity_preservation(["lari 5 km"], ["lari 5 meter"], None)
    assert km_meter["entities_preserved"] == 0
    km_kamu = compute_entity_preservation(["jarak 3.4 km"], ["jarak 3.4 kamu"], None)
    assert km_kamu["entities_preserved"] == 0

    # Digit-leading (incl. phone-prefix), `4G`, uppercase-2 codes, duration, `tgl N jam H TOD`, and Title-Case reduplication
    assert compute_entity_preservation(["kode 123jkt"], ["kode 123jakarta"], None)["entities_preserved"] == 0
    assert compute_entity_preservation(["kode 081234567890jkt"], ["kode 081234567890Jakarta"], None)["entities_preserved"] == 0
    assert compute_entity_preservation(["gate 12aB"], ["gate 12AB"], None)["entities_preserved"] == 0
    assert compute_entity_preservation(["sinyal 4G"], ["sinyal 4g"], None)["entities_preserved"] == 0
    assert compute_entity_preservation(["gula 500g"], ["gula 500 gram"], None)["entity_preservation_pct"] == 100.0
    assert compute_entity_preservation(["kode HEMAT2"], ["kode HEMAT"], None)["entities_preserved"] == 0
    assert compute_entity_preservation(["kode Ab2"], ["kode Ab"], None)["entities_preserved"] == 0
    assert compute_entity_preservation(["tunggu 2 jam 5 menit"], ["tunggu 5 detik"], None)["entities_preserved"] == 0
    assert compute_entity_preservation(["tgl 5 jam 7 pagi"], ["tanggal 15 jam 7 pagi"], None)["entities_preserved"] == 1
    assert compute_entity_preservation(["no 15 jam 10 WIB"], ["Nomor 15 pukul 10 WIB"], None)["entity_preservation_pct"] == 100.0
    assert compute_entity_preservation(["ketemu 7 malam WIB"], ["ketemu 7 pagi WITA"], None)["entities_preserved"] == 0
    assert compute_entity_preservation(["sama temen2ku"], ["sama teman-temanku"], None)["entity_preservation_pct"] == 100.0
    assert compute_entity_preservation(["Sama2 kak"], ["Sama-sama kak"], None)["entity_preservation_pct"] == 100.0
    assert compute_entity_preservation(["Hati2 di jalan"], ["Hati-hati di jalan"], None)["entity_preservation_pct"] == 100.0

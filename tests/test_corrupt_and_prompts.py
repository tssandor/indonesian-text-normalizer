from pathlib import Path
import random
import pytest

from baseline import DeterministicNormalizer, detokenize_moses
from corrupt import EmpiricalCorruptor
from metrics import compute_entity_preservation
from prompts import build_seeds, extract_json_object, validate_triplet

ROOT = Path(__file__).resolve().parent.parent
HAS_INDOCOLLEX = (ROOT / "data" / "indocollex_mappings.json").exists()
HAS_STIF = (ROOT / "data" / "stif_train.jsonl").exists()


@pytest.mark.skipif(not HAS_INDOCOLLEX, reason="MIT IndoCollex seed not pulled; run uv run python pull_seeds.py")
def test_corruptor_preserves_entities():
    corruptor = EmpiricalCorruptor.from_indocollex()
    rng = random.Random(42)
    clean = "Besok saya tidak bisa datang karena sedang transfer Rp 150.000 ke 0812-3456-7890 jam 14.30 melalui https://toko.id/bayar."
    for mode in ("norm", "formal"):
        messy = corruptor.corrupt(clean, mode=mode, rng=rng, intensity=0.85)
        assert messy != clean
        ef = compute_entity_preservation([clean], [messy])
        assert ef["entity_preservation_pct"] == 100.0, f"Entity lost in {mode}: {messy}"


@pytest.mark.skipif(not HAS_INDOCOLLEX, reason="MIT IndoCollex seed not pulled; run uv run python pull_seeds.py")
def test_corruptor_norm_does_not_shift_register():
    corruptor = EmpiricalCorruptor.from_indocollex()
    rng = random.Random(7)
    clean = "Saya sedang sangat sibuk bersama orang-orang di kantor."
    for _ in range(15):
        messy = corruptor.corrupt(clean, mode="norm", rng=rng, intensity=0.85)
        toks = set(messy.lower().split())
        # Should never turn 'saya' -> 'gw' or 'sangat' -> 'bgt' when supervising <norm>
        assert "gw" not in toks and "gue" not in toks and "bgt" not in toks


@pytest.mark.skipif(not (HAS_INDOCOLLEX and HAS_STIF), reason="MIT seeds not pulled; run uv run python pull_seeds.py")
def test_baseline_runs_cleanly():
    norm = DeterministicNormalizer.from_mit_seeds()
    out_n = norm.normalize("bsk gw ga bs dtg krn lg sibuk bgt sm kerjaan, maaf yaa", mode="norm")
    out_f = norm.normalize("bsk gw ga bs dtg krn lg sibuk bgt sm kerjaan, maaf yaa", mode="formal")
    assert "besok" in out_n.lower()
    assert "gue" in out_n.lower()
    assert "saya" in out_f.lower()
    assert detokenize_moses("tidak bisa - bisa .") == "tidak bisa-bisa."


def test_prompt_seeds_and_validator():
    seeds = build_seeds(count=40, seed=123)
    assert len(seeds) == 40
    slices = {s.slice_type for s in seeds}
    assert {"ambiguous", "jaksel", "entity_heavy"} <= slices

    raw = '```json\n{"triplets": [{"norm": "Besok saya transfer Rp 50.000 jam 10.00 ya pak", "formal": "Besok saya transfer Rp 50.000 pukul 10.00 ya, Pak", "messy": "bsk sy tr Rp 50.000 jam 10.00 ya pak"}]}\n```'
    obj = extract_json_object(raw)
    assert obj is not None and len(obj["triplets"]) == 1
    ok, reason = validate_triplet(obj["triplets"][0], "entity_heavy")
    assert ok, reason

    bad = {"messy": "bsk sy tr Rp 50.000 jam 10.00 ya pak", "norm": "Besok saya transfer Rp 500.000 jam 10.00 ya pak", "formal": "Besok saya transfer Rp 50.000 pukul 10.00 ya, Pak"}
    ok2, reason2 = validate_triplet(bad, "entity_heavy")
    assert not ok2 and reason2 == "entity_drift_norm"

    bad_unexp = {"messy": "bsk sy ga bs dtg krn lg ujan", "norm": "Besok saya gak bisa datang karena lg hujan", "formal": "Besok saya tidak dapat datang karena sedang hujan"}
    ok3, reason3 = validate_triplet(bad_unexp, "casual")
    assert not ok3 and reason3 == "unexpanded_in_norm"

    bad_slang = {"messy": "bsk gw ga bs dtg krn sibuk bgt wkwk", "norm": "Besok gue tidak bisa datang karena sibuk banget wkwk", "formal": "Besok saya tidak bisa datang karena sibuk banget wkwk"}
    ok4, reason4 = validate_triplet(bad_slang, "casual")
    assert not ok4 and reason4 == "slang_in_formal"

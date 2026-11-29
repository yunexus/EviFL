"""Tests of blind_count.py: blinded counts are correct, false reports are caught by the traps, the addition-chain multiplication is correct, and re-randomized ciphertexts cannot be linked.

Run: python -m pytest tests/test_blind_count.py -v (requires openfhe; building the CKKS context takes a few seconds)
"""
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from he import blind_count as bc  # noqa: E402
from he.circuit import HEContext, deploy_params  # noqa: E402


@pytest.fixture(scope="module")
def he():
    """Context of the hospital (deployment parameters: depth 4 + noise flooding). TPA-side functions always use he.public() (no secret key); only decryption uses he."""
    return HEContext(**deploy_params())


@pytest.fixture(scope="module")
def pool(he):
    from he.blind import make_trap_pool
    return make_trap_pool(he.public(), 4, seed=0)          # one trap template for each of the 4 combinations of missing modalities (about 6 s each)


def packed_patient(he, d_pre, d_post, stats=(0.08, 0.012, 0.001, 0.0006)):
    """Simulated packed ciphertext of one patient: slots 0..3 hold its statistics, slots 4 and 5 hold d x PACK_SCALE (packed as in the scoring circuit)."""
    from he.circuit import PACK_SCALE
    v = [0.0] * (he.ring_dim // 2)
    v[:4] = stats
    v[4], v[5] = d_pre * PACK_SCALE["d_pre"], d_post * PACK_SCALE["d_post"]
    return he.cc.Encrypt(he.keys.publicKey, he.cc.MakeCKKSPackedPlaintext(v))


PATIENTS = [(624.0, 1200.0), (850.0, 0.0), (0.0, 0.0), (3000.0, 2500.0), (700.0, 0.0)]   # number of zeros = 4


def run(he, pool, rng, cheat=None, n_traps=6):
    cts = [packed_patient(he, a, b) for a, b in PATIENTS]
    blinded = bc.csp_blind_shuffle(he.public(), cts, rng)
    mixed, traps = bc.tpa_mix_traps(he.public(), blinded, n_traps, rng, pool)
    return bc.tpa_check_and_count(bc.hospital_decrypt(he, mixed, cheat), traps)


def test_int_mult_matches_scalar_multiplication(he):
    ct = packed_patient(he, 3.5, 0.0)
    for a in (1, 2, 7, 1000):
        pt = he.cc.Decrypt(bc.int_mult(he.cc, ct, a), he.keys.secretKey)
        pt.SetLength(6)
        assert pt.GetRealPackedValue()[4] == pytest.approx(3.5e-4 * a, rel=1e-6)


def test_honest_count_is_correct(he, pool):
    ok, zeros, n = run(he, pool, random.Random(0))
    assert ok and n == len(PATIENTS) and zeros == 4
    assert bc.completeness_from_count(zeros, n) == pytest.approx((3 * 5 - 4) / 15)


def test_hiding_missing_modality_is_caught(he, pool):
    """The hospital reports every 0 as non-zero (hiding missing sequences) -> the zeros in the traps are reported as non-zero as well -> caught."""
    def lie(vals):
        return [tuple(x if abs(x) >= bc.D_EPS_BLIND else 7.0 for x in pair) for pair in vals]
    caught = sum(not run(he, pool, random.Random(s), cheat=lie)[0] for s in range(5))
    assert caught == 5


def test_blinded_values_hide_magnitude_and_cover_other_slots(he):
    """After blinding: non-zero d are scaled randomly (no longer equal to the original values), slots 0..3 are covered by large random numbers."""
    rng = random.Random(1)
    ct = packed_patient(he, 624.0, 0.0)
    out = bc.csp_blind_shuffle(he.public(), [ct], rng)[0]
    pt = he.cc.Decrypt(out, he.keys.secretKey)
    pt.SetLength(6)
    v = pt.GetRealPackedValue()
    a = v[4] / 624e-4                                                # blinding = multiplication by a random integer in 1..1000 (d already multiplied by 1e-4 in the slots)
    assert 1 <= round(a) <= bc.A_MAX and abs(a - round(a)) < 1e-4
    assert abs(v[5]) < bc.D_EPS_BLIND                                # 0 stays 0
    assert max(abs(x) for x in v[:4]) > 1e3                          # the original statistics are all below 1 and covered by random numbers of magnitude 1e6


def test_traps_share_metadata_with_real_patient_ciphertexts(he, pool):
    """Traps and real patient ciphertexts (both through the scoring circuit) agree in level and scaling factor, so the hospital cannot tell them apart from metadata."""
    from he.blind import same_metadata
    from he.circuit import he_block_packed
    from he.blind import fake_slice
    import numpy as np
    real = he_block_packed(he.public(), he.public().encrypt_slice(fake_slice(np.random.default_rng(9))))
    blinded = bc.csp_blind_shuffle(he.public(), [real], random.Random(0))[0]
    mixed, traps = bc.tpa_mix_traps(he.public(), [blinded], 3, random.Random(1), pool)
    assert all(same_metadata(mixed[i], blinded) for i in traps)


def run_tracked(he, pool, rng, cheat=None, n_traps=6):
    cts = [packed_patient(he, a, b) for a, b in PATIENTS]
    mixed, traps, real_pos = bc.tpa_blind_mix_tracked(he.public(), cts, n_traps, rng, pool)
    return bc.tpa_check_and_flags(bc.hospital_decrypt(he, mixed, cheat), traps, real_pos)


def test_tracked_flags_match_each_patient(he, pool):
    """For the TPA re-check: having remembered the positions, the TPA recovers (d_pre is 0, d_post is 0) per patient in the original order."""
    ok, flags = run_tracked(he, pool, random.Random(3))
    assert ok and flags == [(a == 0, b == 0) for a, b in PATIENTS]


def test_tracked_lie_is_caught(he, pool):
    def lie(vals):
        return [tuple(x if abs(x) >= bc.D_EPS_BLIND else 7.0 for x in pair) for pair in vals]
    assert all(run_tracked(he, pool, random.Random(s), cheat=lie) == (False, None) for s in range(3))

"""Tests of he/blind.py: blinded decryption + trap check.

Run: python -m pytest tests/test_blind.py -v (requires openfhe; generating the trap templates and real results takes about 1 minute)
"""
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from he import blind  # noqa: E402
from he.circuit import BLOCK_STATS, HEContext, deploy_params, he_block_packed, pack_scale_vector  # noqa: E402
from he.plain_circuit import plain_block_stats  # noqa: E402


@pytest.fixture(scope="module")
def he():
    """Context of the hospital (deployment parameters: depth 4 + noise flooding). TPA-side functions always use he.public() (no secret key); only decryption uses he."""
    return HEContext(**deploy_params())


@pytest.fixture(scope="module")
def pool(he):
    return blind.make_trap_pool(he.public(), 4, seed=0)


@pytest.fixture(scope="module")
def real(he):
    """Simulated aggregate of 3 blocks of a hospital: 3 fake slices scored separately and summed. Returns (aggregate ciphertext, plaintext aggregate)."""
    rng = np.random.default_rng(7)
    xs = [blind.fake_slice(rng) for _ in range(3)]
    cts = [he_block_packed(he.public(), he.public().encrypt_slice(x)) for x in xs]
    acc = cts[0]
    for c in cts[1:]:
        acc = he.public().cc.EvalAdd(acc, c)
    truth = sum(np.array([plain_block_stats(x)[k] for k in BLOCK_STATS]) for x in xs)
    return acc, truth


def run(he, pool, real, rng, cheat=None, n_traps=4):
    cts, items = blind.prepare(he.public(), [("H", real[0])], pool, n_traps, rng)
    return blind.verify_and_unblind(blind.hospital_decrypt(he, cts, cheat), items), items


def test_honest_decrypt_passes_and_unblinds_correctly(he, pool, real):
    (ok, res), _ = run(he, pool, real, random.Random(0))
    assert ok
    rel = np.abs(res["H"] - real[1]) / np.maximum(np.abs(real[1]), 1e-12)
    assert np.all(rel[:4] < 1e-5)                                   # brightness, contrast, sharpness, noise
    assert np.all(rel[4:] < 1e-5)                                   # modality differences (non-zero)


def test_tampering_a_trap_is_always_caught(he, pool, real):
    rng = random.Random(1)
    cts, items = blind.prepare(he.public(), [("H", real[0])], pool, 4, rng)
    vals = blind.hospital_decrypt(he, cts)
    for i, it in enumerate(items):
        if it.kind == "trap":
            bad = [v.copy() for v in vals]
            bad[i][0] += 1.0                                         # change one slot of one trap only
            assert not blind.verify_and_unblind(bad, items)[0]


def test_traps_have_same_metadata_as_real(he, pool, real):
    cts, items = blind.prepare(he.public(), [("H", real[0])], pool, 4, random.Random(2))
    r = cts[[i for i, it in enumerate(items) if it.kind == "real"][0]]
    assert all(blind.same_metadata(c, r) for c, it in zip(cts, items) if it.kind == "trap")


def test_wrong_evaluation_is_caught_by_traps(he, pool):
    """Simulates "the hospital supplied wrong evaluation keys": the TPA scoring circuit therefore computes wrongly (simulated here by "one rotation fewer"),
    and both the real results and the traps are computed with the wrong circuit; the correct trap values come from the plaintext circuit and do not match the wrong results -> caught."""
    import he.circuit as circ
    orig = circ._rotations

    def broken(h, ct, ks, hoist):
        out = orig(h, ct, ks, hoist)
        if 1 in out:
            out[1] = ct                                              # should have been rotated left by 1, but was not rotated
        return out
    rng = np.random.default_rng(11)
    circ._rotations = broken
    try:
        bad_pool = []
        for i in range(2):
            x = blind.fake_slice(rng)
            bad_pool.append(blind.TrapBase(he_block_packed(he.public(), he.public().encrypt_slice(x)),
                                           np.array([plain_block_stats(x)[k] for k in BLOCK_STATS]) * pack_scale_vector()))
        x = blind.fake_slice(rng)
        bad_real = he_block_packed(he.public(), he.public().encrypt_slice(x))
    finally:
        circ._rotations = orig
    cts, items = blind.prepare(he.public(), [("H", bad_real)], bad_pool, 2, random.Random(3))
    assert not blind.verify_and_unblind(blind.hospital_decrypt(he, cts), items)[0]


def test_each_ciphertext_gets_fresh_blinding(he, pool, real):
    _, items = blind.prepare(he.public(), [("H", real[0]), ("H2", real[0])], pool, 4, random.Random(4))
    assert len({it.a for it in items}) == len(items) or len({tuple(it.r[:3]) for it in items}) == len(items)


# ---------------------------------------------------------------- identical replicas (quality assessment)
def test_copies_honest_decrypt_passes_and_unblinds(he, real):
    cts, items = blind.prepare_copies(he.public(), real[0], 4, random.Random(5), tag="H")
    assert len(cts) == 5 and len({it.a for it in items}) > 1
    ok, res = blind.verify_copies(blind.hospital_decrypt(he, cts), items)
    assert ok and np.allclose(res["H"], real[1], rtol=1e-3, atol=1e-3)


def test_copies_tampering_any_single_copy_is_caught(he, real):
    cts, items = blind.prepare_copies(he.public(), real[0], 4, random.Random(6))
    vals = blind.hospital_decrypt(he, cts)
    for j in range(len(vals)):
        bad = [v.copy() for v in vals]
        bad[j][0] += 50.0
        assert not blind.verify_copies(bad, items)[0]


def test_copies_scaling_all_values_is_caught(he, real):
    """The hospital scales up every decrypted value (it does not know a, r of the replicas and cannot change them consistently) -> replicas inconsistent."""
    cts, items = blind.prepare_copies(he.public(), real[0], 4, random.Random(7))
    vals = blind.hospital_decrypt(he, cts)
    assert not blind.verify_copies([v * 1.5 for v in vals], items)[0]


def test_copies_share_metadata(he, real):
    cts, _ = blind.prepare_copies(he.public(), real[0], 4, random.Random(8))
    assert all(blind.same_metadata(c, cts[0]) for c in cts)

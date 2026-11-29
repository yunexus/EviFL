"""Tests of crypto/pdp_ext.py and audit/enroll_check.py. Run: python -m pytest tests/test_pdp_ext.py -v"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from crypto import pdp, pdp_ext  # noqa: E402

BLOCK_BYTES = 2048
N = 24
BATCH_ROOT = b"\x11" * 32
MODEL_A, MODEL_B = b"\xaa" * 32, b"\xbb" * 32


@pytest.fixture(scope="module")
def pp():
    return pdp.setup(BLOCK_BYTES)


@pytest.fixture(scope="module")
def tpa():
    return pdp.keygen()


class Hosp:
    def __init__(self, pp, name, seed):
        rnd = np.random.default_rng(seed)
        self.name, self.fid, self.kp = name, name.encode(), pdp.keygen()
        self.blocks = {i: rnd.integers(0, 256, BLOCK_BYTES, dtype=np.uint8).tobytes() for i in range(N)}
        self.versions = {i: 0 for i in range(N)}
        self.ct = {i: bytes([i]) * 32 for i in range(N)}                  # stands in for the ciphertext hash h_i
        self.tags = {i: pdp.tag_block(pp, self.kp.sk, self.fid, i, 0, b) for i, b in self.blocks.items()}

    def vroot(self):
        return pdp_ext.version_root(self.name, self.versions, self.ct)

    def prove(self, pp, chal, blocks=None):
        return pdp.gen_proof(pp, self.kp.pk, chal, blocks or self.blocks, self.tags)


@pytest.fixture(scope="module")
def hosp(pp):
    return Hosp(pp, "HT", 1)


def _chal(h, tpa, model=MODEL_A, round_id=3, c=8):
    return pdp_ext.make_challenge(round_id, h.name, range(N), BATCH_ROOT, c, model_hash=model, ver_root=h.vroot(), tpa_sk=tpa.sk)


def test_version_root_binds_version_and_ciphertext_hash(hosp):
    r0 = hosp.vroot()
    assert r0 == pdp_ext.version_root(hosp.name, dict(hosp.versions), dict(hosp.ct))
    assert pdp_ext.version_root(hosp.name, {**hosp.versions, 5: 1}, hosp.ct) != r0
    assert pdp_ext.version_root(hosp.name, hosp.versions, {**hosp.ct, 5: b"\x00" * 32}) != r0      # the ciphertext used for scoring changed -> the version root changes


def test_honest_proof_verifies_and_challenge_is_checkable(pp, tpa, hosp):
    chal, sig = _chal(hosp, tpa)
    assert pdp.verify(pp, hosp.kp.pk, hosp.fid, chal, hosp.prove(pp, chal), hosp.versions)
    assert pdp_ext.check_challenge(chal, range(N), BATCH_ROOT, 8, model_hash=MODEL_A, ver_root=hosp.vroot(), tpa_pk=tpa.pk, sig_bytes=sig)


def test_proof_bound_to_global_model(pp, tpa, hosp):
    a, _ = _chal(hosp, tpa, MODEL_A)
    b, _ = _chal(hosp, tpa, MODEL_B)
    assert a.nonce != b.nonce and a.commit_root != b.commit_root
    assert not pdp.verify(pp, hosp.kp.pk, hosp.fid, b, hosp.prove(pp, a), hosp.versions)          # global model changed, the old proof is no longer valid


def test_tpa_cannot_pick_nonce(tpa, hosp):
    chal, sig = _chal(hosp, tpa)
    forged = pdp.make_challenge(chal.round_id, chal.client_id, range(N), chal.commit_root, 8, nonce=b"\x00" * 16)
    assert not pdp_ext.check_challenge(forged, range(N), BATCH_ROOT, 8, model_hash=MODEL_A, ver_root=hosp.vroot(), tpa_pk=tpa.pk, sig_bytes=sig)
    assert not pdp_ext.check_challenge(chal, range(N), BATCH_ROOT, 8, model_hash=MODEL_B, ver_root=hosp.vroot(), tpa_pk=tpa.pk, sig_bytes=sig)
    assert not pdp_ext.check_challenge(chal, range(N), BATCH_ROOT, 8, model_hash=MODEL_A, ver_root=hosp.vroot(), tpa_pk=pdp.keygen().pk, sig_bytes=sig)
    assert pdp_ext.vrf_sign(tpa.sk, "HT", 3, chal.commit_root) == pdp_ext.vrf_sign(tpa.sk, "HT", 3, chal.commit_root)   # unique: the TPA cannot redraw


def test_old_tag_fails_after_version_update(pp):
    h = Hosp(pp, "CS", 2)
    new = bytes(BLOCK_BYTES)
    assert not pdp.verify_plain_blocks(pp, h.kp.pk, h.fid, {3: h.blocks[3]}, {3: h.tags[3]}, {3: 1})   # old tags cannot be carried over to a new version
    t1 = pdp.tag_block(pp, h.kp.sk, h.fid, 3, 1, new)
    assert pdp.verify_plain_blocks(pp, h.kp.pk, h.fid, {3: new}, {3: t1}, {3: 1})


def test_bisect_matches_linear(pp, tpa):
    hs = [Hosp(pp, f"H{k}", 10 + k) for k in range(6)]
    jobs = []
    for k, h in enumerate(hs):
        chal, _ = _chal(h, tpa)
        blocks = dict(h.blocks)
        if k in (1, 4):                                           # two hospitals modified drawn blocks
            i = chal.items[0][0]
            blocks[i] = bytes(BLOCK_BYTES)
        jobs.append(pdp.AuditJob(h.kp.pk, h.fid, chal, h.prove(pp, chal, blocks), h.versions))
    calls = [0]
    assert pdp_ext.find_failed_bisect(pp, jobs, calls) == pdp.find_failed(pp, jobs) == [1, 4]
    assert calls[0] <= 2 * 2 * 3 + 1


def test_escape_probability():
    from audit.enroll_check import escape_probability
    assert escape_probability(0.0, 50) == 1.0
    assert abs(escape_probability(0.05, 50) - 0.95 ** 50) < 1e-12

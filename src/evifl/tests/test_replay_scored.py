"""Replay step 3b checks only the slices scored by the TPA (check_ct_hashes and PublicContext.scored of audit/replay.py).

  1 honest hospital: only scored ∩ disputed batch is checked, with the correct number of slices, all consistent
  2 cheating at enrolment (new attack): the enrolled h_j of slice j comes from another image x' (the PDP tag is still on
    the original image)
    a j was scored -> 3b re-encrypts the original image with the seed, the hash does not match h_j -> detected (slice j
      reported)
    b j was not scored -> 3b does not check it: its ciphertext never entered the scoring and has no effect on the quality
      score; the original image is already checked by PDP (3a)
    c scored = None (old approach: check everything) -> detected as well
  3 the auditor records the scored slices: after two audit rounds scored_slices = union of the draws of each round
    (including the additional draws of the modality re-check)
Run: python -m pytest tests/test_replay_scored.py -v (generating keys and trap templates takes about 2 minutes)
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from audit.full_audit import SLICE_BYTES, AuditService, HospitalNode, pack_slice  # noqa: E402
from audit.parallel_score import ScorePool  # noqa: E402
from audit.replay import DisputeData, PublicContext, check_ct_hashes  # noqa: E402
from crypto import commit, pdp, policy  # noqa: E402
from he.seeded import slice_seed  # noqa: E402
from quality import downsample  # noqa: E402


@pytest.fixture(scope="module")
def hosp():
    x = np.random.default_rng(0).integers(20, 200, size=(6, 256, 256, 3), dtype=np.uint8)
    h = HospitalNode("H", x, ["A", "A", "A", "B", "B", "B"])
    h.enroll(pdp.setup(SLICE_BYTES))
    return h


def _ctx(h, scored, hashes=None):
    return PublicContext(entry=None, global_state={}, hashes=dict(hashes or h.hashes), scored=scored,
                         he_pub={"cc": h.he._public_bytes()[0], "pk": h.he._public_bytes()[1]}, enc_scale=h.he.enc_scale)


def _data(h):
    n = len(h.images)
    return DisputeData("H", 3, list(range(n)), h.images, np.zeros((n, 256, 256), np.uint8),
                       {i: slice_seed(h.seed_key, "H", i) for i in range(n)})


def test_honest_checks_only_scored(hosp):
    ok, n, bad = check_ct_hashes(_data(hosp), _ctx(hosp, frozenset({1, 4, 99})))     # 99 is not in the disputed batch
    assert ok and n == 2 and bad is None


def _forged_hashes(h, j):
    x2 = np.random.default_rng(7).integers(20, 200, size=(256, 256, 3), dtype=np.uint8)   # another image x'
    hs = dict(h.hashes)
    hs[j] = commit.ct_hash(pack_slice(h.he.encrypt_slice_seeded(downsample(x2, 128), slice_seed(h.seed_key, "H", j))))
    return hs


def test_registration_cheat_detected_when_scored(hosp):
    hs = _forged_hashes(hosp, 2)
    ok, n, bad = check_ct_hashes(_data(hosp), _ctx(hosp, frozenset({0, 2, 5}), hs))
    assert not ok and bad == 2
    ok, n, bad = check_ct_hashes(_data(hosp), _ctx(hosp, None, hs))                 # old approach: check everything
    assert not ok and bad == 2


def test_registration_cheat_unscored_not_checked(hosp):
    hs = _forged_hashes(hosp, 2)
    ok, n, bad = check_ct_hashes(_data(hosp), _ctx(hosp, frozenset({0, 5}), hs))     # slice 2 was not scored
    assert ok and n == 2


def test_parallel_3b_same_as_serial(hosp):
    from audit.parallel_hospital import HospitalPool
    pool = HospitalPool(procs=2, threads=1)
    try:
        assert check_ct_hashes(_data(hosp), _ctx(hosp, frozenset({1, 4})), pool) == (True, 2, None)
        hs = _forged_hashes(hosp, 2)
        assert check_ct_hashes(_data(hosp), _ctx(hosp, frozenset({0, 2, 5}), hs), pool) == (False, 3, 2)
        assert check_ct_hashes(_data(hosp), _ctx(hosp, frozenset({0, 5}), hs), pool) == (True, 2, None)
    finally:
        pool.close()


def test_audit_service_records_scored():
    x = np.random.default_rng(3).integers(20, 200, size=(6, 256, 256, 3), dtype=np.uint8)
    pp = pdp.setup(SLICE_BYTES)
    cfg = policy.PolicyConfig(c_max=6, c_min=6, cq_max=2, cq_min=2, trust_streak=10 ** 6)
    tpa = AuditService(pp, cfg, seed=1, recheck=0, scorer=ScorePool(procs=1))
    h = HospitalNode("H", x, ["A", "A", "A", "B", "B", "B"])
    tpa.register(h, h.enroll(pp), n_pool=2)
    seen = set()
    for t in (1, 2):
        cred, tr = tpa.audit("H", t, h.commit(t, range(6)))
        assert cred.cred.integrity_ok
        seen |= set(tr.info["sample"]) | {i for v in tr.info["modality_recheck"].values() for i in v}
    assert tpa.scored_slices("H") == frozenset(seen) and 2 <= len(seen) <= 4

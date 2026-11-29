"""Modality re-check of audit/full_audit.py: a patient of whom only an edge slice (post-contrast channel = FLAIR) was drawn is first judged to have a missing sequence,
and after additional slices of this patient are drawn for the re-check it is judged complete; a patient with a truly missing sequence is still judged missing.

5 slices: A = [edge, normal], B = [normal], C = [no post-contrast, no post-contrast]; 3 slices drawn per round.
The audit is repeated until "the edge slice of A drawn and the normal slice of A not drawn" occurs (probability 3/10 per
round); scores are cached, so each later round takes about 2 s.
Run: python -m pytest tests/test_full_audit_modality.py -v (keys, trap templates and scoring of the 5 slices take about 2 minutes)
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from audit.full_audit import SLICE_BYTES, AuditService, HospitalNode  # noqa: E402
from crypto import pdp, policy  # noqa: E402
from quality import FLAIR, POST  # noqa: E402


def slices():
    rng = np.random.default_rng(0)
    x = rng.integers(20, 200, size=(5, 256, 256, 3), dtype=np.uint8)
    x[0, ..., POST] = x[0, ..., FLAIR]          # edge slice of A
    x[3:, ..., POST] = x[3:, ..., FLAIR]        # C lacks the post-contrast sequence
    return x, ["A", "A", "B", "C", "C"]


@pytest.mark.parametrize("recheck", [3, 0])
def test_recheck_fixes_edge_slice_only(recheck):
    x, pats = slices()
    pp = pdp.setup(SLICE_BYTES)
    cfg = policy.PolicyConfig(c_max=5, c_min=5, cq_max=3, cq_min=3, trust_streak=10 ** 6)
    tpa = AuditService(pp, cfg, seed=1, recheck=recheck)
    h = HospitalNode("H", x, pats)
    tpa.register(h, h.enroll(pp), n_pool=2)
    for t in range(1, 41):
        cred, tr = tpa.audit("H", t, h.commit(t, range(5)))
        assert cred.cred.integrity_ok
        s = set(tr.info["sample"])
        if "C" in tr.info["patients"]:
            assert "C" in tr.info["modality_suspect"]
        if 0 in s and 1 not in s:
            assert "A" in tr.info["modality_suspect"]
            n = len(tr.info["patients"])
            missing = 1 if "C" in tr.info["patients"] else 0
            if recheck:
                assert tr.info["modality_recheck"]["A"] == [1]
                assert tr.info["completeness"] == pytest.approx((3 * n - missing) / (3 * n))
            else:
                assert tr.info["completeness"] == pytest.approx((3 * n - missing - 1) / (3 * n))
            return
    pytest.fail("in 40 rounds the edge slice of A was never drawn alone")

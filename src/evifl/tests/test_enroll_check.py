"""Spot check at enrolment (audit/enroll_check.py).

  1 honest hospital: the check passes
  2 cheating at enrolment (tags computed on original image A, ciphertext hash of slice j from another image B): j drawn
    -> fails; j not drawn -> passes (escape probability (1 - rho)^c_reg)
  3 the raw slices sent by the hospital were modified: the PDP tag check fails
Run: python -m pytest tests/test_enroll_check.py -v (generating the CKKS keys takes about 1-2 minutes)
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from audit.enroll_check import sample_slices, spot_check  # noqa: E402
from audit.full_audit import SLICE_BYTES, HospitalNode, pack_slice  # noqa: E402
from crypto import commit, pdp  # noqa: E402
from he.seeded import slice_seed  # noqa: E402
from quality import downsample  # noqa: E402

PP = None


@pytest.fixture(scope="module")
def setup():
    global PP
    PP = pdp.setup(SLICE_BYTES)
    x = np.random.default_rng(0).integers(20, 200, size=(6, 256, 256, 3), dtype=np.uint8)
    h = HospitalNode("H", x, ["A", "A", "A", "B", "B", "B"])
    enr = h.enroll(PP)
    return h, enr


def _check(h, enr, idx, hashes=None, images=None):
    imgs = images if images is not None else h.images[idx]
    return spot_check("H", idx, imgs, {i: slice_seed(h.seed_key, "H", i) for i in idx}, pp=PP, pdp_pk=enr.pdp_pk, tags=enr.tags,
                      hashes=hashes or h.hashes, he_pub={"cc": h.he._public_bytes()[0], "pk": h.he._public_bytes()[1]},
                      enc_scale=h.he.enc_scale)


def _forged(h, j):
    x2 = np.random.default_rng(7).integers(20, 200, size=(256, 256, 3), dtype=np.uint8)
    hs = dict(h.hashes)
    hs[j] = commit.ct_hash(pack_slice(h.he.encrypt_slice_seeded(downsample(x2, 128), slice_seed(h.seed_key, "H", j))))
    return hs


def test_honest_passes(setup):
    h, enr = setup
    idx = sample_slices(len(h.images), 3, b"s" * 16)
    assert _check(h, enr, idx)["ok"]


def test_registration_cheat_caught_only_if_sampled(setup):
    h, enr = setup
    hs = _forged(h, 2)
    r = _check(h, enr, [0, 2, 5], hs)
    assert not r["ok"] and "2" in r["reason"]
    assert _check(h, enr, [0, 5], hs)["ok"]


def test_modified_raw_slice_fails_pdp(setup):
    h, enr = setup
    imgs = h.images[[1, 3]].copy()
    imgs[0, 0, 0, 0] ^= 1
    r = _check(h, enr, [1, 3], images=imgs)
    assert not r["ok"] and "PDP" in r["reason"]

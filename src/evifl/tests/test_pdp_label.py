"""PDP block = raw slice + bit-packed label (crypto/commit.pdp_block).

  1 block length and number of sectors
  2 honest hospital: local slices and labels unchanged -> PDP verification passes in every round
  3 label changed, image unchanged (label of 1 pixel changed) -> PDP verification fails when the block is drawn and passes
    when it is not (probabilistic detection, as for image changes)
  4 image changed only (1 bit changed) -> still fails (including the labels does not weaken the original guarantee)
  5 PDP check at the enrolment spot check / dispute replay (verify_plain_blocks): submitted label modified -> fails
  6 HospitalNode end to end: mask_override simulates changing the labels locally after enrolment -> the TPA's PDP
    verification fails
Run: python -m pytest tests/test_pdp_label.py -v (item 6 generates CKKS keys, about 1-2 minutes)
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from crypto import commit, pdp  # noqa: E402

FID = b"H"
N = 8


@pytest.fixture(scope="module")
def env():
    pp = pdp.setup(commit.PDP_BLOCK_BYTES)
    kp = pdp.keygen()
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, size=(N, 256, 256, 3), dtype=np.uint8)
    masks = rng.random((N, 256, 256)) < 0.05
    tags = {i: pdp.tag_block(pp, kp.sk, FID, i, 0, commit.pdp_block(imgs[i], masks[i])) for i in range(N)}
    return pp, kp, imgs, masks, tags


def _verify(pp, kp, tags, blocks, picked):
    chal = pdp.make_challenge(1, "H", list(range(N)), b"\0" * 32, len(picked))
    chal = pdp.Challenge(chal.round_id, chal.client_id, chal.commit_root, chal.nonce,
                         tuple((i, nu) for (_, nu), i in zip(chal.items, picked)))
    proof = pdp.gen_proof_local(pp, kp.pk, chal, {i: blocks[i] for i in picked})
    return pdp.verify_with_tpa_tags(pp, kp.pk, FID, chal, proof, {i: 0 for i in picked}, tags)


def test_block_layout():
    # data of 204,800 B padded with zeros to the sector boundary (+14 B -> 6,607 sectors), followed by two random sectors (62 B): 6,609 sectors in total
    assert commit.PDP_BLOCK_BYTES == 6607 * 31 + 62 == 204_879
    assert pdp.sectors_needed(commit.PDP_BLOCK_BYTES) == 6609
    b = commit.pdp_block(np.zeros((256, 256, 3), np.uint8), np.ones((256, 256), bool))
    assert len(b) == commit.PDP_BLOCK_BYTES and b[196_608:204_800] == b"\xff" * 8192 and b[204_800:204_817] == bytes(17)
    assert commit.pdp_block(np.zeros((256, 256, 3), np.uint8)) == bytes(commit.PDP_BLOCK_BYTES)   # no label = all-zero label


def test_honest_passes(env):
    pp, kp, imgs, masks, tags = env
    blocks = {i: commit.pdp_block(imgs[i], masks[i]) for i in range(N)}
    assert _verify(pp, kp, tags, blocks, [0, 3, 5])


def test_label_only_change_caught_when_sampled(env):
    pp, kp, imgs, masks, tags = env
    m = masks.copy()
    m[3, 100, 100] = ~m[3, 100, 100]                      # label of one pixel changed, image untouched
    blocks = {i: commit.pdp_block(imgs[i], m[i]) for i in range(N)}
    assert not _verify(pp, kp, tags, blocks, [0, 3, 5])   # the modified slice is drawn -> fails
    assert _verify(pp, kp, tags, blocks, [0, 5])          # not drawn -> passes (probabilistic detection)


def test_image_change_still_caught(env):
    pp, kp, imgs, masks, tags = env
    x = imgs.copy()
    x[5, 0, 0, 0] ^= 1
    blocks = {i: commit.pdp_block(x[i], masks[i]) for i in range(N)}
    assert not _verify(pp, kp, tags, blocks, [5])


def test_plain_check_catches_label_change(env):
    """The enrolment spot check and step 3a of the dispute replay check the submitted plaintext with verify_plain_blocks."""
    pp, kp, imgs, masks, tags = env
    ok = {i: commit.pdp_block(imgs[i], masks[i]) for i in (1, 2)}
    assert pdp.verify_plain_blocks(pp, kp.pk, FID, ok, tags, {1: 0, 2: 0})
    m = masks[2].copy()
    m[:8, :8] = True
    bad = {1: ok[1], 2: commit.pdp_block(imgs[2], m)}
    assert not pdp.verify_plain_blocks(pp, kp.pk, FID, bad, tags, {1: 0, 2: 0})


def test_hospital_node_label_tamper_fails_tpa_verify():
    """End to end: HospitalNode enrols (with labels) -> labels changed locally -> proof -> the TPA's verification with the stored tags fails."""
    from audit.full_audit import SLICE_BYTES, HospitalNode
    pp = pdp.setup(SLICE_BYTES)
    rng = np.random.default_rng(1)
    x = rng.integers(20, 200, size=(4, 256, 256, 3), dtype=np.uint8)
    y = rng.random((4, 256, 256)) < 0.05
    h = HospitalNode("H", x, ["A", "A", "B", "B"], masks=y)
    enr = h.enroll(pp)
    chal = pdp.make_challenge(1, "H", range(4), b"\0" * 32, 4)
    vers = {i: 0 for i, _ in chal.items}
    assert pdp.verify_with_tpa_tags(pp, enr.pdp_pk, b"H", chal, h.prove(pp, chal), vers, enr.tags)
    m = y[2].copy()
    m[128, 128] = ~m[128, 128]
    h.mask_override[2] = m
    assert not pdp.verify_with_tpa_tags(pp, enr.pdp_pk, b"H", chal, h.prove(pp, chal), vers, enr.tags)


def test_pdp_block_random_sectors():
    """Block = data (zero-padded to the sector boundary) + two random sectors derived from a seed; different seeds give different random sectors, the data sectors stay the same."""
    import numpy as np
    from crypto import commit, pdp
    img = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    a, b = commit.pdp_block(img, None, b"a" * 32), commit.pdp_block(img, None, b"b" * 32)
    assert len(a) == len(b) == commit.PDP_BLOCK_BYTES and commit.PDP_BLOCK_BYTES % pdp.SECTOR_BYTES == 0
    sa, sb = pdp.to_sectors(a, pdp.sectors_needed(len(a))), pdp.to_sectors(b, pdp.sectors_needed(len(b)))
    assert sa[:-2] == sb[:-2] and sa[-2] != sb[-2] and sa[-1] != sb[-1]

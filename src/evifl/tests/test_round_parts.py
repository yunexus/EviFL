"""Tests of the three modules training commitment, trusted credential and adaptive audit. Run: python -m pytest tests/test_round_parts.py -v"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from crypto import commit, credential, pdp, policy  # noqa: E402


# ---------------------------------------------------------------- training commitment
def test_root_depends_on_round_client_and_batch():
    a = commit.commit_batch("HT", 3, [5, 1, 9, 2])
    assert a.indices == (1, 2, 5, 9)
    assert a.root == commit.recompute_root("HT", 3, [9, 5, 2, 1])      # order does not matter
    assert a.root != commit.recompute_root("HT", 4, [1, 2, 5, 9])      # another round, different root
    assert a.root != commit.recompute_root("DU", 3, [1, 2, 5, 9])      # another hospital, different root
    assert a.root != commit.recompute_root("HT", 3, [1, 2, 5, 10])     # another batch, different root


def test_membership_proofs():
    c = commit.commit_batch("CS", 1, range(0, 37, 3))                   # odd number of leaves, tests the handling of "odd node moves up"
    for i in c.indices:
        assert commit.verify_membership(c.root, "CS", 1, i, commit.membership_proof(c, i))
    path = commit.membership_proof(c, c.indices[2])
    assert not commit.verify_membership(c.root, "CS", 1, 4, path)       # 4 is not in the batch
    assert not commit.verify_membership(c.root, "CS", 2, c.indices[2], path)


# ---------------------------------------------------------------- trusted credential
def _cred(root, **kw):
    base = dict(tpa_id="TPA", client_id="HT", round_id=5, commit_root=root.hex(), integrity_ok=True,
                quality_score=0.82, quality_grade="A", valid_until_round=5)
    base.update(kw)
    return credential.Credential(**base)


def test_credential_accepts_valid_and_rejects_forgeries():
    tpa = credential.tpa_keygen()
    root = commit.commit_batch("HT", 5, range(100)).root
    sc = credential.issue(tpa.sk, _cred(root))
    assert credential.verify_credential(tpa.pk, sc, "HT", 5, root) == (True, "ok")

    # the hospital changes the score itself -> signature invalid
    forged = credential.SignedCredential(_cred(root, quality_score=0.99), sc.sig)
    assert credential.verify_credential(tpa.pk, forged, "HT", 5, root)[1] == "bad signature"
    # signed by someone else
    other = credential.tpa_keygen()
    assert not credential.verify_credential(other.pk, sc, "HT", 5, root)[0]
    # used for another hospital, in a later round, or for another batch
    assert not credential.verify_credential(tpa.pk, sc, "DU", 5, root)[0]
    assert not credential.verify_credential(tpa.pk, sc, "HT", 6, root)[0]
    other_root = commit.commit_batch("HT", 5, range(1, 101)).root
    assert not credential.verify_credential(tpa.pk, sc, "HT", 5, other_root)[0]
    # valid signature but failed integrity audit: must also be rejected
    bad = credential.issue(tpa.sk, _cred(root, integrity_ok=False))
    assert credential.verify_credential(tpa.pk, bad, "HT", 5, root)[1] == "integrity audit failed"


def test_credential_without_quality_score():
    tpa = credential.tpa_keygen()
    root = b"\x01" * 32
    sc = credential.issue(tpa.sk, _cred(root, quality_score=None, quality_grade="-", valid_until_round=7))
    assert credential.verify_credential(tpa.pk, sc, "HT", 7, root)[0]


# ---------------------------------------------------------------- adaptive audit
def test_sample_size_formula():
    assert policy.samples_for(0.01, 0.99) == 459
    assert policy.detect_prob(0.01, 460) > 0.99


def test_policy_relaxes_for_trusted_and_resets_on_failure():
    p = policy.AdaptivePolicy(seed=1)
    first = p.plan("HT", batch_size=800)
    assert (first.c, first.c_q, first.trust) == (460, 50, 0.0)        # new hospital: full-intensity audit

    for _ in range(12):                                                # clean and high quality for a long time
        p.update("HT", integrity_ok=True, quality=0.95)
    relaxed = p.plan("HT", batch_size=800)
    assert relaxed.trust > 0.5 and relaxed.c < 460

    p.update("HT", integrity_ok=False, quality=None)                   # one failed PDP audit
    again = p.plan("HT", batch_size=800)
    assert (again.c, again.c_q, again.trust) == (460, 50, 0.0)


def test_trusted_hospital_is_still_scored_regularly():
    p = policy.AdaptivePolicy(policy.PolicyConfig(spot_prob=0.0), seed=0)
    for _ in range(12):
        p.update("CS", True, 0.95)
    gaps, since = [], 0
    for _ in range(12):
        plan = p.plan("CS", 800)
        scored = plan.c_q > 0
        p.update("CS", True, 0.95 if scored else None)
        since = 0 if scored else since + 1
        gaps.append(since)
    assert max(gaps) < p.cfg.max_score_interval


def test_low_quality_hospital_never_gets_trusted():
    p = policy.AdaptivePolicy(seed=0)
    for _ in range(15):
        p.update("FG", True, 0.3)
    assert p.trust("FG") == 0.0 and p.plan("FG", 800).c == 460


def test_batch_smaller_than_c():
    p = policy.AdaptivePolicy(seed=0)
    plan = p.plan("CS", batch_size=120)
    assert plan.c == 120 and plan.c_q == 50


def test_signed_quality_equals_value_used_by_fs():
    """Changing decimals beyond the 7th place does not change the signed content; hence the value read by the FS must be exactly the signed value."""
    tpa = credential.tpa_keygen()
    root = b"\x02" * 32
    sc = credential.issue(tpa.sk, _cred(root, quality_score=0.8123451))
    tweaked = credential.SignedCredential(_cred(root, quality_score=0.8123454), sc.sig)
    assert credential.verify_credential(tpa.pk, tweaked, "HT", 5, root)[0]          # signature still valid ...
    assert tweaked.cred.quality_score == sc.cred.quality_score == 0.812345           # ... but both read the same value


# ---------------------------------------------------------------- leaves with ciphertext hashes, dataset commitment R (with label hashes)
def test_batch_leaf_binds_ciphertext_hash():
    hs = {i: bytes([i]) * 32 for i in range(10)}
    c = commit.commit_batch("FG", 2, range(10), hs)
    assert c.hashes == tuple(hs[i] for i in range(10))
    for i in c.indices:
        assert commit.verify_membership(c.root, "FG", 2, i, commit.membership_proof(c, i), hs[i])
        assert not commit.verify_membership(c.root, "FG", 2, i, commit.membership_proof(c, i), b"\xee" * 32)
    other = dict(hs); other[4] = b"\xff" * 32
    assert commit.recompute_root("FG", 2, range(10), other) != c.root
    assert commit.commit_batch("FG", 2, range(10)).root != c.root          # a leaf without the ciphertext hash differs from one with it


def test_dataset_commitment_with_mask_hashes():
    import numpy as np
    hs = {i: commit.ct_hash(bytes([i]) * 100) for i in range(13)}
    masks = {i: np.zeros((8, 8), bool) for i in range(13)}
    masks[5][2, 3] = True
    seed = {i: bytes([i]) * 32 for i in range(13)}
    mh = {i: commit.mask_hash(m, seed[i]) for i, m in masks.items()}
    d = commit.commit_dataset("DU", hs, mh)
    assert d.hash_of(5) == hs[5]
    for i in range(13):
        p = commit.dataset_proof(d, i)
        assert commit.verify_dataset_membership(d.root, "DU", i, hs[i], p, mh[i])
    p = commit.dataset_proof(d, 5)
    assert not commit.verify_dataset_membership(d.root, "DU", 5, hs[5], p, commit.mask_hash(np.zeros((8, 8), bool), seed[5]))  # label modified
    assert not commit.verify_dataset_membership(d.root, "DU", 5, hs[6], p, mh[5])                                  # ciphertext hash mismatch
    assert not commit.verify_dataset_membership(d.root, "CS", 5, hs[5], p, mh[5])                                  # another hospital
    assert not commit.verify_dataset_membership(d.root, "DU", 5, hs[5], commit.dataset_proof(d, 6), mh[5])        # wrong path
    # salted: the same all-zero mask hashes differently on different slices (does not reveal which slices have no tumour)
    assert mh[0] != mh[1]
    # dataset leaves and batch leaves have different prefixes and cannot pass for each other
    assert commit.dataset_leaf("DU", 5, hs[5]) != commit.leaf("DU", 0, 5, hs[5])


def test_versioned_dataset_commitment():
    """Versioned dataset commitment R_k^v (data version root merged in): version number changed -> root changed; membership paths of the old version do not match the new root."""
    from crypto import pdp_ext
    hs = {i: commit.ct_hash(bytes([i]) * 100) for i in range(13)}
    v0 = {i: 0 for i in range(13)}
    d0 = commit.commit_dataset("DU", hs, versions=v0)
    assert d0.root == commit.commit_dataset("DU", hs).root                      # default version number 0
    assert d0.root == pdp_ext.version_root("DU", v0, hs)                        # the version root is the root of the dataset commitment
    hs1 = {**hs, 5: commit.ct_hash(b"new slice")}
    d1 = commit.commit_dataset("DU", hs1, versions={**v0, 5: 1})               # slice 5 replaced: version number incremented
    assert d1.root != d0.root and d1.ver_of(5) == 1
    p = commit.dataset_proof(d1, 5)
    assert commit.verify_dataset_membership(d1.root, "DU", 5, hs1[5], p, ver=1)
    assert not commit.verify_dataset_membership(d1.root, "DU", 5, hs1[5], p, ver=0)                # version number mismatch
    assert not commit.verify_dataset_membership(d1.root, "DU", 5, hs[5], commit.dataset_proof(d0, 5))  # old slice, old path
    assert not commit.verify_dataset_membership(d1.root, "DU", 4, hs[4], commit.dataset_proof(d0, 4))  # unchanged slices also need new paths

"""End-to-end tests of protocol.py: complete audit rounds on small data blocks, covering the normal flow and various attacks.

Run: python -m pytest tests/test_protocol.py -v
"""
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from audit import protocol  # noqa: E402
from crypto import commit, credential, pdp, policy  # noqa: E402

BLOCK_BYTES = 256          # small blocks keep the tests fast
N_BLOCKS = 60
QUALITY = {"CS": 1.0, "DU": 0.95, "FG": 0.9, "HT": 0.4}   # assumed quality scores (HT of poor quality)
CFG = policy.PolicyConfig(c_max=20, c_min=10, cq_max=8, cq_min=4, spot_prob=0.0)


def quality_fn(name, sample):
    assert len(sample) > 0
    return QUALITY[name]


@pytest.fixture()
def world():
    """Set up 4 hospitals + TPA + FS: the data stay at the hospitals, the tags are handed to the TPA at enrolment."""
    pp = pdp.setup(BLOCK_BYTES)
    rnd = random.Random(0)
    hs = {n: protocol.Hospital(n, {i: rnd.randbytes(BLOCK_BYTES) for i in range(N_BLOCKS)}) for n in QUALITY}
    tpa = protocol.TPA(pp, quality_fn, CFG, seed=1)
    for h in hs.values():
        tpa.register(h, h.tag_all(pp))
    fs = protocol.FederatedServer(tpa.kp.pk)
    return pp, hs, tpa, fs


def subs_of(commits, hs):
    return {n: (c.root, list(c.indices), hs[n].hashes) for n, c in commits.items()}


def run_round(t, hs, tpa, fs, batch=range(N_BLOCKS), tamper_tpa_batch=None, cred_override=None):
    """Run one round: hospital commitment -> TPA audit -> FS admission. Optionally simulates "indices given to the TPA do not match the commitment" and "credential replaced"."""
    commits = {n: h.commit(t, batch) for n, h in hs.items()}
    subs = subs_of(commits, hs)
    if tamper_tpa_batch:
        name, other = tamper_tpa_batch
        subs[name] = (subs[name][0], other, subs[name][2])
    recs = tpa.audit_round(t, subs, hs)
    creds = {n: r.credential for n, r in recs.items()}
    if cred_override:
        creds.update(cred_override)
    adm = fs.admit(t, {n: c.root for n, c in commits.items()}, creds, {n: N_BLOCKS for n in hs})
    return recs, adm


def test_honest_round_admits_everyone_with_quality_weights(world):
    _, hs, tpa, fs = world
    recs, adm = run_round(1, hs, tpa, fs)
    assert all(r.integrity_ok and r.commit_ok for r in recs.values())
    for n, (ok, why, w) in adm.items():
        assert ok and why == "ok"
        assert w == pytest.approx(N_BLOCKS * max(QUALITY[n] ** 2, 0.1))


def test_local_tampering_is_detected_and_excluded(world):
    _, hs, tpa, fs = world
    run_round(1, hs, tpa, fs)
    hs["DU"].corrupt(0.5, random.Random(3))            # half of the local blocks modified: drawing 20 blocks hits one almost surely
    recs, adm = run_round(2, hs, tpa, fs)
    assert not recs["DU"].integrity_ok and adm["DU"] == (False, "integrity audit failed", 0.0)
    assert all(adm[n][0] for n in ("CS", "FG", "HT"))   # other hospitals unaffected (located one by one after the batch failure)
    assert tpa.policy.plan("DU", N_BLOCKS).c == CFG.c_max and tpa.policy.trust("DU") == 0.0


def test_batch_sent_to_tpa_must_match_commitment(world):
    _, hs, tpa, fs = world
    recs, adm = run_round(1, hs, tpa, fs, tamper_tpa_batch=("FG", list(range(10))))
    assert not recs["FG"].commit_ok and not adm["FG"][0]
    assert all(adm[n][0] for n in ("CS", "DU", "HT"))


def test_forged_replayed_and_borrowed_credentials_are_rejected(world):
    _, hs, tpa, fs = world
    recs1, _ = run_round(1, hs, tpa, fs)
    good = recs1["HT"].credential
    c = good.cred
    forged = credential.SignedCredential(credential.Credential(c.tpa_id, c.client_id, c.round_id, c.commit_root,
                                                               c.integrity_ok, 0.99, "A", c.valid_until_round), good.sig)
    # round 2: HT submits a forged credential (0.4 changed to 0.99)
    _, adm = run_round(2, hs, tpa, fs, cred_override={"HT": forged})
    assert adm["HT"] == (False, "bad signature", 0.0)
    # round 3: HT replays the valid credential of round 1
    _, adm = run_round(3, hs, tpa, fs, cred_override={"HT": good})
    assert not adm["HT"][0] and "expired" in adm["HT"][1]
    # round 4: HT takes this round's credential of CS (CS has higher quality)
    recs4, _ = run_round(4, hs, tpa, fs)
    _, adm = run_round(4, hs, tpa, fs, cred_override={"HT": recs4["CS"].credential})
    assert adm["HT"] == (False, "credential issued to another client", 0.0)


def test_unscored_round_uses_last_certified_quality(world):
    _, hs, tpa, fs = world
    seen_unscored = False
    for t in range(1, 13):
        recs, adm = run_round(t, hs, tpa, fs)
        if recs["CS"].quality is None:
            seen_unscored = True
            assert adm["CS"][0] and adm["CS"][2] == pytest.approx(N_BLOCKS * 1.0)
    assert seen_unscored                                  # the adaptive policy did skip part of the scoring


def test_adaptive_policy_relaxes_good_and_keeps_bad_at_full(world):
    _, hs, tpa, fs = world
    plans = {n: [] for n in hs}
    for t in range(1, 13):
        recs, _ = run_round(t, hs, tpa, fs)
        for n, r in recs.items():
            plans[n].append(r.c)
    assert plans["CS"][0] == CFG.c_max and plans["CS"][-1] < CFG.c_max      # good hospitals are sampled less and less
    assert all(c == CFG.c_max for c in plans["HT"])                          # the poor-quality hospital stays at full intensity


def test_retagging_with_known_private_key_does_not_help(world):
    """The hospital knows the PDP secret key. After changing its local data and re-tagging, it generates the proof itself; the TPA still verifies with the tags from enrolment -> fails."""
    pp, hs, tpa, fs = world
    h = hs["CS"]
    h.blocks = {i: bytes(BLOCK_BYTES) for i in h.blocks}                    # all data replaced
    new_tags = {i: pdp.tag_block(pp, h.kp.sk, h.fid, i, 0, b) for i, b in h.blocks.items()}
    c = h.commit(1, range(N_BLOCKS))
    chal = pdp.make_challenge(1, "CS", c.indices, c.root, 10)
    forged = pdp.gen_proof(pp, h.kp.pk, chal, h.blocks, new_tags)           # the hospital uses its own new tags
    assert pdp.verify(pp, h.kp.pk, h.fid, chal, forged, h.versions)          # the old approach (tags supplied by the prover) would be fooled
    assert not pdp.verify_with_tpa_tags(pp, h.kp.pk, h.fid, chal, forged, h.versions, tpa.tags["CS"])
    recs, adm = run_round(1, hs, tpa, fs)
    assert not recs["CS"].integrity_ok and not adm["CS"][0]


def test_deleted_block_fails_audit(world):
    _, hs, tpa, fs = world
    for i in range(0, N_BLOCKS, 2):
        del hs["FG"].blocks[i]                                             # half of the blocks deleted
    recs, adm = run_round(1, hs, tpa, fs)
    assert not recs["FG"].integrity_ok and not adm["FG"][0]
    assert all(adm[n][0] for n in ("CS", "DU", "HT"))


def test_commit_root_is_bound_to_round(world):
    _, hs, *_ = world
    h = hs["CS"]
    assert h.commit(1, range(N_BLOCKS)).root != h.commit(2, range(N_BLOCKS)).root
    assert commit.recompute_root("CS", 1, range(N_BLOCKS), h.hashes) == h.commit(1, range(N_BLOCKS)).root
    other = dict(h.hashes); other[3] = bytes(32)
    assert commit.recompute_root("CS", 1, range(N_BLOCKS), other) != h.commit(1, range(N_BLOCKS)).root   # h_i changed, different root


# ---------------------------------------------------------------- smoothed weighting at the FS (fs_weighting.py)
from audit.fs_weighting import ETA, QualitySmoother, weight  # noqa: E402


def test_smoother_rules():
    sm = QualitySmoother()
    assert sm.update("A", None) is None                         # no certified score yet
    assert sm.update("A", 0.8) == pytest.approx(0.8)            # initial value = first Q
    assert sm.update("A", 0.4) == pytest.approx(ETA * 0.8 + (1 - ETA) * 0.4)
    s = sm.value["A"]
    assert sm.update("A", None) == pytest.approx(s)             # not scored: carried over
    assert sm.update("A", None, penalty=0.2) == pytest.approx(s - (1 - ETA) * 0.2)
    s = sm.value["A"]
    assert sm.update("A", 0.9, penalty=0.3) == pytest.approx(ETA * s + (1 - ETA) * 0.6)
    assert weight(100, 0.2) == pytest.approx(100 * 0.1) and weight(100, 0.9) == pytest.approx(81)


def test_fs_weight_uses_smoothed_quality(world):
    """When the quality score changes from round to round, the FS weight = number of slices x max(smoothed value^2, 0.1); rejected rounds do not update the smoothed value."""
    pp, hs, tpa, fs = world
    seq = {"HT": iter([0.9, 0.3, 0.5, 0.5, 0.5, 0.5])}
    tpa.quality_fn = lambda name, sample: next(seq[name]) if name in seq else QUALITY[name]
    expect = None
    for t in (1, 2, 3):
        recs, adm = run_round(t, hs, tpa, fs)
        q = recs["HT"].quality
        expect = q if expect is None else ETA * expect + (1 - ETA) * q
        assert adm["HT"][2] == pytest.approx(N_BLOCKS * max(expect ** 2, 0.1))
    # round 4: HT's forged credential rejected -> weight 0, smoothed value unchanged
    recs4, _ = run_round(4, hs, tpa, protocol.FederatedServer(tpa.kp.pk))
    c = recs4["HT"].credential.cred
    forged = credential.SignedCredential(credential.Credential(c.tpa_id, c.client_id, 5, c.commit_root,
                                                               True, 0.99, "A", 5), recs4["HT"].credential.sig)
    _, adm = run_round(5, hs, tpa, fs, cred_override={"HT": forged})
    assert adm["HT"] == (False, "bad signature", 0.0) and fs.smoother.value["HT"] == pytest.approx(expect)


def test_fs_penalty_is_deducted(world):
    _, hs, tpa, fs = world
    commits = {n: h.commit(1, range(N_BLOCKS)) for n, h in hs.items()}
    recs = tpa.audit_round(1, subs_of(commits, hs), hs)
    adm = fs.admit(1, {n: c.root for n, c in commits.items()}, {n: r.credential for n, r in recs.items()},
                   {n: N_BLOCKS for n in hs}, penalties={"CS": 0.5})
    assert adm["CS"][2] == pytest.approx(N_BLOCKS * max((1.0 - 0.5) ** 2, 0.1))
    assert adm["DU"][2] == pytest.approx(N_BLOCKS * 0.95 ** 2)


# ---------------------------------------------------------------- score cache (score_cache.py)
from audit.score_cache import ScoreCache  # noqa: E402


def test_cache_hit_requires_same_hash():
    c = ScoreCache()
    c.put("H", 1, b"h1", "rec")
    assert c.get("H", 1, b"h1") == "rec"
    assert c.get("H", 1, b"h2") is None                     # h_i in the commitment changed -> invalidated
    assert c.get("H", 2, b"h1") is None                     # another block
    c.put("H", 1, b"h2", "rec2")                            # only the latest h_i is kept per block
    assert len(c) == 1 and c.get("H", 1, b"h1") is None
    assert c.invalidate_client("H") == 1 and len(c) == 0


def _cached_world():
    """Score record per block = QUALITY value of the block; aggregation = mean. Counts how often block_scorer is called."""
    pp = pdp.setup(BLOCK_BYTES)
    rnd = random.Random(5)
    hs = {n: protocol.Hospital(n, {i: rnd.randbytes(BLOCK_BYTES) for i in range(N_BLOCKS)}) for n in QUALITY}
    calls = []

    def scorer(name, i):
        calls.append((name, i))
        return QUALITY[name]
    # all blocks scored every round (the policy requires c_q <= PDP sample size c, so c is set to all blocks as well)
    full = policy.PolicyConfig(c_max=N_BLOCKS, c_min=N_BLOCKS, cq_max=N_BLOCKS, cq_min=N_BLOCKS, spot_prob=0.0)
    tpa = protocol.TPA(pp, policy_cfg=full, seed=1, block_scorer=scorer, aggregator=lambda n, recs: sum(recs) / len(recs))
    for h in hs.values():
        tpa.register(h, h.tag_all(pp))
    return pp, hs, tpa, protocol.FederatedServer(tpa.kp.pk), calls


def test_tpa_scores_each_block_once_and_reuses():
    _, hs, tpa, fs, calls = _cached_world()
    recs1, _ = run_round(1, hs, tpa, fs)
    assert len(calls) == 4 * N_BLOCKS and all(r.cache_misses == N_BLOCKS for r in recs1.values())
    recs2, adm2 = run_round(2, hs, tpa, fs)
    assert len(calls) == 4 * N_BLOCKS                             # no new scoring in round 2
    assert all(r.cache_hits == N_BLOCKS and r.cache_misses == 0 for r in recs2.values())
    assert recs2["HT"].quality == pytest.approx(QUALITY["HT"]) and adm2["HT"][0]


def test_tampered_block_is_left_to_pdp():
    """Local block modified while the commitment still uses the h_i from enrolment: the cache key is unchanged (no rescoring) and PDP is responsible for detecting it.
    Here PDP checks all blocks every round, so it is always detected and the whole cache of the hospital is invalidated."""
    _, hs, tpa, fs, calls = _cached_world()
    run_round(1, hs, tpa, fs)
    b = bytearray(hs["CS"].blocks[7]); b[0] ^= 1; hs["CS"].blocks[7] = bytes(b)      # one bit of one block changed
    recs, _ = run_round(2, hs, tpa, fs)
    assert not recs["CS"].integrity_ok and all(k[0] != "CS" for k in tpa.cache._d)


def test_changed_commitment_hash_forces_rescore():
    """The hospital commits to different data (h_i of a block changed) -> cache miss and rescoring (the full version also checks that h_i belongs to the dataset commitment R)."""
    pp, hs, tpa, fs, calls = _cached_world()
    run_round(1, hs, tpa, fs)
    n0 = len(calls)
    hs["FG"].hashes[3] = bytes(32)
    recs, adm = run_round(2, hs, tpa, fs)
    assert recs["FG"].integrity_ok and adm["FG"][0]
    assert calls[n0:] == [("FG", 3)] and recs["FG"].cache_misses == 1

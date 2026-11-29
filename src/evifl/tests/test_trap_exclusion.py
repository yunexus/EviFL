"""Tampered decryption detected by the traps -> the hospital is not admitted in the remaining rounds of this training run.

  1 real protocol (audit/full_audit.py): in round 2 the hospital scales every value of the decrypted quality aggregate by
    1.5 -> traps mismatch in round 2, credential integrity fails; in rounds 3 and 4 the hospital is honest again but
    still fails ("excluded since round 2"); another honest hospital passes in every round
  2 a PDP failure (local data modified) does not trigger exclusion: after the data are restored the next round passes
  3 simulated protocol (fl/strategies.py): the round in which a falsely reporting hospital is first detected is put on the
    exclusion list (the quality aggregate uses identical replicas, so the first audit detects it)
Run: python -m pytest tests/test_trap_exclusion.py -v (generating two key sets and trap templates takes about 5 minutes)
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from audit.full_audit import SLICE_BYTES, AuditService, HospitalNode  # noqa: E402
from audit.parallel_score import ScorePool  # noqa: E402
from crypto import pdp, policy  # noqa: E402

SRC = Path(__file__).resolve().parents[2]


def _slices(seed):
    return np.random.default_rng(seed).integers(20, 200, size=(4, 256, 256, 3), dtype=np.uint8), ["A", "A", "B", "B"]


def test_trap_detection_excludes_for_rest_of_training():
    pp = pdp.setup(SLICE_BYTES)
    cfg = policy.PolicyConfig(c_max=4, c_min=4, cq_max=2, cq_min=2, trust_streak=10 ** 6)
    tpa = AuditService(pp, cfg, seed=1, recheck=0, scorer=ScorePool(procs=1))
    liar, honest = HospitalNode("L", *_slices(0)), HospitalNode("H", *_slices(1))
    for h in (liar, honest):
        tpa.register(h, h.enroll(pp), n_pool=2)
    for t in range(1, 5):
        liar.cheat = (lambda purpose, vals: [v * 1.5 for v in vals]) if t == 2 else None
        cl, trl = tpa.audit("L", t, liar.commit(t, range(4)))
        ch, _ = tpa.audit("H", t, honest.commit(t, range(4)))
        assert ch.cred.integrity_ok
        if t == 1:
            assert cl.cred.integrity_ok
        elif t == 2:
            assert not cl.cred.integrity_ok and trl.info["fail"] in ("quality traps", "modality traps")
        else:
            assert not cl.cred.integrity_ok and trl.info["fail"].startswith("excluded since round 2")
    assert tpa.excluded["L"][0] == 2 and "H" not in tpa.excluded


def test_pdp_failure_does_not_exclude():
    pp = pdp.setup(SLICE_BYTES)
    cfg = policy.PolicyConfig(c_max=4, c_min=4, cq_max=2, cq_min=2, trust_streak=10 ** 6)
    tpa = AuditService(pp, cfg, seed=2, recheck=0, scorer=ScorePool(procs=1))
    x, pats = _slices(3)
    h = HospitalNode("H", x, pats)
    tpa.register(h, h.enroll(pp), n_pool=2)
    h.local_override = {i: np.zeros_like(x[i]) for i in range(4)}      # round 1: all local data modified -> PDP fails
    c1, tr1 = tpa.audit("H", 1, h.commit(1, range(4)))
    assert not c1.cred.integrity_ok and tr1.info["fail"] == "pdp"
    h.local_override = {}                                               # data restored -> the next round passes
    c2, _ = tpa.audit("H", 2, h.commit(2, range(4)))
    assert c2.cred.integrity_ok and "H" not in tpa.excluded


def test_simulated_protocol_records_first_catch():
    import strategies as S
    p = S.FullProtocol(scenario="S1", seed=3, sites=["CS", "DU", "FG", "HT"], param_keys=set(), clean_eval=None, liar=("HT", 0.95))
    first = None
    for r in range(1, 30):
        ok, q, c = p.audit("HT", r)
        if not ok and first is None:
            first = r
    assert first == 1 and p.excluded["HT"] == (1, "replica consistency check detected a tampered decryption")   # identical replicas: detected by the first audit

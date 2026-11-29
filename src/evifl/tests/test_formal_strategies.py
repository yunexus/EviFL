"""Aggregation strategies of the formal experiments (fl/strategies.py). No GPU needed.

  1 quality_of(drop=None) equals quality_v2.sampled_quality exactly; dropping a dimension equals the min without that
    sub-score (completeness fixed at 1)
  2 fltrust_combine: trust score = max(0, cos), computed on the trainable parameters only; updates are scaled to |g0| and
    weighted by the trust scores; BatchNorm statistics are weighted by the trust scores; if all directions are opposite,
    None is returned (the previous round is kept)
  3 krum_f: n = 4 -> 0, 6 -> 1, 9 -> 3
  4 audit part of FullProtocol (adaptive audit + quality score + false reports): after a checkpoint, restoring into a new
    object and continuing gives bitwise the same result as an uninterrupted run
  5 false reports: the detected fraction is close to 1 - 1/(1 + number of traps); self-reporting methods accept them as is
Run: python -m pytest tests/test_formal_strategies.py -v
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
SRC = Path(__file__).resolve().parents[2]
from audit.calibration import load_config, tolerant_bounds  # noqa: E402
from quality_v2 import qcache, sample_index, sampled_quality  # noqa: E402
from score import SUBS, ratios, sub_scores  # noqa: E402
import strategies as S  # noqa: E402

SITES = ["CS", "DU", "FG", "HT"]


def test_quality_of_matches_v2():
    d = qcache("S2", "FG")
    for cq in (20, 35, 50):
        ref = tolerant_bounds(load_config(), cq)
        for r in (1, 7, 30):
            idx = sample_index(0, r, "FG", len(d["pid"]), cq)
            assert S.quality_of(d, idx, ref) == sampled_quality(d, idx, ref)
            f = ratios(*(d[k][idx].mean() for k in S.KEYS))
            sub = sub_scores(f, ref)
            comp = np.mean([d["comp_of"][p] for p in sorted(set(d["pid"][idx].tolist()))])
            for drop in SUBS:
                assert S.quality_of(d, idx, ref, drop) == pytest.approx(comp * min(float(sub[k]) for k in SUBS if k != drop), abs=0)
            assert S.quality_of(d, idx, ref, "completeness") == min(float(sub[k]) for k in SUBS)


def _state(w, bn):
    return {"w": torch.tensor(w, dtype=torch.float32), "bn.running_mean": torch.tensor(bn, dtype=torch.float32),
            "bn.num_batches_tracked": torch.tensor(10)}


def test_fltrust_combine():
    g = _state([0.0, 0.0], [0.0])
    server = _state([1.0, 0.0], [0.0])                      # g0 = (1, 0), |g0| = 1
    clients = {"A": _state([2.0, 0.0], [1.0]),             # cos = 1 -> TS 1, scaled to (1, 0)
               "B": _state([1.0, 1.0], [3.0]),             # cos = 1/sqrt(2), scaled to (1/sqrt(2), 1/sqrt(2))
               "C": _state([-5.0, 0.0], [100.0])}          # cos = -1 -> TS 0, no effect
    new, ts = S.fltrust_combine(g, clients, server, {"w"})
    assert ts["A"] == pytest.approx(1.0) and ts["B"] == pytest.approx(2 ** -0.5) and ts["C"] == 0.0
    tot = 1 + 2 ** -0.5
    exp = (np.array([1.0, 0.0]) + 2 ** -0.5 * np.array([2 ** -0.5, 2 ** -0.5])) / tot
    assert np.allclose(new["w"].numpy(), exp, atol=1e-6)
    assert new["bn.running_mean"].item() == pytest.approx((1.0 + 2 ** -0.5 * 3.0) / tot, rel=1e-6)
    assert new["bn.num_batches_tracked"].item() == 10
    none, _ = S.fltrust_combine(g, {"C": clients["C"]}, server, {"w"})
    assert none is None


def test_krum_f():
    assert [S.krum_f(n) for n in (4, 6, 9)] == [0, 1, 3]


def _proto(**kw):
    return S.FullProtocol(scenario="S1", seed=3, sites=SITES, param_keys=set(), clean_eval=None, **kw)


def _run(p, rounds):
    out = []
    for r in rounds:
        for s in SITES:
            ok, q, c_q = p.audit(s, r)
            out.append((r, s, ok, q, c_q, p.smoother.update(s, q) if ok else None))
    return out


@pytest.mark.parametrize("kw", [{}, {"liar": ("HT", 0.95)}, {"adaptive": False, "drop": "noise"}])
def test_resume_is_bitwise_identical(kw):
    whole = _run(_proto(**kw), range(1, 21))
    a = _proto(**kw)
    first = _run(a, range(1, 9))
    st = pickle.loads(pickle.dumps(a.resume_state()))
    b = _proto(**kw)
    b.load_resume_state(st)
    assert first + _run(b, range(9, 21)) == whole


def test_adaptive_reduces_cq():
    out = _run(_proto(), range(1, 31))
    cqs = [c for r, s, ok, q, c, _ in out if s == "CS"]
    assert cqs[0] == 50 and min(cqs) < 50          # fewer draws or no scoring once trust has grown


def test_liar():
    out = _run(_proto(liar=("HT", 0.95)), range(1, 201))
    tried = [(ok, q) for r, s, ok, q, c, _ in out if s == "HT" and c > 0]
    assert tried and all(not ok for ok, _ in tried)              # identical replicas: a false report is caught every time
    sr = _run(_proto(self_report=True, liar=("HT", 0.95)), range(1, 3))
    assert all(q == 0.95 for r, s, ok, q, c, _ in sr if s == "HT")
    assert all(ok for r, s, ok, q, c, _ in sr)                  # self-reporting methods do not verify and always "pass"


def test_spot_draw_rate_and_determinism():
    import strategies as S
    draws = [S.spot_drawn(seed, r, site) for seed in range(20) for r in range(1, 51) for site in ("CS", "DU", "FG", "HT")]
    assert 0.08 < sum(draws) / len(draws) < 0.12
    assert S.spot_drawn(3, 10, "HT") is True and S.spot_drawn(3, 10, "HT") == S.spot_drawn(3, 10, "HT")


def test_spot_vrf_rate_and_binding():
    """New spot-check rule: fraction about p; deterministic; depends on the committed update hash (changing the submission gives an independent new draw)."""
    import strategies as S
    d1, d2 = b"\x01" * 32, b"\x02" * 32
    draws = [S.spot_vrf(0, r, s, d1) for r in range(1, 101) for s in ("CS", "DU", "FG", "HT")]
    assert 0.05 < sum(draws) / len(draws) < 0.15
    assert all(S.spot_vrf(0, r, "HT", d1) == S.spot_vrf(0, r, "HT", d1) for r in range(1, 30))
    diff = sum(S.spot_vrf(0, r, "HT", d1) != S.spot_vrf(0, r, "HT", d2) for r in range(1, 201))
    assert diff > 0                                        # the draw is bound to the submitted content
    pub = [S.spot_drawn(0, r, "HT") for r in range(1, 201)]
    vrf = [S.spot_vrf(0, r, "HT", d1) for r in range(1, 201)]
    assert pub != vrf                                      # differs from the old rule that uses only the public seed

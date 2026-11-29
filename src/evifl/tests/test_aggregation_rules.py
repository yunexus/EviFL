"""Tests of audit/aggregation_rules.py: floor rule and behaviour-consistency check after down-weighting. Run: python -m pytest tests/test_aggregation_rules.py -v"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from audit.aggregation_rules import ConsistencyTracker, loo_similarity, should_skip_update  # noqa: E402
from audit.fs_weighting import weight  # noqa: E402


def skip(q, n=None):
    """Compute the weights with the actual FS weighting formula and call the floor rule (n defaults to 100 slices per hospital)."""
    n = n or {s: 100 for s in q}
    return should_skip_update(q, {s: weight(n[s], q[s]) for s in q}, 0.83)[0]


def test_fallback_when_too_few_or_low_quality():
    assert skip({"HT": 0.43})                                               # only 1 hospital left
    assert skip({})
    assert skip({"A": 0.5, "B": 0.6})                                       # weighted mean quality score below the floor
    assert not skip({"A": 0.9, "B": 0.95, "C": 1.0})
    # M2 round 2: DU, FG normal, HT an honest low-quality hospital. The plain mean 0.789 is below the floor, but HT is already down-weighted; weighted mean 0.917 -> not triggered
    q = {"DU": 0.939657, "FG": 1.0, "HT": 0.426048}
    assert sum(q.values()) / 3 < 0.83 and not skip(q, {"DU": 1466, "FG": 505, "HT": 796})


def test_loo_similarity_excludes_self():
    u = {"A": np.array([1.0, 0.0]), "B": np.array([1.0, 0.0]), "C": np.array([-1.0, 0.0])}
    s = loo_similarity(u)
    assert abs(s["C"] + 1.0) < 1e-9                                         # C points opposite to the mean of A and B
    assert abs(s["A"]) < 1e-9                                               # A against (B + C)/2 = zero vector -> similarity 0
    assert loo_similarity({"A": np.ones(3)}) == {}                          # no comparison possible with only 1 hospital


def test_penalty_needs_two_low_rounds_in_three_and_high_quality():
    tk = ConsistencyTracker(sim_thr=0.2, q_floor=0.83)
    assert tk.update({"A": 0.1}, {"A": 1.0})["A"] == 0.0                   # first low value: no penalty
    assert tk.update({"A": 0.5}, {"A": 1.0})["A"] == 0.0                   # normal
    p = tk.update({"A": 0.0}, {"A": 1.0})["A"]                              # second low value within 3 rounds: penalty
    assert abs(p - 0.2) < 1e-12
    tk2 = ConsistencyTracker(sim_thr=0.2, q_floor=0.83)
    tk2.update({"B": 0.1}, {"B": 0.5})
    assert tk2.update({"B": 0.0}, {"B": 0.5})["B"] == 0.0                  # quality score below the floor: already down-weighted, no further penalty

"""Tests of contribution detection (audit/contribution.py). Run: python -m pytest tests/test_contribution.py -v"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from audit.contribution import ContributionTracker, loo_contributions, weighted_average  # noqa: E402


def _states():
    return {s: {"w": torch.full((3,), float(v)), "n": torch.tensor(v, dtype=torch.long)}
            for s, v in (("A", 1), ("B", 2), ("C", 6))}


def test_weighted_average():
    st = _states()
    avg = weighted_average(st, {"A": 1, "B": 1, "C": 2}, ["A", "B", "C"])
    assert torch.allclose(avg["w"], torch.full((3,), (1 + 2 + 12) / 4))
    assert avg["n"].dtype == torch.long and int(avg["n"]) == 4                      # integer buffers are rounded (3.75 -> 4)
    assert torch.allclose(weighted_average(st, {"A": 1, "B": 3, "C": 9}, ["A", "B"])["w"], torch.full((3,), 1.75))


def test_loo_contributions_sign():
    """Dice function = -|w - 2| (the closer to 2 the better): removing the "bad" hospital C improves it -> negative contribution of C."""
    st = _states()
    w = {"A": 1, "B": 1, "C": 1}
    full = weighted_average(st, w, ["A", "B", "C"])
    dice = lambda s: {"p": -abs(float(s["w"][0]) - 2.0)}
    d_full, d_loo, c = loo_contributions(full, st, w, dice)
    assert d_full == pytest.approx(-1.0)
    assert c["C"] < 0 < c["A"] and c["B"] > 0
    assert c["C"] == pytest.approx(d_full - d_loo["C"])
    assert loo_contributions(full, {"A": st["A"]}, w, dice)[2] == {}                # not computed with fewer than 2 hospitals


def test_tracker_two_of_three_and_quality_floor():
    tr = ContributionTracker(contrib_thr=-0.01, q_floor=0.8)
    q = {"A": 0.9, "B": 0.5}
    assert tr.update({"A": -0.02, "B": -0.02}, q) == {"A": False, "B": False}      # first low value: not flagged
    assert tr.update({"A": 0.01, "B": -0.02}, q) == {"A": False, "B": False}
    assert tr.update({"A": -0.05, "B": -0.02}, q) == {"A": True, "B": False}       # A: low in 2 of 3 rounds; B has a quality score below the floor and is not flagged
    st = tr.state()
    tr2 = ContributionTracker(-0.01, 0.8)
    tr2.load(st)
    assert tr2.update({"A": -0.03}, q) == {"A": True}                              # same rule after restoring from the checkpoint
    assert tr.update({"A": 0.02}, q)["A"] is False

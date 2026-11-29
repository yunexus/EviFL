"""Contribution detection at the server: leave-one-out Dice of the global model on the reference set.

Definition
  The global model M actually aggregated in this round (all admitted hospitals) has Dice D_full on the reference set;
  removing hospital i and renormalising the others with their aggregation weights gives M_{-i} with Dice D_{-i};
  contribution contrib_i = D_full - D_{-i}. A negative contribution means that including the hospital makes the model
  worse on the reference set. Dice is the per-patient 3D Dice averaged over the reference patients (as on the test
  set); only the reference set is used, never the test set.
Flagging rule (same form as the consistency check)
  smoothed quality score >= q_floor, but a contribution below contrib_thr in at least NEED = 2 of the last WINDOW = 3
  rounds -> flagged "quality inconsistent with contribution", which triggers forensics (replay of the local training,
  audit/replay.py). contrib_thr is the 5th percentile of the contributions in attack-free runs, reported together with
  the false-flag rate (tools/calibrate_rules.py --part contrib).
Logging and flagging only: the aggregation weights are not changed, so training results with and without this module
are bitwise identical.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import torch

WINDOW, NEED = 3, 2


def weighted_average(states: dict, weights: dict, names) -> dict:
    """Weighted mean of {hospital: state_dict} over the hospitals in names (float64 accumulation, cast back; integer buffers are rounded)."""
    total = float(sum(weights[s] for s in names))
    out = {}
    for k in states[names[0]]:
        acc = sum(states[s][k].to(torch.float64) * (weights[s] / total) for s in names)
        ref = states[names[0]][k]
        out[k] = acc.round().to(ref.dtype) if not ref.is_floating_point() else acc.to(ref.dtype)
    return out


def loo_contributions(full_state: dict, states: dict, weights: dict, dice_fn) -> tuple[float, dict, dict]:
    """Returns (D_full, {hospital: D_{-i}}, {hospital: contribution}). dice_fn(state) -> {patient: Dice}. Empty with fewer than 2 hospitals."""
    names = sorted(states)
    if len(names) < 2:
        return float("nan"), {}, {}
    d_full = float(np.mean(list(dice_fn(full_state).values())))
    d_loo, contrib = {}, {}
    for s in names:
        others = [o for o in names if o != s]
        d_loo[s] = float(np.mean(list(dice_fn(weighted_average(states, weights, others)).values())))
        contrib[s] = d_full - d_loo[s]
    return d_full, d_loo, contrib


class ContributionTracker:
    """Flag if the contribution was below contrib_thr in NEED of the last WINDOW rounds and the smoothed quality score >= q_floor."""

    def __init__(self, contrib_thr: float, q_floor: float, window: int = WINDOW, need: int = NEED):
        self.thr, self.q_floor, self.need = contrib_thr, q_floor, need
        self.hist = defaultdict(lambda: deque(maxlen=window))

    def update(self, contrib: dict, smoothed_q: dict) -> dict:
        """-> {hospital: flagged}."""
        flags = {}
        for s, v in contrib.items():
            low = v < self.thr
            self.hist[s].append(low)
            flags[s] = bool(low and sum(self.hist[s]) >= self.need and smoothed_q.get(s, 0.0) >= self.q_floor)
        return flags

    def state(self) -> dict:
        return {s: list(h) for s, h in self.hist.items()}

    def load(self, st: dict):
        for s, h in st.items():
            self.hist[s].extend(h)


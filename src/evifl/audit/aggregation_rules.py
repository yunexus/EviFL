"""Two aggregation rules of the federated server; parameters frozen in config/aggregation_rules*.json before the experiments.

1 Floor rule: if fewer than MIN_ADMITTED (= 2) hospitals are admitted in this round, or the mean quality score of the
  admitted hospitals (smoothed values) weighted by the aggregation weights is below q_floor, the global model is not
  updated and the previous one is kept. The weighted mean measures the data quality actually used by the aggregated
  model: honest low-quality hospitals are already down-weighted and should not stall a whole round (with a plain mean
  the rule fired in every round of attack-free noise scenarios, with the weighted mean in none). With a single admitted
  hospital its normalised weight would be 1 and it alone would decide the model. q_floor is the lowest score a normal
  hospital can obtain under the actual scoring procedure: on attack-free data, repeated sampled scoring of every
  hospital with the smallest sample size c_q = 20; the minimum is taken (tools/calibrate_rules.py). No test Dice is used.
2 Consistency check of the updates
  update vectors contain trainable parameters only (BatchNorm statistics make up more than 99.98% of the norm and
  would drive the similarity towards -1); each admitted hospital's update is compared with the mean update of the
  other admitted hospitals (cosine similarity); only admitted hospitals are checked (rejected updates are not used
  anyway); no penalty for a single round: the similarity must be below sim_thr in at least NEED of the last WINDOW
  rounds and the hospital's smoothed quality score must be >= q_floor (low-scoring hospitals are already
  down-weighted; the check targets "high quality score but anomalous update"); penalty = sim_thr - similarity of the
  round. sim_thr is the 5th percentile of the similarities in attack-free runs, reported with its false-flag rate
  (tools/calibrate_rules.py).
"""
from __future__ import annotations

import json
from collections import defaultdict, deque

import numpy as np

import paths

from config_paths import DATASET   # noqa: E402
# thresholds are calibrated per dataset: LGG uses aggregation_rules.json, the other datasets aggregation_rules_<dataset>.json (tools/calibrate_rules.py)
# africa and the combined federation (brats_africa) use the BraTS 2021 thresholds: calibrated on data including the African hospitals, their real lower quality would count as normal and could no longer be tested
RULES_DATASET = {"brats_africa": "brats2021", "africa": "brats2021"}.get(DATASET, DATASET)
RULES_FILE = paths.CONFIG / ("aggregation_rules.json" if DATASET == "lgg" else f"aggregation_rules_{RULES_DATASET}.json")
MIN_ADMITTED = 2
WINDOW, NEED = 3, 2


def load_rules() -> dict:
    return json.loads(RULES_FILE.read_text(encoding="utf-8"))


def should_skip_update(admitted_q: dict, weights: dict, q_floor: float, min_admitted: int = MIN_ADMITTED):
    """admitted_q: {admitted hospital: smoothed quality score}; weights: {admitted hospital: aggregation weight}. Returns (keep the previous global model, reason)."""
    if len(admitted_q) < min_admitted:
        return True, f"only {len(admitted_q)} hospitals admitted (< {min_admitted})"
    m = weighted_quality(admitted_q, weights)
    if m < q_floor:
        return True, f"weighted mean quality score of the admitted hospitals {m:.3f} < floor {q_floor:.3f}"
    return False, ""


def weighted_quality(admitted_q: dict, weights: dict) -> float:
    """Mean quality score weighted by the aggregation weights (weight = slices x max(smoothed score^2, 0.1))."""
    total = sum(weights[s] for s in admitted_q)
    return float(sum(admitted_q[s] * weights[s] for s in admitted_q) / total)


def loo_similarity(updates: dict) -> dict:
    """{hospital: update vector} -> {hospital: cosine similarity with the mean update of the other hospitals} (meaningful for at least 2 hospitals)."""
    names = list(updates)
    if len(names) < 2:
        return {}
    total = sum(updates.values())
    out = {}
    for s in names:
        u = updates[s]
        others = (total - u) / (len(names) - 1)
        out[s] = float(u @ others / (np.linalg.norm(u) * np.linalg.norm(others) + 1e-12))
    return out


class ConsistencyTracker:
    """Record for every hospital whether its similarity was low in the last WINDOW rounds (rounds in which it was admitted and checked); a penalty requires NEED of WINDOW."""

    def __init__(self, sim_thr: float, q_floor: float, window: int = WINDOW, need: int = NEED):
        self.sim_thr, self.q_floor, self.need = sim_thr, q_floor, need
        self.hist = defaultdict(lambda: deque(maxlen=window))

    def update(self, sims: dict, smoothed_q: dict) -> dict:
        """sims: similarities of the admitted hospitals in this round; smoothed_q: their smoothed quality scores -> {hospital: penalty} (0 if not triggered)."""
        pen = {}
        for s, v in sims.items():
            low = v < self.sim_thr
            self.hist[s].append(low)
            trig = low and sum(self.hist[s]) >= self.need and smoothed_q.get(s, 0.0) >= self.q_floor
            pen[s] = (self.sim_thr - v) if trig else 0.0
        return pen

"""Aggregation weights at the federated server: exponential smoothing of the signed quality scores, weighting by the smoothed value.

Why smoothing: the auditor scores only c_q slices per round, so single-round scores fluctuate; weighting with them
directly would make the weights jitter. Exponential smoothing over rounds acts like a weighted mean of the recent
rounds (with c_q = 50 it reduces the round-to-round standard deviation of the weight shares by about 60%).

Rules
  new signed quality score Q:             smoothed <- ETA * smoothed + (1 - ETA) * max(0, Q - penalty)
  not scored in this round (Q empty):     keep the previous smoothed value; with a penalty in this round,
                                          smoothed <- max(0, smoothed - (1 - ETA) * penalty)
  aggregation weight = slices x max(smoothed^2, FLOOR)
  ETA = 0.7, the same as the smoothing of the auditor's reputation (crypto/policy.py); gamma = 2 and FLOOR = 0.1.
  The penalty (consistency check) is computed by the server and deducted here; the credential format is unchanged and
  the server uses only the original Q signed by the auditor.
Initial value: when a hospital obtains its first certified Q, the smoothed value is set to this Q (instead of starting
  at 0.5 like the reputation, which would push all hospitals to the weight floor in the first rounds).
Rejected rounds: a hospital whose credential fails has weight 0 in this round and its smoothed value is not updated.
"""
from __future__ import annotations

ETA = 0.7
GAMMA = 2.0
FLOOR = 0.1


class QualitySmoother:
    def __init__(self, eta: float = ETA):
        self.eta = eta
        self.value: dict[str, float] = {}

    def update(self, name: str, q: float | None, penalty: float = 0.0) -> float | None:
        """Update the smoothed value with the signed quality score of this round (possibly None) and the penalty; returns the new value (None while no certified score exists)."""
        prev = self.value.get(name)
        if q is not None:
            target = max(0.0, q - penalty)
            self.value[name] = target if prev is None else self.eta * prev + (1 - self.eta) * target
        elif penalty > 0 and prev is not None:
            self.value[name] = max(0.0, prev - (1 - self.eta) * penalty)
        return self.value.get(name)


def weight(n_examples: int, smoothed: float) -> float:
    """Aggregation weight = slices x max(smoothed^gamma, FLOOR)."""
    return n_examples * max(smoothed ** GAMMA, FLOOR)

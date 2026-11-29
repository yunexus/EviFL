"""Adaptive auditing: the audit intensity of each hospital follows its reputation.

Full-intensity auditing of every hospital in every round (PDP on c = 460 blocks, quality scoring of c_q = 50 slices)
is the most expensive. Hospitals that behave well for a long time are spot-checked on fewer blocks and scored only
every few rounds; after an audit failure or a clear drop of reputation, full intensity is restored at once.

Rules
  reputation in [0,1]: exponential smoothing after every quality scoring, rep <- eta*rep + (1-eta)*(score - penalty)
  clean_streak: incremented when integrity passes and the reputation does not drop sharply
  trust in [0,1]: positive only with a long enough clean streak and a high enough reputation; trust = 0 means full intensity
  PDP sample size c decreases linearly with trust within [c_min, c_max]; with c_min = 230, 1% corruption is detected
    in a single round with probability about 90%
  quality scoring: always if trust = 0; hospitals with trust > 0 are scored at least every max_score_interval rounds and
    additionally at random with probability spot_prob
  any integrity failure resets reputation and streak -> back to full intensity
Defaults: c = 460, c_q = 50.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def detect_prob(rho: float, c: int) -> float:
    """Probability that c randomly drawn blocks contain at least one corrupted block for a corrupted fraction rho: 1 - (1 - rho)^c."""
    return 1.0 - (1.0 - rho) ** c


def samples_for(rho: float, target: float) -> int:
    """Smallest number of blocks reaching the detection probability target."""
    return math.ceil(math.log(1.0 - target) / math.log(1.0 - rho))


@dataclass
class PolicyConfig:
    c_max: int = 460            # 99% detection for 1% corruption
    c_min: int = 230            # about 90% single-round detection for 1% corruption
    cq_max: int = 50
    cq_min: int = 20
    max_score_interval: int = 3 # trusted hospitals: quality scoring at least every 3 rounds
    spot_prob: float = 0.2      # ... plus random scoring with probability 20% in every round
    trust_streak: int = 3       # clean rounds needed before the audit intensity is lowered
    rep_threshold: float = 0.6  # reputation needed to count as trusted
    eta: float = 0.7            # smoothing coefficient of the reputation (larger = more weight on history)
    drop_alarm: float = 0.15    # a single drop of the reputation larger than this triggers full-intensity auditing


@dataclass
class ClientState:
    reputation: float = 0.5
    clean_streak: int = 0
    rounds_since_score: int = 10**9   # initially treated as not scored for a long time, so the first round is always scored
    history: list = field(default_factory=list)


@dataclass(frozen=True)
class AuditPlan:
    c: int                      # number of PDP blocks
    c_q: int                    # number of slices for quality scoring (0 = not scored in this round)
    trust: float                # 0 = full intensity, 1 = lightest auditing


class AdaptivePolicy:
    def __init__(self, cfg: PolicyConfig | None = None, seed: int = 0):
        self.cfg = cfg or PolicyConfig()
        self.state: dict[str, ClientState] = {}
        self.rng = random.Random(seed)   # for random scoring; fixed seed for reproducibility

    def _st(self, client_id: str) -> ClientState:
        return self.state.setdefault(client_id, ClientState())

    def trust(self, client_id: str) -> float:
        """Trust = how far the reputation exceeds its threshold x how far the clean streak exceeds its threshold (both clipped to [0,1])."""
        st, cfg = self._st(client_id), self.cfg
        if st.clean_streak < cfg.trust_streak or st.reputation < cfg.rep_threshold:
            return 0.0
        by_rep = (st.reputation - cfg.rep_threshold) / (1.0 - cfg.rep_threshold)
        by_streak = min(1.0, (st.clean_streak - cfg.trust_streak + 1) / 5)
        return max(0.0, min(1.0, by_rep * by_streak))

    def plan(self, client_id: str, batch_size: int) -> AuditPlan:
        """Audit plan of a hospital for this round: number of PDP blocks and number of slices to score."""
        cfg, st = self.cfg, self._st(client_id)
        t = self.trust(client_id)
        c = round(cfg.c_max - (cfg.c_max - cfg.c_min) * t)
        must_score = t == 0.0 or st.rounds_since_score + 1 >= cfg.max_score_interval
        score = must_score or self.rng.random() < cfg.spot_prob
        c_q = round(cfg.cq_max - (cfg.cq_max - cfg.cq_min) * t) if score else 0
        c = min(c, batch_size)
        return AuditPlan(c=c, c_q=min(c_q, c), trust=t)

    def update(self, client_id: str, integrity_ok: bool, quality: float | None,
               penalty: float = 0.0) -> ClientState:
        """Update the reputation after an audit. quality in [0,1] (None if not scored); penalty from the consistency check of the server."""
        cfg, st = self.cfg, self._st(client_id)
        before = st.reputation
        if not integrity_ok:
            st.reputation, st.clean_streak = 0.0, 0
        else:
            if quality is not None:
                st.reputation = cfg.eta * st.reputation + (1 - cfg.eta) * max(0.0, quality - penalty)
            elif penalty > 0:
                st.reputation = max(0.0, st.reputation - (1 - cfg.eta) * penalty)
            st.clean_streak = 0 if before - st.reputation > cfg.drop_alarm else st.clean_streak + 1
        st.rounds_since_score = 0 if quality is not None else st.rounds_since_score + 1
        st.history.append((integrity_ok, quality, penalty, st.reputation))
        return st

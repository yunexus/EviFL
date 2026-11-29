"""Aggregation strategies of the federated runs: EviFL (full protocol), Krum and FLTrust.

EviFL (full protocol). In the training runs the quality score is computed on plaintext, which gives the same values
as the homomorphic computation; all other protocol steps are simulated in order:
  1 audit: adaptive auditing (crypto/policy.py) decides whether the hospital is scored in this round and how many
    slices (c_q); scoring = c_q training slices drawn by (seed, round, hospital), calibrated bounds + tolerance
    depending on c_q (audit/calibration.py) -> quality score Q
  2 admission at the server: valid credential -> smoothed quality score (audit/fs_weighting.py); hospitals without any
    certified score are not admitted yet
  3 consistency check (admitted hospitals, trainable parameters only): similarity < sim_thr in 2 of the last 3 rounds
    and smoothed score >= q_floor -> penalty on the smoothed score and on the auditor's reputation
    (audit/aggregation_rules.py)
  4 weight = slices x max(smoothed^2, 0.1); floor rule: fewer than 2 admitted hospitals or weighted mean score <
    q_floor -> the global model of the previous round is kept
  5 contribution detection on the reference set (audit/contribution.py): flagged -> simulated forensic replay. The
    verdict follows the facts: if the hospital did not train on its committed data in this round (attacker of a
    data-substitution run) -> "inconsistent", excluded from the next round on; otherwise "consistent", no effect
  6 random spot-check replay: each hospital is replayed with probability SPOT_P in each round, with the same verdicts
    as in step 5. It does not depend on the contribution signal, which reacts slowly to low-harm substitution. The
    draw is made only after the hospital's submission (signature-based draw, spot_vrf); spot_drawn is the seed-based
    draw that anyone can predict. Spot checks are simulated only in attack runs (attack is not None): honest hospitals
    are always "consistent" and aggregation is unchanged. The tee column then reads "spot-consistent" /
    "spot-inconsistent".
The rule thresholds come from config/aggregation_rules*.json (calibrated on attack-free runs).

Ablation and comparison switches
  quality=False   integrity audit only: quality score fixed at 1, other rules kept
  combo=True      combined variant: same weights followed by a weighted trimmed mean
  consistency=False / floor=False / adaptive=False   no consistency check / no weight floor (0.1 -> 0) / no adaptive
                  auditing (50 slices every round)
  drop=<sub-score>  the sub-score is left out of the quality score (brightness / contrast / sharpness / noise;
                  completeness is then fixed at 1)
  self_report=True  self-reported quality weighting, not verified (honest hospitals report the true quality score of
                  all their training slices)
  liar=(hospital, value)  misreporting: with self_report the value is accepted; under EviFL the hospital tampers with the
                  blinded decryption. The quality aggregate is decrypted as identical replicas (he/blind.py:prepare_copies):
                  changing the result requires changing all 1 + N_TRAPS replicas consistently with their own a, and
                  changing only one is always detected; adaptive guessing of a never escaped in our measurements, so the
                  misreport is simulated as always detected. Detected -> credential with integrity failure and the
                  hospital is not admitted in the remaining rounds (if only the current round were rejected, a cheater
                  could retry); undetected -> the misreported value is used
  attack=<attack specification> (attack_spec.py)  data-substitution runs: only used to give the verdicts of the
                  simulated forensic replay (the attack itself is implemented in the client)

FLTrust (Cao et al., NDSS 2021): root dataset = union of the hospitals' reference sets. In every round the server
trains 1 epoch from the global model with the hospitals' settings to obtain the reference update g0 (local_train with
hospital index 9 for the server; its random state also depends only on (seed, round)). Trainable parameters only:
trust score TS_i = max(0, cos(g_i, g0)); hospital updates are rescaled to |g0| and averaged with weights TS; BatchNorm
statistics are averaged with weights TS. If all TS are 0, the previous global model is kept.

Resuming: all stateful parts (smoothed scores, adaptive auditing, consistency and contribution histories, exclusion
list) are checkpointed (fl_runner.run_rounds), so resumed runs are bitwise identical.
"""
from __future__ import annotations

import csv
import os
import dataclasses
import hashlib
from collections import deque

import numpy as np
import torch
from flwr.app import Array, ArrayRecord
from flwr.serverapp.strategy import FedAvg, Krum
from flwr.serverapp.strategy.multikrum import select_multikrum
from flwr.serverapp.strategy.strategy_utils import aggregate_arrayrecords

from audit.aggregation_rules import ConsistencyTracker, load_rules, loo_similarity, should_skip_update
from audit.calibration import load_config, tolerant_bounds
from audit.contribution import ContributionTracker, loo_contributions
from audit.fs_weighting import FLOOR, GAMMA, QualitySmoother
from crypto.policy import AdaptivePolicy, ClientState
from fl_runner import Resumable
from local_train import state_hash
from quality_strategy import weighted_trimmed_mean
from quality_v2 import CQ, KEYS, label_part, lcache, qcache, sample_index
from audit.label_calibration import load_label_config
from attack_spec import active as attack_active
from score import SUBS, ratios, sub_scores

N_TRAPS = 4                       # additional identical replicas in the quality aggregation (default of audit/full_audit.py; 1 + N_TRAPS replicas in total)
PROTO_HEADER = ["round", "site", "admitted", "why", "c_q", "Q", "smoothed", "sim", "penalty", "weight_share",
                "contrib", "flag", "tee", "skip"]


def quality_of(d: dict, idx, ref, drop: str | None = None) -> float:
    """Quality score of the drawn slices = modality completeness x min(4 image sub-scores); the sub-score in drop is left out (drop=None gives quality_v2.sampled_quality)."""
    f = ratios(*(d[k][idx].mean() for k in KEYS))
    comp = 1.0 if drop == "completeness" else float(np.mean([d["comp_of"][p] for p in sorted(set(d["pid"][idx].tolist()))]))
    sub = sub_scores(f, ref)
    return float(comp * min(float(sub[k]) for k in SUBS if k != drop))


def flat(record_or_state, keys) -> np.ndarray:
    get = (lambda k: record_or_state[k].numpy()) if isinstance(record_or_state, ArrayRecord) else \
        (lambda k: record_or_state[k].detach().cpu().numpy())
    return np.concatenate([get(k).astype(np.float64).ravel() for k in keys])


def _hist_state(tracker) -> dict:
    return {s: list(h) for s, h in tracker.hist.items()}


def _hist_load(tracker, st: dict):
    for s, h in st.items():
        tracker.hist[s] = deque(h, maxlen=tracker.hist[s].maxlen)


SPOT_P = float(os.environ.get("PFL_SPOT_P", "0.10"))   # can be changed with an environment variable for supplementary experiments (PFL_SPOT_P=0: contribution detection only)


def spot_drawn(seed: int, server_round: int, site: str, p: float = SPOT_P) -> bool:
    """Seed-based draw (public seed only, predictable; kept for the comparison of draw rules, PFL_SPOT_RULE=public)."""
    h = hashlib.sha256(f"SPOT|{seed}|{server_round}|{site}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64 < p


SPOT_RULE = os.environ.get("PFL_SPOT_RULE", "vrf")          # default: the signature-based draw, computable only after the submission
_AUDITOR_SECRET = None


def _auditor_sk(seed: int) -> int:
    """The auditor's VRF secret key (simulated): derived from a secret file read only on the server side and the seed; hospital code cannot obtain it."""
    global _AUDITOR_SECRET
    if _AUDITOR_SECRET is None:
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "auditor_secret.bin")
        if not os.path.exists(f):
            with open(f, "wb") as fh:
                fh.write(os.urandom(32))
        _AUDITOR_SECRET = open(f, "rb").read()
    from crypto import pdp
    return int.from_bytes(hashlib.sha256(_AUDITOR_SECRET + str(seed).encode()).digest(), "big") % pdp.R_ORDER


def spot_vrf(seed: int, server_round: int, site: str, update_digest: bytes, p: float = SPOT_P) -> bool:
    """Signature-based draw: the auditor computes a unique signature (BLS-VRF) on (hospital, round, hash of the update submitted in this round), which decides the spot check.
    Hospitals cannot obtain the signature before submitting and cannot probe it by changing their submission (the signature is deterministic and unique, and anyone can verify it with the auditor's public key)."""
    from crypto import pdp_ext
    nonce, _ = pdp_ext.vrf_sign(_auditor_sk(seed), site, server_round, b"SPOT" + update_digest)
    h = hashlib.sha256(b"SPOT-DRAW" + nonce).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64 < p


class FullProtocol(Resumable, FedAvg):
    def __init__(self, *, scenario, seed, sites, param_keys, clean_eval, log_path=None,
                 quality=True, combo=False, beta=0.25, consistency=True, floor=True, adaptive=True, drop=None,
                 self_report=False, liar=None, attack=None, label=True, detect="full", floorfix=False, **kwargs):
        super().__init__(**kwargs)
        assert drop in (None, "completeness") + SUBS, drop
        self.sites, self.seed, self.param_keys, self.clean_eval, self.log_path = sites, seed, param_keys, clean_eval, log_path
        self.opt = dict(quality=quality, combo=combo, beta=beta, consistency=consistency, floor=floor, adaptive=adaptive,
                        drop=drop, self_report=self_report, label=label, detect=detect, floorfix=floorfix)
        # detect = full (contribution detection + random spot checks) / spot (spot checks only, i.e. TrustFL-style verification of training) / none (training not verified);
        # floorfix: the floor rule uses the smoothed score without the consistency penalty (exploratory variant against the late non-update rounds)
        assert detect in ("full", "spot", "none"), detect
        self.smoother_raw = QualitySmoother() if floorfix else None
        self.liar, self.attack = liar, attack
        self.data = {s: qcache(scenario, s) for s in sites}
        # label sub-score: Q = min(image Q, kappa * q_lab); label=False is the variant without it (ours_nolabel)
        self.ldata = {s: lcache(scenario, s) for s in sites} if label else {}
        self.lcfg = load_label_config() if label else None
        self.label_log = (os.path.join(os.path.dirname(log_path), "label_log.csv") if (label and log_path) else None)
        if self.label_log and not os.path.exists(self.label_log):
            with open(self.label_log, "w") as f:
                f.write("round,site,c_q,q_lab,kappa,Q_image,Q\n")
        self.cfg = load_config()
        self._ref = {}
        self.rules = load_rules()
        self.smoother = QualitySmoother()
        self.policy = AdaptivePolicy(seed=seed)
        # calibration runs on a new dataset (check_v2) have no sim_thr / contrib_thr yet: use -inf, never penalise / flag (similarity and contribution are still logged)
        self.tracker = ConsistencyTracker(self.rules.get("sim_thr", float("-inf")), self.rules["q_floor"])
        self.contrib_tracker = ContributionTracker(self.rules.get("contrib_thr", float("-inf")), self.rules["q_floor"])
        self.excluded = {}                                       # {hospital: (round, reason)}: verdict inconsistent or tampered decryption detected; not admitted in the remaining rounds
        self.honest_q = {}

    # ---- resuming ----
    def resume_state(self):
        return {"smoother": dict(self.smoother.value),
                "policy": {s: dataclasses.asdict(st) for s, st in self.policy.state.items()},
                "policy_rng": self.policy.rng.getstate(),
                "consistency": _hist_state(self.tracker), "contrib": _hist_state(self.contrib_tracker),
                "excluded": dict(self.excluded),
                "smoother_raw": dict(self.smoother_raw.value) if self.smoother_raw is not None else None}

    def load_resume_state(self, s):
        self.smoother.value = dict(s["smoother"])
        self.policy.state = {k: ClientState(**v) for k, v in s["policy"].items()}
        self.policy.rng.setstate(s["policy_rng"])
        _hist_load(self.tracker, s["consistency"])
        _hist_load(self.contrib_tracker, s["contrib"])
        self.excluded = dict(s["excluded"])
        if self.smoother_raw is not None and s.get("smoother_raw") is not None:
            self.smoother_raw.value = dict(s["smoother_raw"])

    # ---- 1 audit ----
    def ref(self, c_q):
        if c_q not in self._ref:
            self._ref[c_q] = tolerant_bounds(self.cfg, c_q)
        return self._ref[c_q]

    def _with_label(self, site, rnd, q, idx, c_q):
        """Add the label sub-score on the same drawn idx (c_q slices); Q = min(Q, kappa*q_lab), kappa = mean modality completeness of the drawn patients (as in quality_of)."""
        if not self.opt["label"]:
            return q
        d = self.data[site]
        lidx = idx
        ql = label_part(self.ldata[site], lidx, self.lcfg, c_q)
        kap = 1.0 if self.opt["drop"] == "completeness" else float(np.mean([d["comp_of"][p] for p in sorted(set(d["pid"][idx].tolist()))]))
        qn = min(q, kap * ql)
        if self.label_log:
            with open(self.label_log, "a") as f:
                f.write(f"{rnd},{site},{len(lidx)},{ql:.6f},{kap:.6f},{q:.6f},{qn:.6f}\n")
        return qn

    def _true_q(self, site, rnd, c_q):
        d = self.data[site]
        idx = sample_index(self.seed, rnd, site, len(d["pid"]), c_q)
        return self._with_label(site, rnd, quality_of(d, idx, self.ref(c_q), self.opt["drop"]), idx, c_q)

    def audit(self, site, rnd):
        """-> (integrity passed, quality score or None, c_q)."""
        n = len(self.data[site]["pid"])
        if self.opt["self_report"]:
            if self.liar and site == self.liar[0]:
                return True, float(self.liar[1]), 0
            if site not in self.honest_q:
                self.honest_q[site] = self._with_label(site, None, quality_of(self.data[site], np.arange(n), self.ref(CQ), self.opt["drop"]),
                                                       np.arange(n), CQ)
            return True, self.honest_q[site], 0
        c_q = self.policy.plan(site, batch_size=n).c_q if self.opt["adaptive"] else CQ
        if c_q == 0:
            ok, q = True, None
        elif self.liar and site == self.liar[0]:
            ok, q = False, None                                      # inconsistent identical replicas -> always detected
            self.excluded.setdefault(site, (rnd, "replica consistency check detected a tampered decryption"))
        else:
            ok, q = True, (self._true_q(site, rnd, c_q) if self.opt["quality"] else 1.0)
        self.policy.update(site, ok, q)
        return ok, q, c_q

    def weight(self, n, s):
        return n * max(s ** GAMMA, FLOOR if self.opt["floor"] else 0.0)

    def configure_train(self, server_round, arrays, config, grid):
        self._global = arrays
        return super().configure_train(server_round, arrays, config, grid)

    # ---- aggregation of a round ----
    def aggregate_train(self, server_round, replies):
        valid, _ = self._check_and_log_replies(replies, is_train=True)
        contents = {self.sites[int(m.content["metrics"]["site-index"])]: m.content for m in valid}
        info = {s: {"admitted": False, "why": "", "c_q": "", "Q": "", "sim": "", "penalty": 0.0, "contrib": "", "flag": False,
                    "tee": ""} for s in self.sites}
        kept = []
        for s in self.sites:                                     # 1 audit + 2 admission
            if s not in contents:
                info[s]["why"] = "no reply"
                continue
            if s in self.excluded:
                r0, why0 = self.excluded[s]
                info[s]["why"] = f"round {r0}: {why0}; excluded"
                continue
            if not update_matches_log(contents[s]):             # 0 update inconsistent with the training log -> rejected in this round
                info[s]["why"] = "update does not match training log"
                continue
            ok, q, c_q = self.audit(s, server_round)
            info[s].update(c_q=c_q, Q="" if q is None else round(q, 6))
            if not ok:
                info[s]["why"] = "integrity audit failed"
                continue
            if self.smoother_raw is not None:
                self.smoother_raw.update(s, q)
            if self.smoother.update(s, q) is None:
                info[s]["why"] = "no certified quality score yet"
                continue
            info[s].update(admitted=True, why="ok")
            kept.append(s)
        if len(kept) >= 2:                                       # 3 consistency check (when switched off, similarities are logged without penalty: needed to calibrate sim_thr on other datasets)
            g = flat(self._global, self.param_keys)
            sim = loo_similarity({s: flat(contents[s]["arrays"], self.param_keys) - g for s in kept})
            for s in kept:
                info[s]["sim"] = round(sim[s], 6)
            if self.opt["consistency"]:
                pen = self.tracker.update(sim, {s: self.smoother.value[s] for s in kept})
                for s, v in pen.items():
                    info[s]["penalty"] = round(v, 6)
                    if v > 0:
                        self.smoother.update(s, None, penalty=v)
                        self.policy.update(s, True, None, penalty=v)
        n = {s: int(contents[s]["metrics"]["num-examples"]) for s in kept}
        w = {s: self.weight(n[s], self.smoother.value[s]) for s in kept}        # 4 weights + floor rule
        qf = self.smoother_raw.value if self.smoother_raw is not None else self.smoother.value
        skip, why = should_skip_update({s: qf[s] for s in kept}, w, self.rules["q_floor"],
                                       self.rules["min_admitted"])
        arrays = None
        if not skip and sum(w.values()) <= 0:
            skip, why = True, "all admitted hospitals have weight 0"
        if not skip:
            if self.opt["combo"] and int(self.opt["beta"] * len(kept)) >= 1:
                cut = int(self.opt["beta"] * len(kept))
                arrays = ArrayRecord()
                for key in list(contents[kept[0]]["arrays"].keys()):
                    stack = np.stack([contents[s]["arrays"][key].numpy() for s in kept])
                    arrays[key] = Array(np.asarray(weighted_trimmed_mean(stack, [w[s] for s in kept], cut), dtype=stack.dtype))
            else:
                for s in kept:
                    contents[s]["metrics"]["fsweight"] = w[s]
                arrays = aggregate_arrayrecords([contents[s] for s in kept], "fsweight")
            states = {s: contents[s]["arrays"].to_torch_state_dict() for s in kept}     # 5 contribution detection + simulated forensic replay
            _, _, contrib = loo_contributions(arrays.to_torch_state_dict(), states, w, self.clean_eval.dice_of)
            flags = self.contrib_tracker.update(contrib, {s: self.smoother.value[s] for s in kept})
            if self.opt["detect"] != "full":
                flags = {}
            for s in kept:
                info[s].update(contrib=round(contrib.get(s, float("nan")), 6), flag=flags.get(s, False))
                if self.attack is None or self.opt["detect"] == "none":
                    spot = False                                   # replays of honest runs are always consistent and need not be executed in the simulation
                elif SPOT_RULE == "public":
                    spot = spot_drawn(self.seed, server_round, s)
                else:
                    spot = spot_vrf(self.seed, server_round, s, bytes.fromhex(state_hash(states[s])))
                if flags.get(s) or spot:
                    bad = self.attack is not None and attack_active(self.attack, s, server_round, seed=self.seed)
                    info[s]["tee"] = ("" if flags.get(s) else "spot-") + ("inconsistent" if bad else "consistent")
                    if bad:
                        self.excluded[s] = (server_round, "replay verdict: did not train on the committed data")
        total = sum(w.values()) or 1.0
        if self.log_path is not None:
            with open(self.log_path, "a", newline="") as f:
                wr = csv.writer(f)
                for s in self.sites:
                    i = info[s]
                    wr.writerow([server_round, s, i["admitted"], i["why"], i["c_q"], i["Q"],
                                 round(self.smoother.value.get(s, float("nan")), 6), i["sim"], i["penalty"],
                                 round(w[s] / total, 6) if s in w and not skip else 0.0, i["contrib"], i["flag"], i["tee"],
                                 why if skip else ""])
        used = [contents[s] for s in kept] or list(contents.values())
        if skip:
            return self._global, self.train_metrics_aggr_fn(used, self.weighted_by_key)
        return arrays, self.train_metrics_aggr_fn(used, self.weighted_by_key)


def update_matches_log(content) -> bool:
    """Check at the federated server: hash of the received local model = update hash in the training log submitted with the update and archived by the auditor.
    The replay compares its result with the update hash of the log; if this hash were not bound to the update the server actually aggregates, a hospital could submit A, write B in the log and escape.
    In honest runs both are computed from the same state and are always equal, so this check does not change any training result."""
    try:
        log = content["log"]
        logged = str(log["update-hash"])
    except KeyError:
        return False                                  # no training log submitted with the update: rejected
    return state_hash(content["arrays"].to_torch_state_dict()) == logged


def krum_f(n_clients: int) -> int:
    """Krum requires n >= 2f + 3: use the largest f allowed."""
    return max(0, (n_clients - 3) // 2)


class StrictKrum(Resumable, Krum):
    """If log_path is not None, the hospital selected in each round is logged (used by the identification statistics); aggregation is unchanged."""

    def __init__(self, *, sites=None, log_path=None, **kwargs):
        super().__init__(**kwargs)
        self.sites, self.log_path = sites, log_path

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        if self.log_path is not None:
            valid, _ = self._check_and_log_replies(replies, is_train=True)
            contents = [m.content for m in valid]
            chosen = select_multikrum(contents, num_malicious_nodes=self.num_malicious_nodes, num_nodes_to_select=self.num_nodes_to_select)
            with open(self.log_path, "a", newline="") as f:
                wr = csv.writer(f)
                for c in chosen:
                    wr.writerow([server_round, self.sites[int(c["metrics"]["site-index"])]])
        return super().aggregate_train(server_round, replies)


def fltrust_combine(global_state: dict, client_states: dict, server_state: dict, param_keys) -> tuple[dict | None, dict]:
    """-> (new global state_dict, or None if all TS are 0, {hospital: trust score}). Keys outside param_keys (BatchNorm statistics) are averaged with weights TS."""
    names = sorted(client_states)
    pk = [k for k in global_state if k in param_keys]
    g0 = flat(server_state, pk) - flat(global_state, pk)
    n0 = np.linalg.norm(g0)
    gi = {s: flat(client_states[s], pk) - flat(global_state, pk) for s in names}
    ts = {s: max(0.0, float(gi[s] @ g0 / (np.linalg.norm(gi[s]) * n0 + 1e-12))) for s in names}
    total = sum(ts.values())
    if total <= 0:
        return None, ts
    delta = sum(ts[s] * gi[s] * (n0 / (np.linalg.norm(gi[s]) + 1e-12)) for s in names) / total
    out, pos = {}, 0
    for k, v in global_state.items():
        if k in param_keys:
            size = v.numel()
            out[k] = (v.to(torch.float64) + torch.from_numpy(delta[pos:pos + size]).reshape(v.shape)).to(v.dtype)
            pos += size
        else:
            acc = sum(client_states[s][k].to(torch.float64) * (ts[s] / total) for s in names)
            out[k] = acc.round().to(v.dtype) if not v.is_floating_point() else acc.to(v.dtype)
    return out, ts


class FLTrust(Resumable, FedAvg):
    def __init__(self, *, sites, param_keys, root_images, root_masks, train_kw, seed, log_path=None, **kwargs):
        super().__init__(**kwargs)
        self.sites, self.param_keys, self.seed, self.log_path = sites, param_keys, seed, log_path
        self.root_images, self.root_masks, self.train_kw = root_images, root_masks, train_kw

    def configure_train(self, server_round, arrays, config, grid):
        self._global = arrays
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(self, server_round, replies):
        from local_train import local_train
        valid, _ = self._check_and_log_replies(replies, is_train=True)
        contents = {self.sites[int(m.content["metrics"]["site-index"])]: m.content for m in valid}
        g = self._global.to_torch_state_dict()
        server_state, _ = local_train(g, self.root_images, self.root_masks, seed=self.seed, server_round=server_round,
                                      site_index=9, device="cuda", where=f"FLTrust server round {server_round}", **self.train_kw)
        new, ts = fltrust_combine(g, {s: c["arrays"].to_torch_state_dict() for s, c in contents.items()}, server_state,
                                  self.param_keys)
        if self.log_path is not None:
            total = sum(ts.values()) or 1.0
            with open(self.log_path, "a", newline="") as f:
                wr = csv.writer(f)
                for s in self.sites:
                    wr.writerow([server_round, s, round(ts.get(s, 0.0), 6), round(ts.get(s, 0.0) / total, 6)])
        metrics = self.train_metrics_aggr_fn(list(contents.values()), self.weighted_by_key)
        return (self._global if new is None else ArrayRecord(new)), metrics

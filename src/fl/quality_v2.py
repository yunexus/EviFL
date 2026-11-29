"""Sampled quality weighting used by the federated runs: calibrated bounds + tolerance depending on c_q + exponential
smoothing at the server.

Every round the auditor draws c_q = 50 of each hospital's training slices and scores them; the bounds come from the
reference set (src/evifl/config/quality_calibration.json), widened by two standard errors for c_q
(src/evifl/audit/calibration.py); the server smooths the per-round quality scores exponentially (coefficient 0.7), and
weight = slices x max(smoothed^2, 0.1) (src/evifl/audit/fs_weighting.py). The sample is determined by
(training seed, round, hospital) and therefore reproducible. Here c_q is fixed at 50 (no adaptive auditing); the full
protocol with adaptive auditing is in strategies.py.

The 4 raw metrics of every training slice and the modality completeness of every patient (computed at 128x128) are
pre-computed and stored in work/cache/qcache_<scenario>_<hospital>.npz, so the server process never loads the images.
"""
import os
import sys
import zlib
from pathlib import Path

import numpy as np
from flwr.app import Array, ArrayRecord
from flwr.serverapp.strategy import FedAvg
from flwr.serverapp.strategy.strategy_utils import aggregate_arrayrecords

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "evifl"))
import paths  # noqa: E402,F401
from audit.calibration import load_config, tolerant_bounds   # noqa: E402
from dataset import ROOT, load_site_slices, load_split   # noqa: E402
from fl_runner import Resumable   # noqa: E402
import config_paths as CP  # noqa: E402  (paths: the data folder is read-only, products go to work/)
from degrade import apply_scenario   # noqa: E402
from audit.fs_weighting import QualitySmoother, weight   # noqa: E402
from quality import patient_completeness, quality_metrics   # noqa: E402
from score import quality_score, ratios   # noqa: E402

from quality_strategy import weighted_trimmed_mean   # noqa: E402

QSIZE = 128
CQ = 50
CACHE = CP.CACHE
KEYS = ("brightness", "contrast", "sharpness", "noise")
V2_HEADER = "round,site,n,Q,smoothed,weight,weight_share\n"


def qcache(scenario: str, site: str) -> dict:
    """Cache of the quality metrics of a hospital's training slices in a scenario: 4 raw metrics and patient of every slice, and the modality completeness of every patient."""
    f = CACHE / f"qcache_{scenario}_{site}.npz"
    if not f.exists():
        split = load_split()
        x, _ = load_site_slices(site, "train")
        train = sorted(split["clients"][site]["train"])
        pid = np.repeat(train, [split["patients"][p]["n_slices"] for p in train])
        x, _ = apply_scenario(scenario, site, x, pid)
        ms = [quality_metrics(i, QSIZE) for i in x]
        comp = np.array([patient_completeness(x[pid == p], QSIZE) for p in train])
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = CP.assert_not_in_data(f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz"))   # several runs may build the same cache at the same time: write a temporary file, then rename
        np.savez(tmp, **{k: np.array([m[k] for m in ms]) for k in KEYS}, pid=pid, patients=np.array(train), comp=comp)
        os.replace(tmp, f)
    with np.load(f) as z:
        d = {k: z[k] for k in z.files}
    d["comp_of"] = dict(zip(d["patients"].tolist(), d["comp"].tolist()))
    return d


def sample_index(seed: int, round_id: int, site: str, n: int, cq: int = CQ):
    """The auditor's sample of a hospital in a round (determined by training seed, round and hospital; reproducible)."""
    rng = np.random.default_rng(zlib.crc32(f"E00v2/{seed}/{round_id}/{site}".encode()))
    return rng.choice(n, min(cq, n), replace=False)


def sampled_quality(d: dict, idx, ref) -> float:
    """Quality score of the sampled slices: mean of the 4 metrics -> ratio features -> sub-scores; completeness = mean over the sampled patients."""
    f = ratios(*(d[k][idx].mean() for k in KEYS))
    comp = np.mean([d["comp_of"][p] for p in sorted(set(d["pid"][idx].tolist()))])
    return float(quality_score(f, ref, comp)[0])


class SampledSmoothedQuality(Resumable, FedAvg):
    """Every round: find the hospital by site-index -> score c_q sampled slices -> smoothing -> weight = n x max(smoothed^2, 0.1) -> weighted mean."""

    def __init__(self, scenario, seed, sites, log_path=None, **kwargs):
        super().__init__(**kwargs)
        self.sites, self.seed = sites, seed
        self.data = {s: qcache(scenario, s) for s in sites}
        self.ref = tolerant_bounds(load_config(), CQ)
        self.smoother = QualitySmoother()
        self.log_path = log_path

    def resume_state(self):
        return {"smoother": dict(self.smoother.value)}

    def load_resume_state(self, s):
        self.smoother.value = dict(s["smoother"])

    def _quality_weights(self, server_round, contents):
        """This round: sample and score every hospital -> smoothing -> write the weight into qweight of the MetricRecord. Returns the log rows."""
        rows = []
        for c in contents:
            m = c["metrics"]
            site = self.sites[int(m["site-index"])]
            d = self.data[site]
            assert len(d["pid"]) == int(m["num-examples"]), f"{site}: number of cached slices differs from the client"
            q = sampled_quality(d, sample_index(self.seed, server_round, site, len(d["pid"])), self.ref)
            s = self.smoother.update(site, q)
            m["qweight"] = weight(int(m["num-examples"]), s)
            rows.append((site, int(m["num-examples"]), q, s, m["qweight"]))
        if self.log_path is not None:
            total = sum(r[4] for r in rows)
            with open(self.log_path, "a") as f:
                for site, n, q, s, w in rows:
                    f.write(f"{server_round},{site},{n},{q:.6f},{s:.6f},{w:.3f},{w / total:.6f}\n")
        return rows

    def aggregate_train(self, server_round, replies):
        valid_replies, _ = self._check_and_log_replies(replies, is_train=True)
        if not valid_replies:
            return None, None
        contents = [m.content for m in valid_replies]
        self._quality_weights(server_round, contents)
        arrays = aggregate_arrayrecords(contents, "qweight")
        return arrays, self.train_metrics_aggr_fn(contents, self.weighted_by_key)


class SampledSmoothedCombo(SampledSmoothedQuality):
    """Combined variant: the same weights as SampledSmoothedQuality (sampled scoring + calibrated bounds + tolerance + smoothing),
    then a weighted trimmed mean of every parameter (the cut largest and smallest of the hospitals' values are removed and the rest averaged with the weights)."""

    def __init__(self, beta=0.25, **kwargs):
        super().__init__(**kwargs)
        self.beta = beta

    def aggregate_train(self, server_round, replies):
        valid_replies, _ = self._check_and_log_replies(replies, is_train=True)
        if not valid_replies:
            return None, None
        contents = [m.content for m in valid_replies]
        self._quality_weights(server_round, contents)
        weights = [float(c["metrics"]["qweight"]) for c in contents]
        cut = int(self.beta * len(contents))
        if cut == 0:
            raise ValueError("beta is too small: no client would be trimmed")
        arrays = ArrayRecord()
        for key in list(contents[0]["arrays"].keys()):
            stack = np.stack([c["arrays"][key].numpy() for c in contents])
            arrays[key] = Array(np.asarray(weighted_trimmed_mean(stack, weights, cut), dtype=stack.dtype))
        return arrays, self.train_metrics_aggr_fn(contents, self.weighted_by_key)


# =====================================================================
# label sub-score: Q = min(image Q, kappa * q_lab), computed on the same c_q sampled slices as the image sub-scores
# =====================================================================


def lcache(scenario: str, site: str) -> dict:
    """Cache of the label statistics of a hospital's training slices in a scenario: exy1, eyy1, exy2, eyy2 of every slice (src/scoring/label_quality.py).
    Images degraded with apply_scenario and labels changed with apply_label (the same data as used by the client for training). Stored separately from qcache."""
    f = CACHE / f"lcache2_{scenario}_{site}.npz"
    if not f.exists():
        from degrade import apply_label
        from label_quality import slices_label_stats
        split = load_split()
        x, y = load_site_slices(site, "train")
        train = sorted(split["clients"][site]["train"])
        pid = np.repeat(train, [split["patients"][p]["n_slices"] for p in train])
        x, _ = apply_scenario(scenario, site, x, pid)
        y = apply_label(scenario, site, y, pid)
        st = slices_label_stats(x, y)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = CP.assert_not_in_data(f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz"))
        np.savez(tmp, **st)
        os.replace(tmp, f)
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def label_part(ld: dict, idx, cfg: dict, c_q: int) -> float:
    """Label sub-score on the same c_q slices drawn in this round for the image sub-scores (sample_index)."""
    from label_quality import label_score
    return label_score({k: float(v[idx].sum()) for k, v in ld.items()}, cfg, c_q)

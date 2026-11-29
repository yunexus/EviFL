"""Quality-weighted aggregation (first, plaintext version): weight of a hospital = data volume x a function of its
quality score, with a lower bound.

  FedAvg       weight = number of training slices n
  this method  weight = n x max(Q^gamma, floor)
    Q          quality score of the hospital (0..1, src/scoring/score.py), computed on the server from the mean quality
               metrics reported by the hospital
    gamma = 2  makes the down-weighting of low-quality hospitals clearer (Q = 0.5 -> 25% of the weight)
    floor = 0.1  no hospital is excluded completely
The hospitals report the means of the quality metrics of their training data (brightness, contrast, sharpness, noise,
and the patient-averaged modality completeness). Here the server trusts the reported values; EviFL replaces them with
the audited, encrypted assessment. weighted_trimmed_mean is reused by the combined variant of EviFL.
"""
import sys
from pathlib import Path

import numpy as np
from flwr.app import Array, ArrayRecord, MetricRecord
from flwr.serverapp.strategy import FedAvg
from flwr.serverapp.strategy.strategy_utils import aggregate_arrayrecords

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "evifl"))
import paths  # noqa: E402,F401
from score import quality_score, ratios   # noqa: E402

GAMMA = 2.0
FLOOR = 0.1
QKEYS = ("q_brightness", "q_contrast", "q_sharpness", "q_noise", "q_completeness")   # names of the reported metrics


def client_quality(metrics, ref):
    """Quality score Q and sub-scores from the mean metrics reported by a hospital."""
    feat = ratios(metrics["q_brightness"], metrics["q_contrast"], metrics["q_sharpness"], metrics["q_noise"])
    q, sub = quality_score(feat, ref, metrics["q_completeness"])
    return float(q), {k: float(v) for k, v in sub.items()}


def quality_weight(n, q, gamma=GAMMA, floor=FLOOR):
    """Aggregation weight = n x max(Q^gamma, floor)."""
    return float(n) * max(float(q) ** gamma, floor)


def aggregate_with_quality(contents, ref, gamma=GAMMA, floor=FLOOR):
    """Weighted mean of the model parameters of a set of client replies (RecordDict) with quality weights.

    Returns (aggregated ArrayRecord, [{Q, sub-scores, weight} per client]). The weights are written into the
    MetricRecord of every reply (key qweight) and Flower's weighted mean is called.
    """
    info = []
    for c in contents:
        m = c["metrics"]
        q, sub = client_quality(m, ref)
        w = quality_weight(m["num-examples"], q, gamma, floor)
        m["quality"] = q
        m["qweight"] = w
        info.append({"Q": q, "sub": sub, "weight": w, "n": int(m["num-examples"])})
    return aggregate_arrayrecords(contents, "qweight"), info


class QualityWeightedFedAvg(FedAvg):
    """FedAvg with a different weighting only: n x max(Q^gamma, floor).

    Flower first checks that every reply carries num-examples (weighted_by_key); the quality weights are computed
    afterwards. Q and the weight of every hospital in every round are written to log_path (CSV).
    """

    def __init__(self, ref, gamma=GAMMA, floor=FLOOR, log_path=None, site_of=None, **kwargs):
        super().__init__(**kwargs)
        self.ref, self.gamma, self.floor = ref, gamma, floor
        self.log_path, self.site_of = log_path, site_of or {}

    def aggregate_train(self, server_round, replies):
        valid_replies, _ = self._check_and_log_replies(replies, is_train=True)
        if not valid_replies:
            return None, None
        contents = [msg.content for msg in valid_replies]
        arrays, info = aggregate_with_quality(contents, self.ref, self.gamma, self.floor)
        if self.log_path is not None:
            total = sum(x["weight"] for x in info)
            with open(self.log_path, "a") as f:
                for c, x in zip(contents, info):
                    site = self.site_of.get(int(c["metrics"].get("site-index", -1)), "?")
                    f.write(f"{server_round},{site},{x['n']},{x['Q']:.6f},{x['weight']:.3f},{x['weight'] / total:.6f},"
                            + ",".join(f"{x['sub'][k]:.6f}" for k in ("brightness", "contrast", "sharpness", "noise"))
                            + f",{float(c['metrics']['q_completeness']):.6f}\n")
        metrics = self.train_metrics_aggr_fn(contents, self.weighted_by_key)
        return arrays, metrics


def weighted_trimmed_mean(stack, weights, cut):
    """Core of the combined variant: for every parameter, remove the cut smallest and cut largest values and average the rest with the hospitals' weights.

    stack: (K, ...) the same layer of K hospitals; weights: (K,) aggregation weights of the hospitals.
    With equal weights the result equals Flower's FedTrimmedAvg (unweighted trimmed mean).
    """
    k = stack.shape[0]
    order = np.argsort(stack, axis=0, kind="stable")          # per parameter position, the order of the hospitals' values
    keep = order[cut:k - cut]                                  # remove cut values at each end
    vals = np.take_along_axis(stack, keep, axis=0).astype(np.float64)
    w = np.asarray(weights, dtype=np.float64)[keep]            # weights of the hospitals that are kept
    return (vals * w).sum(axis=0) / w.sum(axis=0)


class QualityTrimmed(QualityWeightedFedAvg):
    """Combined variant (quality weighting + Trimmed-Mean): quality weights per hospital, then a weighted trimmed mean.

    For every parameter the cut largest and cut smallest of the hospitals' values are removed (cut = int(beta x number of
    hospitals), 1 for beta = 0.25) and the rest is averaged with weights n x max(Q^2, 0.1).
    """

    def __init__(self, beta=0.25, **kwargs):
        super().__init__(**kwargs)
        self.beta = beta

    def aggregate_train(self, server_round, replies):
        valid_replies, _ = self._check_and_log_replies(replies, is_train=True)
        if not valid_replies:
            return None, None
        contents = [msg.content for msg in valid_replies]
        _, info = aggregate_with_quality(contents, self.ref, self.gamma, self.floor)   # only its weights are used
        weights = [x["weight"] for x in info]
        cut = int(self.beta * len(contents))
        if cut == 0:
            raise ValueError("beta is too small: no client would be trimmed")
        keys = list(contents[0]["arrays"].keys())
        arrays = ArrayRecord()
        for key in keys:
            stack = np.stack([c["arrays"][key].numpy() for c in contents])
            arrays[key] = Array(np.asarray(weighted_trimmed_mean(stack, weights, cut), dtype=stack.dtype))
        if self.log_path is not None:
            total = sum(weights)
            with open(self.log_path, "a") as f:
                for c, x in zip(contents, info):
                    site = self.site_of.get(int(c["metrics"].get("site-index", -1)), "?")
                    f.write(f"{server_round},{site},{x['n']},{x['Q']:.6f},{x['weight']:.3f},{x['weight'] / total:.6f},"
                            + ",".join(f"{x['sub'][k]:.6f}" for k in ("brightness", "contrast", "sharpness", "noise"))
                            + f",{float(c['metrics']['q_completeness']):.6f}\n")
        metrics = self.train_metrics_aggr_fn(contents, self.weighted_by_key)
        return arrays, metrics


QLOG_HEADER = "round,site,n,Q,weight,weight_share,sub_brightness,sub_contrast,sub_sharpness,sub_noise,completeness\n"

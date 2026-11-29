"""Statistics of the calibrated replay consistency score (CRCS) and the four-level verdict. Reads the output of srfe_replay.py only.

  CRCS: consistency vector d = [d_rel, d_cos, d_layer, d_func, d_mask]; each component is transformed as log10(d + 1e-12)
        (the values span several orders of magnitude), standardized with the median and MAD of the calibration set, and
        the maximum over the components is the non-conformity score (no manual weights).
  Calibration: honest units (attack = none), heterogeneous submitter environments (CALIB_ENVS), seeds 0-2; threshold by
        split conformal prediction: the ceil((n+1)(1-alpha))-th smallest score, alpha = 0.01, unit "hospital - round".
  Tests: FPR on the honest units of seeds 3-4; leave-one-hospital-out (calibrated on seeds 0-2 of the other hospitals,
        tested on seeds 3-4 of the held-out hospital); TPR on the attack units (all seeds); TPR@FPR = 1%, 5% (ROC from
        the honest test units and the attack units).
  Four-level verdict: identical environment fingerprint (same, gpu3): bitwise comparison only, Exact / Inconsistent;
            calibrated heterogeneous environment: bitwise identical -> Exact, CRCS <= threshold -> Equivalent,
            otherwise Inconsistent;
            uncalibrated environment (cpu) -> Indeterminate (the result of applying the CRCS anyway is reported for
            reference).
Output: results/formal/<dataset>/R-E10_srfe.md
Usage: PFL_DATASET=lgg python src/analysis/srfe_stats.py
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from config_paths import DATASET  # noqa: E402
from dataset import ROOT  # noqa: E402

D = ROOT / "results" / "formal" / DATASET / "R-E10_srfe"
COMP = ["d_rel", "d_cos", "d_layer", "d_func", "d_mask"]
SAME_ENVS = {"same", "gpu3"}
CALIB_ENVS = {"nondet", "torch26"}
ALPHA = 0.01
CAL_SEEDS, TEST_SEEDS = {0, 1, 2}, {3, 4}


def load():
    rows = []
    for f in sorted(D.glob("*__*.csv")):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                r["seed"], r["round"] = int(r["seed"]), int(r["round"])
                r["exact"] = r["exact"] == "True"
                for k in COMP + ["seconds"]:
                    r[k] = float(r[k])
                rows.append(r)
    return rows


def fit(cal):
    z = np.log10(np.maximum(np.array([[r[k] for k in COMP] for r in cal]), 0) + 1e-12)   # d_cos may be slightly below 0 because of floating-point error
    med = np.median(z, 0)
    mad = np.median(np.abs(z - med), 0) * 1.4826
    # components without variation in the calibration set (MAD ~ 0, e.g. d_mask is always 0 when the predicted masks are identical in most units) are excluded from the maximum:
    # otherwise any tiny deviation would be inflated into a huge score (the threshold was 9e9 in the first BraTS evaluation).
    mad = np.where(mad < 1e-6, np.inf, mad)
    return med, mad


def score(rows, med, mad):
    z = np.log10(np.maximum(np.array([[r[k] for k in COMP] for r in rows]), 0) + 1e-12)
    return ((z - med) / mad).max(1) if len(rows) else np.array([])


def conformal(s, alpha=ALPHA):
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else float(np.sort(s)[k - 1])


def cp_interval(k, n, conf=0.95):
    """Clopper-Pearson binomial interval."""
    from scipy.stats import beta
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return lo, hi


def rate(k, n):
    if n == 0:
        return "—"
    lo, hi = cp_interval(k, n)
    return f"{k}/{n} ({k / n:.1%}, 95% CI {lo:.1%}-{hi:.1%})"


def tpr_at(hon, atk, fpr):
    if len(hon) == 0 or len(atk) == 0:
        return float("nan")
    t = np.quantile(hon, 1 - fpr)
    return float((atk > t).mean())


def main():
    rows = load()
    hon = [r for r in rows if r["attack"] == "none"]
    atk = [r for r in rows if r["attack"] != "none"]
    cal = [r for r in hon if r["env"] in CALIB_ENVS and r["seed"] in CAL_SEEDS and not r["exact"]]
    lines = [f"# R-E10 calibrated replay forensics ({DATASET})", "",
             "Unit = single-round replay of (seed, round, hospital). CRCS and the four-level verdict are defined in src/analysis/srfe_stats.py.", ""]
    lines += ["## Honest replays: submitter environments", "", "| Submitter environment | Units | Bitwise identical | Median d_rel | Max d_rel | Median time per replay (s) |", "|---|---|---|---|---|---|"]
    for env in sorted({r["env"] for r in hon}):
        e = [r for r in hon if r["env"] == env]
        lines.append(f"| {env} | {len(e)} | {rate(sum(r['exact'] for r in e), len(e))} | {np.median([r['d_rel'] for r in e]):.2e} | "
                     f"{max(r['d_rel'] for r in e):.2e} | {np.median([r['seconds'] for r in e]):.1f} |")
    if len(cal) < 20:
        lines += ["", f"Only {len(cal)} calibration units; CRCS not computed yet."]
        (D.parent / "R-E10_srfe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return
    med, mad = fit(cal)
    thr = conformal(score(cal, med, mad))
    lines += ["", f"## CRCS calibration", "", f"{len(cal)} calibration units (environments {', '.join(sorted(CALIB_ENVS))}, seeds 0-2, honest and not bitwise identical); alpha = {ALPHA}; threshold tau = {thr:.3f}.", ""]
    lines += ["| Test | Result |", "|---|---|"]
    test = [r for r in hon if r["env"] in CALIB_ENVS and r["seed"] in TEST_SEEDS and not r["exact"]]
    st = score(test, med, mad)
    lines.append(f"| Honest FPR (seeds 3-4) | {rate(int((st > thr).sum()), len(st))} |")
    loo_k = loo_n = 0
    for site in sorted({r["site"] for r in hon}):
        c = [r for r in cal if r["site"] != site]
        t = [r for r in test if r["site"] == site]
        if len(c) < 20 or not t:
            continue
        m2, s2 = fit(c)
        th2 = conformal(score(c, m2, s2))
        loo_k += int((score(t, m2, s2) > th2).sum())
        loo_n += len(t)
    lines.append(f"| Honest FPR (leave one hospital out) | {rate(loo_k, loo_n)} |")
    other = [r for r in hon if r["env"] not in CALIB_ENVS | SAME_ENVS and not r["exact"]]
    if other:
        so = score(other, med, mad)
        lines.append(f"| FPR of uncalibrated environments ({', '.join(sorted({r['env'] for r in other}))}) with the threshold applied anyway (for reference; verdict Indeterminate) | {rate(int((so > thr).sum()), len(so))} |")
    lines += ["", "## Attacks", "", "| Attack | Submitter environment | Units | Inconsistent (TPR) | Equivalent | TPR@FPR 1% | TPR@FPR 5% |", "|---|---|---|---|---|---|---|"]
    for a in sorted({r["attack"] for r in atk}, key=lambda x: (not x.startswith("sub"), x)):
        for env in sorted({r["env"] for r in atk if r["attack"] == a}):
            e = [r for r in atk if r["attack"] == a and r["env"] == env]
            if env in SAME_ENVS:
                k = sum(not r["exact"] for r in e)
                lines.append(f"| {a} | {env} (bitwise) | {len(e)} | {rate(k, len(e))} | - | - | - |")
                continue
            sa = score(e, med, mad)
            inc = int(sum((not r["exact"]) and s > thr for r, s in zip(e, sa)))
            eqv = int(sum((not r["exact"]) and s <= thr for r, s in zip(e, sa)))
            lines.append(f"| {a} | {env} | {len(e)} | {rate(inc, len(e))} | {eqv} | {tpr_at(st, sa, 0.01):.1%} | {tpr_at(st, sa, 0.05):.1%} |")
    (D.parent / "R-E10_srfe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Calibration of the reference bounds of the quality score: a clean calibration set fixes the acceptable range and
the sampling tolerance; the result is frozen in a configuration file.

In the protocol the auditor cannot see the hospitals' full plaintext data, so the reference range is fixed once from
a clean calibration set: the reference set (the clean part of the three-way split, about 10% of the patients of each
hospital, disjoint from training and test), without patients that naturally lack a sequence (not replaced), because
the calibration set must represent acceptable data.

Bounds: for each hospital of the calibration set, the means of the 4 raw metrics give the features b, c, s/c, n/s
(as in src/scoring/score.py); the bounds are the minimum / maximum over the hospitals (brightness on both sides,
lower bounds for contrast and sharpness, upper bound for noise).

Sampling tolerance: the auditor averages only c_q slices, so the mean fluctuates. Because points are only deducted
beyond a bound (maximum 1), fluctuations across a bound only lower the score, so sampled scores would be biased
downwards. Correction: every bound is widened outwards by two standard errors,
  SE(c_q) = SE(50) * sqrt(50 / c_q),
with SE(50) estimated on the calibration set by bootstrap (repeatedly drawing 50 slices and computing the features as in
the audit). For mean-type features such as brightness and contrast SE is about (per-slice standard deviation)/sqrt(c_q)
(checked by the script); s/c and n/s are ratios of means whose per-slice values explode on all-black border slices, so
the bootstrap is used for all features. The widening uses the actual c_q of the round (larger tolerance when adaptive
auditing lowers c_q to 20).

Output: src/evifl/config/quality_calibration.json (frozen configuration), results/step2/calibration.md (report)
Usage: python src/evifl/audit/calibration.py
Other datasets (PFL_DATASET): configuration quality_calibration_<dataset>.json, report results/formal/<dataset>/calibration.md;
  institutions from the split file of the dataset; datasets without naturally missing sequences (BraTS) drop no patients;
  africa and the combined federation (brats_africa) use the BraTS 2021 calibration (to test whether real low-resource
  data are recognised).
"""
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paths  # noqa: E402,F401  (sets the module search path, see src/evifl/paths.py)
from config_paths import DATASET   # noqa: E402
from dataset import ROOT, load_site_slices, load_split   # noqa: E402
from quality import quality_metrics   # noqa: E402
from score import EPS, ratios, sub_scores   # noqa: E402

SITES = sorted(load_split()["clients"])   # LGG: ["CS", "DU", "FG", "HT"]
QSIZE = 128
CALIB_SEED = 2026          # bootstrap seed (separate from the split seed 42, the training seeds and the degradation seed)
CQ_REF = 50                # reference sample size for estimating SE
N_BOOT = 2000
TOL_K = 2.0                # bounds widened by 2 standard errors
CALIB_DATASET = {"brats_africa": "brats2021", "africa": "brats2021"}.get(DATASET, DATASET)
CONFIG = paths.CONFIG / ("quality_calibration.json" if DATASET == "lgg" else f"quality_calibration_{CALIB_DATASET}.json")
FEATS = ("b", "c", "sc", "ns")


def raw_metrics(imgs):
    m = [quality_metrics(i, QSIZE) for i in imgs]
    return {k: np.array([x[k] for x in m]) for k in ("brightness", "contrast", "sharpness", "noise")}


def feat_from_mean(raw, idx=None):
    """Exactly the algorithm of the audit: mean of the 4 raw metrics over the slices, then the ratio features."""
    sel = (lambda v: v) if idx is None else (lambda v: v[idx])
    return {k: float(v) for k, v in ratios(*(sel(raw[x]).mean() for x in ("brightness", "contrast", "sharpness", "noise"))).items()}


def calibration_patients(split):
    """Reference patients of every hospital, without patients that naturally lack a sequence (not replaced). Returns (calibration patients, dropped patients).

    The calibration set represents acceptable data; patients with missing sequences have completeness < 1 and would bias the range.
    """
    out, dropped = {}, []
    for s in SITES:
        picked = sorted(split["clients"][s]["clean"])
        miss = [p for p in picked if split["patients"][p].get("missing_pre") or split["patients"][p].get("missing_post")]
        dropped += miss
        out[s] = [p for p in picked if p not in miss]
    return out, dropped


def load_calibration_raw():
    """Slice metrics of every hospital in the calibration set (original data, S0)."""
    split = load_split()
    pats, dropped = calibration_patients(split)
    raw = {}
    for s in SITES:
        x, _ = load_site_slices(s, "clean")
        clean = sorted(split["clients"][s]["clean"])
        pid = np.repeat(clean, [split["patients"][p]["n_slices"] for p in clean])
        assert len(pid) == len(x), f"{s}: unexpected number of reference slices"
        raw[s] = raw_metrics(x[np.isin(pid, pats[s])])
    return pats, dropped, raw


def tolerant_bounds(cfg, c_q):
    """Bounds widened for the c_q of the round: every bound moves outwards by TOL_K x SE(c_q)."""
    b, se = cfg["bounds"], cfg["se_at_cq_ref"]
    scale = math.sqrt(cfg["cq_ref"] / c_q) * cfg["tol_k"]
    return {"b_lo": b["b_lo"] - scale * se["b"], "b_hi": b["b_hi"] + scale * se["b"],
            "c_lo": b["c_lo"] - scale * se["c"], "sc_lo": b["sc_lo"] - scale * se["sc"],
            "ns_hi": b["ns_hi"] + scale * se["ns"]}


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def main():
    lines = []
    log = lambda m="": (print(m, flush=True), lines.append(m))
    pats, dropped, raw = load_calibration_raw()
    log("== Calibration set (reference set: about 10% of the patients of each hospital, disjoint from training and test; patients with naturally missing sequences dropped) ==")
    log(f"  dropped: {dropped if dropped else 'none'}")
    for s in SITES:
        log(f"  {s}: {len(pats[s])} patients, {len(raw[s]['brightness'])} slices")

    site_feat = {s: feat_from_mean(raw[s]) for s in SITES}
    bounds = {"b_lo": min(f["b"] for f in site_feat.values()), "b_hi": max(f["b"] for f in site_feat.values()),
              "c_lo": min(f["c"] for f in site_feat.values()), "sc_lo": min(f["sc"] for f in site_feat.values()),
              "ns_hi": max(f["ns"] for f in site_feat.values())}

    pooled = {k: np.concatenate([raw[s][k] for s in SITES]) for k in raw[SITES[0]]}
    n = len(pooled["brightness"])
    rng = np.random.default_rng(CALIB_SEED)

    def boot_se(cq):
        vals = {k: [] for k in FEATS}
        for _ in range(N_BOOT):
            idx = rng.choice(n, cq, replace=False)
            f = feat_from_mean(pooled, idx)
            for k in FEATS:
                vals[k].append(f[k])
        return {k: float(np.std(v, ddof=1)) for k, v in vals.items()}

    se50 = boot_se(CQ_REF)
    se20 = boot_se(20)
    log(f"\n== Bounds (min / max over the hospital means of the calibration set) ==\n  { {k: round(v, 5) for k, v in bounds.items()} }")
    log(f"\n== Standard errors SE (bootstrap, {N_BOOT} draws) ==")
    log("| Feature | SE(50) | SE(20) measured | SE(50)*sqrt(50/20) predicted | predicted/measured | slice s.d./sqrt(50) |")
    log("|---|---|---|---|---|---|")
    per_slice = {"b": np.std(pooled["brightness"], ddof=1), "c": None, "sc": None, "ns": None}
    # the contrast feature is the mean of the channel variances; its mean-type SE can also be estimated from the per-slice contrast s.d.
    per_slice["c"] = np.std(pooled["contrast"], ddof=1)
    ok = True
    for k in FEATS:
        pred = se50[k] * math.sqrt(CQ_REF / 20)
        ratio = pred / se20[k]
        simple = "" if per_slice[k] is None else f"{per_slice[k] / math.sqrt(CQ_REF):.5f}"
        log(f"| {k} | {se50[k]:.5f} | {se20[k]:.5f} | {pred:.5f} | {ratio:.3f} | {simple} |")
        ok &= 0.85 <= ratio <= 1.15
    log(f"\n  check: SE(20) predicted by 1/sqrt(c_q) scaling within +-15% of the measured value: {'passed' if ok else 'failed'}")

    cfg = {"description": "Reference range of the auditor's quality scoring (calibration set: reference set, frozen)",
           "qsize": QSIZE, "calib_seed": CALIB_SEED, "calib_set": "clean",
           "calibration_patients": pats, "excluded_natural_missing": dropped, "bounds": bounds, "se_at_cq_ref": se50, "cq_ref": CQ_REF, "tol_k": TOL_K}
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    for cq in (50, 20):
        log(f"  widened bounds for c_q = {cq}: { {k: round(v, 5) for k, v in tolerant_bounds(cfg, cq).items()} }")
    out = ROOT / "results" / ("step2" if DATASET == "lgg" else f"formal/{DATASET}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nfrozen configuration written to {CONFIG}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

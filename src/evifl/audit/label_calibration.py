"""Calibration of the label sub-score q_lab, using only the reference set (the clean part donated by every hospital,
the calibration patients of the frozen configuration), never training or test data.

Rules
  statistic: alignment ratio ratio = jump_1 / jump_2 (src/scoring/label_quality.py), computed on the same c_q slices
             drawn in the round for the image sub-scores (with 50 slices all three datasets reached 100% detection and
             0% false positives in the sample-size scan, results/scan/*/sample_size.md)
  threshold: as for the image sub-scores, the minimum alignment ratio R_lo over the reference hospitals, widened by K
             standard errors for the c_q of the round: tau(c_q) = R_lo - K*SE(50)*sqrt(50 / c_q)
             (label_quality.label_tau); SE(50) is the bootstrap standard deviation of 50-slice samples of the pooled
             reference set (N_BOOT draws, seed CALIB_SEED). K = 5: the ratio depends on the drawn tumour slices and its
             sampling distribution has heavy tails; with K = 5 no normal hospital of any dataset (including the African
             hospitals not used for calibration) fell below tau in 1000 draws.
  score: q_lab = 1 if ratio >= tau; below tau, q_lab = "expected label Dice": on the reference set the labels are
         dilated or eroded per patient by 1-8 pixels, the alignment ratio of the pooled reference set and the Dice of
         the changed against the original labels are computed, and an isotonic regression fits the monotone curve
         ratio -> label Dice (as the Dice calibration of the image sub-scores). Perturbations with an invalid ratio
         (coarse-scale jump <= 0 or ratio outside [0, 2], for large shifts) are not fitted; an invalid ratio during an
         audit gets the minimum of the curve.
  quality score Q = kappa * min(4 image sub-scores, q_lab) = min(image Q, kappa * q_lab).
Output: config/label_calibration.json (LGG) or label_calibration_<CALIB_DATASET>.json; brats_africa uses the BraTS 2021
  calibration, as for the image sub-scores.
Usage: PFL_DATASET=lgg python src/evifl/audit/label_calibration.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paths  # noqa: E402,F401
from audit.calibration import CALIB_DATASET, CALIB_SEED, N_BOOT, load_config  # noqa: E402
from config_paths import DATASET  # noqa: E402
from dataset import load_slices, select  # noqa: E402
from label_quality import KEYS, align_ratio, ratio_valid, slices_label_stats  # noqa: E402

CQ_REF = 50
K = 5.0
RADII = range(1, 9)
CONFIG = paths.CONFIG / ("label_calibration.json" if CALIB_DATASET == "lgg" else f"label_calibration_{CALIB_DATASET}.json")


def load_label_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def disk(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return yy ** 2 + xx ** 2 <= r * r


def perturb(masks, op, r):
    st = disk(r)
    return np.stack([op(m > 0, structure=st).astype(np.uint8) for m in masks])


def label_dice(a, b):
    a, b = a > 0, b > 0
    return float(2 * (a & b).sum() / (a.sum() + b.sum()))


def main():
    if DATASET != CALIB_DATASET:
        print(f"{DATASET} uses the calibration of {CALIB_DATASET}: {CONFIG}")
        return
    pats = load_config()["calibration_patients"]
    data = load_slices(parts=("clean",))
    imgs, masks, site_ratio, per = [], [], {}, {}
    for s in sorted(pats):
        idx = select(data, pats[s])
        st = slices_label_stats(data["images"][idx], data["masks"][idx])
        per[s] = st
        site_ratio[s] = align_ratio({k: v.sum() for k, v in st.items()})
        imgs.append(data["images"][idx]); masks.append(data["masks"][idx])
    imgs, masks = np.concatenate(imgs), np.concatenate(masks)
    pooled = {k: np.concatenate([per[s][k] for s in sorted(pats)]) for k in KEYS}
    n = len(masks)
    rng = np.random.default_rng(CALIB_SEED)
    boot = []
    for _ in range(N_BOOT):
        i = rng.choice(n, CQ_REF, replace=True)
        r = align_ratio({k: v[i].sum() for k, v in pooled.items()})
        if r is not None:
            boot.append(r)
    se = float(np.std(boot, ddof=1))
    r_lo = min(site_ratio.values())
    tau = r_lo - K * se
    # alignment ratio -> label Dice: reference labels dilated or eroded by r pixels
    pts = [(align_ratio({k: v.sum() for k, v in pooled.items()}), 1.0)]
    for op, name in ((binary_dilation, "dil"), (binary_erosion, "ero")):
        for r in RADII:
            m2 = perturb(masks, op, r)
            st = slices_label_stats(imgs, m2)
            sums = {k: v.sum() for k, v in st.items()}
            ok = ratio_valid(sums)
            print(f"  {name} {r} pixels: alignment ratio {align_ratio(sums):.4f}, label Dice {label_dice(m2, masks):.4f}"
                  f"{'' if ok else ' (invalid, not fitted)'}", flush=True)
            if ok:
                pts.append((align_ratio(sums), label_dice(m2, masks)))
    x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    iso = IsotonicRegression(increasing=True, y_min=0, y_max=1, out_of_bounds="clip").fit(x, y)
    cfg = {"dataset": CALIB_DATASET, "statistic": "align_ratio = jump1 / jump2", "ref_sites": sorted(pats), "n_ref_slices": n,
           "site_ratio": site_ratio, "R_lo": r_lo, "se": se, "cq_ref": CQ_REF, "k": K, "tau": tau,
           "curve_x": iso.X_thresholds_.tolist(), "curve_y": iso.y_thresholds_.tolist(),
           "curve_points": [[float(a), float(b)] for a, b in pts], "n_boot": N_BOOT, "seed": CALIB_SEED}
    CONFIG.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in cfg.items() if not k.startswith("curve")}, ensure_ascii=False), "\nwritten to", CONFIG)


if __name__ == "__main__":
    main()

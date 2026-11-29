"""Ablation of the quality sub-scores (Table S17). CPU only; reuses the cache and sampling of the validity grid of stats_validity.py (R-E04), no retraining.

-- Purpose --
Answer "are the brightness and contrast sub-scores useful": remove one sub-score at a time and recompute the AUC per
degradation, q_floor, the false-alarm rate without degradation and the detection rate at level 3 of the validity grid (R-E04).

-- Method --
  Every unit is exactly as in the validity grid (R-E04): frozen bounds tolerant_bounds(c_q = 50), 200 draws with the same random seed,
  giving the 4 sub-scores and kappa of each draw.
  Variant Q_v = kappa^[use kappa] min(kept sub-scores) (1 if no sub-score is kept).
  q_floor is recomputed for every variant as in the formal procedure: undegraded training data of the calibration
  hospitals, 1000 draws with c_q = 20 (seed CALIB_SEED), minimum score; removing a sub-score can only keep Q from
  decreasing, so every variant must use its own q_floor, otherwise the detection rates are not comparable.
  AUC as in the validity grid (Grid.auc, hospital-block bootstrap 95% CI).
  Also counted: the "active sub-score", i.e. in each draw of a degraded unit the sub-score that is the minimum and < 1
  (all of them in case of ties).

-- Output --
  results/formal/<dataset>/R-ablation_subscores.md
Usage: CUDA_VISIBLE_DEVICES="" PFL_DATASET=lgg python src/analysis/ablation_subscores.py
"""
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evifl"))
import paths  # noqa: E402,F401  (puts all source folders on sys.path, see src/evifl/paths.py)
import stats_validity as sv  # noqa: E402
from stats_validity import (CALIB_SEED, CELLS, CQ, CQ_FLOOR, DATASET, GRID, KINDS, N_DRAW, N_FLOOR, NAME, ROOT,  # noqa: E402
                            SUBS, Grid, calib_sites, draws, fmt, grid_sites, load_all, load_cell, load_config,
                            load_split, tolerant_bounds)

SHORT = {"brightness": "brightness", "contrast": "contrast", "sharpness": "sharpness", "noise": "noise"}
B, C, S, N = range(4)
VARIANTS = [   # (name, indices of the kept sub-scores, multiply by kappa)
    ("full (original scheme)", (B, C, S, N), True),
    ("without brightness", (C, S, N), True),
    ("without contrast", (B, S, N), True),
    ("without brightness+contrast", (S, N), True),
    ("without sharpness", (B, C, N), True),
    ("without noise", (B, C, S), True),
    ("without kappa", (B, C, S, N), False),
    ("kappa only", (), True),
]
# Keys of the bootstrap random streams: the labels of the original (Chinese) version of this script, kept as
# escape sequences so that the published intervals are reproduced exactly.
BOOT_KEY = {
    "full (original scheme)": "\u5b8c\u6574\uff08\u539f\u65b9\u6848\uff09",
    "without brightness": "\u53bb\u6389\u4eae\u5ea6",
    "without contrast": "\u53bb\u6389\u5bf9\u6bd4\u5ea6",
    "without brightness+contrast": "\u53bb\u6389\u4eae\u5ea6+\u5bf9\u6bd4\u5ea6",
    "without sharpness": "\u53bb\u6389\u6a21\u7cca\u5206",
    "without noise": "\u53bb\u6389\u566a\u58f0\u5206",
    "without kappa": "\u53bb\u6389 \u03ba",
    "kappa only": "\u53ea\u6709 \u03ba",
}


def combine(s4, kap, keep, use_k):
    m = s4[:, list(keep)].min(axis=1) if keep else np.ones(len(s4))
    return (kap if use_k else 1.0) * m


def main():
    sites = grid_sites(load_split())
    cfg = load_config()
    ref50, ref20 = tolerant_bounds(cfg, CQ), tolerant_bounds(cfg, CQ_FLOOR)
    tau = 1e9   # q_u is not used (only the 4 sub-scores and kappa); give it an upper bound that has no effect
    raw = load_all(sites, CELLS)

    # every unit: draws with the same seeds as the validity grid, keeping the 4 sub-scores and kappa of each draw
    per = {}
    for c, d in raw.items():
        rng = np.random.default_rng(zlib.crc32(f"RE04/draw/{c[0]}/{c[1]}/{c[2]}".encode()))
        _, _, s4, _, kap, _ = draws(d, ref50, tau, CQ, N_DRAW, rng)
        per[c] = (s4, kap)

    # q_floor: same sampling order as floor_of (one rng passes through the calibration hospitals in turn)
    fs = calib_sites()
    clean = {s: raw[(s, "none", 0)] if (s, "none", 0) in raw else load_cell(CELLS / f"{s}__none__0.npz") for s in fs}
    rng = np.random.default_rng(CALIB_SEED)
    fl = {s: draws(clean[s], ref20, tau, CQ_FLOOR, N_FLOOR, rng) for s in sorted(clean)}

    L = [f"# Ablation of the quality sub-scores ({DATASET})", "",
         f"{len(sites)} hospitals ({', '.join(sites)}), each in turn as the bad hospital; sampling, bounds and AUC statistics exactly as in the validity grid (R-E04). "
         "Every variant recomputes its own q_floor as in the formal procedure. AUC with levels pooled, [hospital-block bootstrap 95% CI]; "
         "\"level 3 detected\" is the fraction of single audits of the strongest level below the q_floor of the variant; \"false alarms\" is the fraction of single audits of undegraded units below q_floor.", "",
         "## 1. AUC of the variants", "",
         "| Variant | q_floor | " + " | ".join(f"{NAME[k]} AUC" for k in KINDS) + " | " +
         " | ".join(f"{NAME[k]} level 3 detected" for k in KINDS) + " | False alarms |",
         "|---" * (3 + 2 * len(KINDS)) + "|"]
    for name, keep, use_k in VARIANTS:
        qf = min(combine(s4, kap, keep, use_k).min() for s4, kap, *_ in
                 ((v[2], v[4]) for v in fl.values()))
        cells = {c: {"q": combine(s4, kap, keep, use_k)} for c, (s4, kap) in per.items()}
        G = Grid(sites, cells, "q")
        aucs = []
        for k in KINDS:
            a = G.auc([k], sites)
            aucs.append(fmt(a, G.boot(G.auc, [k], "site", f"abl/{BOOT_KEY[name]}/{k}", (1, 2, 3))))
        det = [np.mean([(cells[(s, k, 3)]["q"] < qf).mean() for s in sites]) for k in KINDS]
        fp = np.mean([(cells[(s, "none", 0)]["q"] < qf).mean() for s in sites])
        L.append(f"| {name} | {qf:.4f} | " + " | ".join(aucs) + " | " +
                 " | ".join(f"{x:.0%}" for x in det) + f" | {fp:.1%} |")
        print(L[-1], flush=True)

    L += ["", "## 2. Active sub-scores (degraded units, levels pooled: fraction of draws in which the sub-score is the minimum and < 1; ties all counted)", "",
          "| Degradation | " + " | ".join(SHORT[k] for k in SUBS) + " | all 4 equal 1 | kappa < 1 |", "|---" * 7 + "|"]
    for k in ["none"] + KINDS:
        cs = [c for c in per if c[1] == k]
        s4 = np.concatenate([per[c][0] for c in cs]); kap = np.concatenate([per[c][1] for c in cs])
        mn = s4.min(axis=1, keepdims=True)
        act = (s4 == mn) & (mn < 1)
        L.append(f"| {NAME.get(k, 'no degradation')} | " + " | ".join(f"{x:.0%}" for x in act.mean(axis=0)) +
                 f" | {(mn[:, 0] >= 1).mean():.0%} | {(kap < 1).mean():.0%} |")
    out = ROOT / "results" / "formal" / DATASET / "R-ablation_subscores.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)
    print("written", out, flush=True)


if __name__ == "__main__":
    main()

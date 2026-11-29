"""Link between the quality score and segmentation performance (Fig. S2); inference only, no retraining.

Questions: (1) how much each degradation actually lowers the Dice (e.g. whether a bias field affects segmentation at
all); (2) how well the quality score agrees with the Dice; (3) whether a mapping g fitted on the reference set predicts
the Dice of the test patients, in particular for degradation types not seen during fitting (leave-one-degradation-out).
Method
  reviewer model: final model of FedAvg, no-degradation scenario, seed 0 (trained only on the train parts; reference
    (clean) and test sets were not used for training).
  cell = (hospital, part, degradation, level): part in {clean (reference set, fitting), test (evaluation)}; the
    degradations are those of the quality-validity grid (5 types x 3 levels + none).
  per cell: slice means of the homomorphic statistics -> ratio features b, c, s/c, n/s, kappa = mean patient modality
    completeness; current Q = kappa*min(sub-scores) (frozen bounds, c_q = 50); Dice over all slices pooled,
    2 sum TP / (sum P + sum G); relative Dice = Dice of the cell / Dice of the same hospital and part without degradation.
  mapping g: linear regression of the relative Dice on [log b, log c, log(s/c), log(n/s), kappa], clipped to [0, 1].
  evaluation on the test cells: Spearman(score, relative Dice) and mean absolute error of g; leave-one-degradation-out
    = all reference cells of the degradation removed from the fit.
  Patient-level 3D Dice and HD95 are also computed (eval_hd95.hd95; patients with tumour but an empty prediction have
    undefined HD95 and are counted in n_empty).
  This measures how well a good model segments these images (inference level), not the harm of training on them.
Output: results/feasibility/<dataset>/dice_link.md, dice_link.csv
Usage: CUDA_VISIBLE_DEVICES=0 PFL_DATASET=lgg python src/experiments/feas_dice.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evifl"))
import paths  # noqa: E402,F401  (puts all source folders on sys.path, see src/evifl/paths.py)
import stats_validity as sv  # noqa: E402
from stats_validity import (CQ, DATASET, GRID, KINDS, NAME, ROOT, completeness, degraded_patients, grid_sites,  # noqa: E402
                            load_config, load_split, ratios, slice_metrics, sub_scores, tolerant_bounds)
import ckpt  # noqa: E402
from dataset import _site_file, load_slices, select  # noqa: E402
from model import build_unet  # noqa: E402
from score import SUBS  # noqa: E402
from train_central import AMP_DTYPE, to_input  # noqa: E402
from eval_hd95 import hd95  # noqa: E402

MODEL = {"lgg": "L-E03", "brats2021": "B-E12"}
OUT = ROOT / "results" / "feasibility" / DATASET
LEVELS = [("none", 0, 0)] + [(k, li + 1, p) for k in KINDS for li, p in enumerate(GRID[k])]


def load_part(site, part):
    split = load_split()
    if DATASET == "lgg":
        data = load_slices()
        idx = select(data, split["clients"][site][part])
        return data["images"][idx], data["masks"][idx], data["patient"][idx]
    with np.load(_site_file(split, site, part)) as z:
        return z["images"], z["masks"], z["patient"]


def predict(model, imgs, dev):
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), 64):
            b = torch.from_numpy(np.ascontiguousarray(imgs[s:s + 64])).to(dev)
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=dev == "cuda"):
                out.append((model(to_input(b))[:, 0] > 0).cpu().numpy())
    return np.concatenate(out)


def cell(model, dev, x, y, pid, site, kind, p):
    met, tp, ps, gs, comp, pd, hd, empty = [], 0, 0, 0, [], [], [], 0
    for q, imgs in degraded_patients(x, pid, kind, p, site):
        m = np.flatnonzero(pid == q)
        mt = np.array([slice_metrics(s)[0] for s in imgs])
        met.append(mt)
        comp.append(completeness(mt[:, 4].sum(), mt[:, 5].sum()))
        pr, g = predict(model, imgs, dev), y[m[0]:m[-1] + 1] > 0
        tp += int((pr & g).sum()); ps += int(pr.sum()); gs += int(g.sum())
        den = pr.sum() + g.sum()
        pd.append(1.0 if den == 0 else 2.0 * (pr & g).sum() / den)
        if pr.any() and g.any():
            hd.append(hd95(pr, g))
        elif g.any():
            empty += 1          # tumour present but empty prediction: HD95 undefined, counted separately
    mt = np.concatenate(met)
    f = ratios(*(mt[:, i].mean() for i in range(4)))
    return {k: float(v) for k, v in f.items()} | {"kappa": float(np.mean(comp)),
                                                    "dice": 2 * tp / (ps + gs) if ps + gs else 1.0,
                                                    "pdice": float(np.mean(pd)), "hd95": float(np.mean(hd)) if hd else float("nan"),
                                                    "n_empty": empty, "n_pat": len(pd)}


def design(r):
    return np.array([1.0, np.log(r["b"]), np.log(r["c"]), np.log(r["sc"]), np.log(r["ns"]), r["kappa"]])


def fit(rows):
    X = np.stack([design(r) for r in rows]); yv = np.array([r["rel"] for r in rows])
    return np.linalg.lstsq(X, yv, rcond=None)[0]


def g_hat(beta, r):
    return float(np.clip(design(r) @ beta, 0, 1))


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mp = ROOT / "results" / "formal" / DATASET / MODEL[DATASET] / "S0" / "fedavg" / "seed0" / "model.pt"
    model = build_unet().to(dev).eval()
    model.load_state_dict(ckpt.load(mp))
    ref = tolerant_bounds(load_config(), CQ)
    sites = grid_sites(load_split())
    rows = []
    for site in sites:
        for part in ("clean", "test"):
            x, y, pid = load_part(site, part)
            for kind, li, p in LEVELS:
                r = cell(model, dev, x, y, pid, site, kind, p)
                sub = sub_scores(r, ref)
                r |= dict(site=site, part=part, kind=kind, level=li, param=p,
                          Q=r["kappa"] * min(float(sub[k]) for k in SUBS))
                rows.append(r)
            print(site, part, "done", flush=True)
    base = {(r["site"], r["part"]): r["dice"] for r in rows if r["kind"] == "none"}
    hbase = {(r["site"], r["part"]): r["hd95"] for r in rows if r["kind"] == "none"}
    for r in rows:
        r["rel"] = r["dice"] / base[(r["site"], r["part"])]
        r["hd_ratio"] = r["hd95"] / hbase[(r["site"], r["part"])]
    refr = [r for r in rows if r["part"] == "clean"]
    test = [r for r in rows if r["part"] == "test"]
    beta = fit(refr)
    for r in test:
        r["g"] = g_hat(beta, r)
        r["g_lodo"] = g_hat(fit([q for q in refr if q["kind"] != r["kind"]]), r) if r["kind"] != "none" else r["g"]

    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["site", "part", "kind", "level", "param", "dice", "rel", "pdice", "hd95", "hd_ratio", "n_empty", "n_pat", "Q", "kappa", "b", "c", "sc", "ns", "g", "g_lodo"]
    with open(OUT / "dice_link.csv", "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

    sp = lambda a, b: float(spearmanr(a, b)[0])
    L = [f"# Quality score and Dice ({DATASET})", "",
         f"Reviewer model: {mp.relative_to(ROOT)}. {len(sites)} hospitals; fitted on the reference set (clean), evaluated on the test patients (test)."
         "Relative Dice = Dice after degradation / Dice of the same hospital without degradation (inference level).", "",
         "## 1. Dice drop caused by each degradation (test patients, relative Dice averaged over hospitals)", "",
         "| Degradation | Level 1 | Level 2 | Level 3 | Current Q (levels 1/2/3) |", "|---|---|---|---|---|"]
    for k in KINDS:
        rel = [np.mean([r["rel"] for r in test if r["kind"] == k and r["level"] == li]) for li in (1, 2, 3)]
        qq = [np.mean([r["Q"] for r in test if r["kind"] == k and r["level"] == li]) for li in (1, 2, 3)]
        L.append(f"| {NAME[k]} | " + " | ".join(f"{v:.3f}" for v in rel) + " | " + " / ".join(f"{v:.3f}" for v in qq) + " |")
    rel = [r["rel"] for r in test]
    L += ["", "## 2. Agreement between scores and relative Dice (test cells)", "",
          "| Score | Spearman (all cells) | Mean absolute error |", "|---|---|---|",
          f"| current Q | {sp([r['Q'] for r in test], rel):.3f} | {np.mean([abs(r['Q'] - r['rel']) for r in test]):.3f} |",
          f"| g (fitted on all degradations) | {sp([r['g'] for r in test], rel):.3f} | {np.mean([abs(r['g'] - r['rel']) for r in test]):.3f} |",
          f"| g (leave one degradation out) | {sp([r['g_lodo'] for r in test], rel):.3f} | {np.mean([abs(r['g_lodo'] - r['rel']) for r in test]):.3f} |",
          "", "## 3. Per degradation: prediction of g with the degradation left out (test cells, mean over hospitals)", "",
          "| Degradation | True relative Dice (levels 1/2/3) | g left out (levels 1/2/3) | Current Q (levels 1/2/3) |", "|---|---|---|---|"]
    for k in KINDS:
        f3 = lambda key: " / ".join(f"{np.mean([r[key] for r in test if r['kind'] == k and r['level'] == li]):.3f}" for li in (1, 2, 3))
        L.append(f"| {NAME[k]} | {f3('rel')} | {f3('g_lodo')} | {f3('Q')} |")
    L += ["", f"coefficients of g (fitted on all reference cells; constant, log b, log c, log s/c, log n/s, kappa): {np.round(beta, 4).tolist()}"]
    (OUT / "dice_link.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

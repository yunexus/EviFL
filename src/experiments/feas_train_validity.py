"""Training-level validity of the quality score (Table S16): does the data-weighted quality deficit predict the Dice drop of FedAvg? No retraining.

For every training scenario and hospital, work/cache/qcache_<scenario>_<hospital>.npz (per-slice homomorphic statistics
of the training data and patient modality completeness, computed during training) gives, from the means over all
slices (no sampling noise), the ratio features and kappa, and
    current Q = kappa*min(4 sub-scores) (frozen bounds, c_q = 50)
    Q_dice    = min(h_noise, h_blur, h_kappa), isotonic curves fitted on the reference cells
The quality deficit of a scenario = sum over hospitals of data share x (1 - score); the Dice drop of FedAvg = FedAvg
without degradation - FedAvg in the scenario (mean over 5 seeds).
Output: results/feasibility/train_validity.md
Usage: CUDA_VISIBLE_DEVICES="" python src/experiments/feas_train_validity.py
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "results" / "formal"
SCEN = {"lgg": (("L-E03", "S0"), [("L-E03", "S1"), ("L-E03", "S2"), ("L-E04", "S6b"), ("L-E20", "SB"), ("L-E20", "SMo"), ("L-E20", "SLab")]),
        "brats2021": (("B-E12", "S0"), [("B-E12", "BS1S"), ("B-E12", "BS1L"), ("B-E12", "BS2"), ("B-E04", "BR1"), ("B-E04", "BR2"),
                                        ("B-E04", "BR3"), ("B-E20", "BSB"), ("B-E20", "BSLab")])}
CURVES = {"noise": ("ns", False), "blur": ("sc", True), "drop": ("kappa", True)}


def curves(ds):
    rows = [r for r in csv.DictReader(open(ROOT / "results" / "feasibility" / ds / "dice_link.csv", encoding="utf-8")) if r["part"] == "clean"]
    out = {}
    for kind, (f, inc) in CURVES.items():
        pts = [r for r in rows if r["kind"] in ("none", kind)]
        x = [float(r[f]) if f == "kappa" else np.log(float(r[f])) for r in pts]
        out[kind] = (f, IsotonicRegression(increasing=inc, y_min=0, y_max=1, out_of_bounds="clip").fit(x, [float(r["rel"]) for r in pts]))
    return out


def worker(ds):
    """Runs in a child process with PFL_DATASET set: outputs (data share, current Q, Q_dice, features) of every hospital in every scenario."""
    sys.path.insert(0, str(ROOT / "src" / "evifl"))
    import paths  # noqa: F401
    from audit.calibration import load_config, tolerant_bounds
    from dataset import load_split
    from score import SUBS, ratios, sub_scores
    ref = tolerant_bounds(load_config(), 50)
    cv = curves(ds)
    split = load_split()
    n = {s: len(c["train"]) for s, c in split["clients"].items()}
    out = {}
    for exp, sc in [SCEN[ds][0]] + SCEN[ds][1]:
        res = {}
        for s in sorted(split["clients"]):
            with np.load(ROOT / "work" / "cache" / f"qcache_{sc}_{s}.npz") as z:
                ns = z["brightness"].size
                f = {k: float(v) for k, v in ratios(*(z[k].mean() for k in ("brightness", "contrast", "sharpness", "noise"))).items()}
                f["kappa"] = float(z["comp"].mean())
            sub = sub_scores(f, ref)
            q = f["kappa"] * min(float(sub[k]) for k in SUBS)
            qd = min(float(m.predict([f[k] if k == "kappa" else np.log(f[k])])[0]) for k, m in cv.values())
            res[s] = dict(n=ns, Q=q, Qd=qd)
        out[sc] = res
    print(json.dumps(out))


def fedavg_dice(ds, exp, sc):
    return float(np.mean([float(list(csv.DictReader(open(p)))[-1]["test_dice"]) for p in (F / ds / exp / sc / "fedavg").glob("seed*/log.csv")]))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        return worker(sys.argv[2])
    L = ["# Training-level predictive validity: current Q and Q_dice (Dice drop of FedAvg)", "",
         "Quality deficit = sum of data share x (1 - score), scores from the means over all training slices; Dice drop averaged over 5 seeds.", ""]
    only = [x for x in os.environ.get("TV_DATASETS", "").split(",") if x]
    for ds, (base, items) in SCEN.items():
        if only and ds not in only:
            continue
        r = subprocess.run([sys.executable, __file__, "--worker", ds], env=os.environ | {"PFL_DATASET": ds},
                           capture_output=True, text=True, check=True)
        data = json.loads(r.stdout.strip().splitlines()[-1])
        d0 = fedavg_dice(ds, *base)
        L += [f"## {ds}", "", "| Scenario | FedAvg Dice drop | Deficit current Q | Deficit Q_dice | Current Q / Q_dice per hospital (< 0.99) |", "|---|---|---|---|---|"]
        pts = []
        for exp, sc in items:
            res = data[sc]; T = sum(v["n"] for v in res.values())
            gq = sum(v["n"] / T * (1 - v["Q"]) for v in res.values())
            gd = sum(v["n"] / T * (1 - v["Qd"]) for v in res.values())
            drop = d0 - fedavg_dice(ds, exp, sc)
            pts.append((sc, drop, gq, gd))
            low = ", ".join(f"{s} {v['Q']:.2f}/{v['Qd']:.2f}" for s, v in res.items() if min(v["Q"], v["Qd"]) < 0.99)
            L.append(f"| {sc} | {drop:+.4f} | {gq:.4f} | {gd:.4f} | {low} |")
        img = [p for p in pts if not p[0].endswith("Lab")]
        sp = lambda i: float(spearmanr([p[1] for p in img], [p[i] for p in img])[0])
        L += ["", f"Image-degradation scenarios (without label errors, {len(img)}): Spearman(Dice drop, deficit) current Q = {sp(2):.3f}, Q_dice = {sp(3):.3f}.", ""]
    out = ROOT / "results" / "feasibility" / ("train_validity.md" if not only else f"train_validity_{'_'.join(only)}.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

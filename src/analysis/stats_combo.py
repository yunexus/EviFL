"""Exploratory comparison of the combined variant (quality weighting + trimming, ours_combo) in the label-error scenarios (Table S14). Reads the records only.

  Exploratory analysis: not part of the multiple-comparison family of the main results; uncorrected results.
  Scenarios: SLab of LGG and BSLab of BraTS 2021. Comparisons: combined variant against FedAvg, Trimmed-Mean, FLTrust and EviFL.
  Method as in stats_bootstrap.py: paired hierarchical bootstrap (B = 10000; resample training seeds -> within a seed
  resample test patients stratified by hospital; the same samples for all methods); mean Dice difference with 95%
  percentile interval, win rate and two-sided bootstrap p (uncorrected); HD95 from the per-patient values
  (hd95_patients.csv), only patients for whom it is defined in all runs, with the same resamples as the Dice.
Output: results/formal/S-E5_combo.md
Usage: python src/analysis/stats_combo.py
"""
import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "results" / "formal"
B = 10000
SEEDS = [f"seed{k}" for k in range(5)]
METHODS = ["fedavg", "trimmed", "fltrust", "ours", "ours_combo"]
NAME = {"fedavg": "FedAvg", "trimmed": "Trimmed", "fltrust": "FLTrust", "ours": "EviFL", "ours_combo": "combined"}
CASES = [("lgg", "L-E20", "SLab", "LLab"), ("brats2021", "B-E20", "BSLab", "BLab")]


def load(ds, exp, sc):
    data = {}
    for m in METHODS:
        for s in SEEDS:
            p = F / ds / exp / sc / m / s / "patient_dice.json"
            if not p.exists():
                return None
            data[m, s] = json.loads(p.read_text(encoding="utf-8"))
    pats = sorted(set.intersection(*[set(v) for v in data.values()]))
    D = np.array([[[data[m, s][p]["dice"] for p in pats] for s in SEEDS] for m in METHODS])
    hosp = np.array([data["ours", "seed0"][p].get("site", "") for p in pats])
    H = None
    hp = F / ds / "hd95_patients.csv"
    if hp.exists():
        hd = {}
        for r in csv.DictReader(open(hp, encoding="utf-8")):
            if r["exp"] == exp and r["scenario"] == sc:
                hd[r["method"], r["seed"], r["patient"]] = float(r["hd95"]) if r["hd95"] else np.nan
        H = np.array([[[hd.get((m, s, p), np.inf) for p in pats] for s in SEEDS] for m in METHODS])
        if np.isinf(H).any():
            H = None
    return D, hosp, H


def main():
    lines = ["# Combined variant (quality weighting + trimming) in the label-error scenarios (exploratory)", "",
             "Not part of the multiple-comparison family of the main results; p uncorrected. Difference = combined variant - comparator (Dice).", "",
             "| Scenario | Dice of each method (FedAvg / Trimmed / FLTrust / EviFL / combined) | Comparator | Dice difference [95% CI] | Win rate | p (uncorrected) | HD95 of each method | HD95 difference [95% CI] | p (uncorrected) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for ds, exp, sc, name in CASES:
        r = load(ds, exp, sc)
        if r is None:
            lines.append(f"| {name} | runs not finished | - | - | - | - | - | - | - |")
            continue
        D, hosp, H = r
        P = D.shape[2]
        rng = np.random.default_rng(zlib.crc32(f"S-E5/{ds}/{sc}".encode()))
        S = rng.integers(0, 5, size=(B, 5))
        C = np.zeros((B, 5, P))
        for h in sorted(set(hosp)):
            idx = np.where(hosp == h)[0]
            C[:, :, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=(B, 5))
        bd = {m: np.einsum("bjp,bjp->b", D[i][S], C) / (5 * P) for i, m in enumerate(METHODS)}
        pt = {m: float(D[i].mean()) for i, m in enumerate(METHODS)}
        means = " / ".join(f"{pt[m]:.3f}" for m in METHODS)
        bh, ph, hmeans = {}, {}, "—"
        if H is not None:
            ok = ~np.isnan(H).any(axis=(0, 1))
            Cv = C[:, :, ok]
            bh = {m: np.einsum("bjp,bjp->b", H[i][:, ok][S], Cv) / Cv.sum(axis=(1, 2)) for i, m in enumerate(METHODS)}
            ph = {m: float(H[i][:, ok].mean()) for i, m in enumerate(METHODS)}
            hmeans = " / ".join(f"{ph[m]:.1f}" for m in METHODS) + f" ({int(ok.sum())}/{P} patients)"
        for c in ["fedavg", "trimmed", "fltrust", "ours"]:
            x = bd["ours_combo"] - bd[c]
            p = max(2 * min(np.mean(x <= 0), np.mean(x >= 0)), 1.0 / B)
            hcell = "— | —"
            if bh:
                y = bh["ours_combo"] - bh[c]
                q = max(2 * min(np.mean(y <= 0), np.mean(y >= 0)), 1.0 / B)
                hcell = f"{ph['ours_combo'] - ph[c]:+.1f} [{np.percentile(y, 2.5):+.1f}, {np.percentile(y, 97.5):+.1f}] | {'< 1e-4' if q <= 1.0 / B else f'{q:.2g}'}"
            lines.append(f"| {name} | {means} | {NAME[c]} | {pt['ours_combo'] - pt[c]:+.4f} [{np.percentile(x, 2.5):+.4f}, {np.percentile(x, 97.5):+.4f}] | "
                         f"{np.mean(x > 0):.3f} | {'< 1e-4' if p <= 1.0 / B else f'{p:.2g}'} | {hmeans} | {hcell} |")
            means, hmeans = "", ""
    (F / "S-E5_combo.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

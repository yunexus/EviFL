"""Paired comparisons of EviFL with each baseline / ablation variant (Table S13): significance tests and confidence intervals. Reads the records only.

  seed level: pairs with the same seed, difference = EviFL - comparator in final test Dice; mean and 95% confidence
              interval (t distribution, n - 1 degrees of freedom). With 5 seeds the two-sided Wilcoxon signed-rank p
              cannot go below 0.0625, so the seed level reports intervals only.
  patient level: the Dice of each test patient is averaged over the 5 seeds, then a paired two-sided Wilcoxon
              signed-rank test over patients; Holm correction within one table. Many patients give more power.
  location of EviFL: ours of the same experiment and scenario; otherwise (ablations) ours of the same scenario in --ref-exp.
Output: results/formal/<dataset>/<exp>_sig.md
Usage: PFL_DATASET=lgg python src/analysis/stats_sig.py --exp L-E13 --ref-exp L-E03
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from config_paths import DATASET  # noqa: E402
from dataset import ROOT  # noqa: E402


def runs(d):
    out = {}
    for sd in sorted(d.glob("seed*")):
        if (sd / "model.pt").exists():
            out[sd.name] = (float(list(csv.DictReader(open(sd / "log.csv")))[-1]["test_dice"]),
                            {p: v["dice"] for p, v in json.loads((sd / "patient_dice.json").read_text(encoding="utf-8")).items()})
    return out


def holm(p):
    order = np.argsort(p)
    adj, m, run = np.empty(len(p)), len(p), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--ref-exp", default="")
    args = ap.parse_args()
    d = ROOT / "results" / "formal" / DATASET
    rows = []
    for sc in sorted(p for p in (d / args.exp).iterdir() if p.is_dir() and "attack" not in p.name):
        ref_dir = sc / "ours" if (sc / "ours").exists() else d / args.ref_exp / sc.name / "ours"
        ref = runs(ref_dir)
        if not ref:
            continue
        for md in sorted(p for p in sc.iterdir() if p.is_dir() and p.name != "ours"):
            oth = runs(md)
            seeds = sorted(set(ref) & set(oth))
            if len(seeds) < 2:
                continue
            diff = np.array([ref[s][0] - oth[s][0] for s in seeds])
            half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            pats = sorted(set.intersection(*[set(ref[s][1]) & set(oth[s][1]) for s in seeds]))
            a = np.array([np.mean([ref[s][1][p] for s in seeds]) for p in pats])
            b = np.array([np.mean([oth[s][1][p] for s in seeds]) for p in pats])
            pw = stats.wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
            rows.append(dict(sc=sc.name, m=md.name, n=len(seeds), better=int((diff > 0).sum()), d=diff.mean(), lo=diff.mean() - half,
                             hi=diff.mean() + half, npat=len(pats), pd=float(np.mean(a - b)), p=pw))
    if not rows:
        return
    adj = holm(np.array([r["p"] for r in rows]))
    lines = [f"# {args.exp} significance tests ({DATASET}; difference = EviFL - comparator, Dice)", "",
             "Seed level: mean paired difference with 95% confidence interval (t distribution). Patient level: patient Dice averaged over seeds, paired Wilcoxon signed-rank test, Holm correction within the table.", "",
             "| Scenario | Comparator | Seeds | Seeds with EviFL better | Seed-level difference [95% CI] | Patients | Patient-level mean difference | p (Wilcoxon) | p (Holm) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r, pa in zip(rows, adj):
        lines.append(f"| {r['sc']} | {r['m']} | {r['n']} | {r['better']}/{r['n']} | {r['d']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['npat']} | "
                     f"{r['pd']:+.4f} | {r['p']:.2g} | {pa:.2g}{' *' if pa < 0.05 else ''} |")
    lines += ["", "* marks p < 0.05 after Holm correction."]
    (d / f"{args.exp}_sig.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

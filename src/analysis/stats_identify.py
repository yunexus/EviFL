"""Identification of degraded hospitals and false suppression of normal ones (Table S19, Fig. 4), and summary of the final Dice of the main experiments. Reads the records only.

  aggregation share per round and hospital: Krum from krum_log.csv (selected = share 1); the original runs had no
  such log, so they were rerun as <--krum-exp> (only the log added; the script checks that the final Dice of the rerun
  is bitwise identical to the original; for BraTS only seed 0 was rerun); FLTrust from trust_share of fltrust_log;
  EviFL from weight_share of protocol_log; Trimmed-Mean trims coordinate-wise without hospital-level decisions and is
  not counted.
  Definition (fixed before looking at the results): a share < half of the hospital's data share counts as suppressed.
     identification rate = fraction of hospital-rounds in which degraded hospitals are suppressed;
     false-suppression rate = fraction of hospital-rounds in which normal hospitals are suppressed.
Output: results/formal/<dataset>/<tag>_identify.md, <exp>_dice.md
Usage: PFL_DATASET=lgg python src/analysis/stats_identify.py --tag L-E08 --exps L-E03,L-E04 --krum-exp L-E08K
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from config_paths import DATASET  # noqa: E402
from dataset import ROOT, load_split  # noqa: E402
from degrade import SCENARIOS  # noqa: E402

METHODS = ["krum", "fltrust", "ours"]
SITES = sorted(load_split()["clients"])


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def shares(method, sd):
    """{(round, hospital): share}."""
    if method == "ours":
        return {(int(r["round"]), r["site"]): float(r["weight_share"]) for r in read(sd / "protocol_log.csv")}
    if method == "fltrust":
        return {(int(r["round"]), r["site"]): float(r["trust_share"]) for r in read(sd / "fltrust_log.csv")}
    chosen = {int(r["round"]): r["site"] for r in read(sd / "krum_log.csv")}
    return {(t, s): float(chosen[t] == s) for t in chosen for s in SITES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--exps", required=True)
    ap.add_argument("--krum-exp", required=True, help="experiment holding the Krum reruns with logs")
    args = ap.parse_args()
    d = ROOT / "results" / "formal" / DATASET
    split = load_split()
    n = {s: sum(split["patients"][p]["n_slices"] for p in c["train"]) for s, c in split["clients"].items()}
    data_share = {s: v / sum(n.values()) for s, v in n.items()}
    lines = [f"# {args.tag} identification and false suppression ({DATASET})", "", "A share < half of the data share counts as \"suppressed\". Trimmed-Mean has no hospital-level decisions and is not counted.", "",
             "| Experiment | Scenario | Degraded hospitals | Method | Runs | Mean share of degraded hospitals (data share) | Identification | False suppression |", "|---|---|---|---|---|---|---|---|"]
    for exp in args.exps.split(","):
        for sc_dir in sorted(p for p in (d / exp).iterdir() if p.is_dir()):
            sc = sc_dir.name
            bad = sorted(SCENARIOS.get(sc, {}))
            for m in METHODS:
                runs = sorted((sc_dir / m).glob("seed*"))
                if m == "krum":
                    runs = sorted((d / args.krum_exp / sc / m).glob("seed*"))
                    for sd in runs:
                        o = sc_dir / m / sd.name / "log.csv"
                        assert o.exists() and read(sd / "log.csv")[-1]["test_dice"] == read(o)[-1]["test_dice"], f"{sd} rerun differs from the original result"
                if not runs:
                    continue
                hit, miss, bs = [], [], []
                for sd in runs:
                    if not (sd / "model.pt").exists():
                        continue
                    sh = shares(m, sd)
                    for (_, s), v in sh.items():
                        low = v < 0.5 * data_share[s]
                        (hit if s in bad else miss).append(low)
                        if s in bad:
                            bs.append(v)
                dsb = sum(data_share[s] for s in bad)
                lines.append(f"| {exp} | {sc} | {', '.join(bad) or 'none'} | {m} | {len(runs)} | "
                             f"{np.mean(bs) * len(bad) if bs else 0:.3f} ({dsb:.3f}) | {f'{np.mean(hit):.1%}' if hit else '—'} | {np.mean(miss):.1%} |")
    (d / f"{args.tag}_identify.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    for exp in args.exps.split(","):
        out = [f"# {exp} final test Dice ({DATASET}, mean +- s.d.; in parentheses the number of seeds with a positive difference to EviFL)", "", "| Scenario | Method | Runs | Dice | Seeds with EviFL better |", "|---|---|---|---|---|"]
        for sc_dir in sorted(p for p in (d / exp).iterdir() if p.is_dir()):
            vals = {}
            for md in sorted(p for p in sc_dir.iterdir() if p.is_dir()):
                vals[md.name] = {sd.name: float(read(sd / "log.csv")[-1]["test_dice"]) for sd in sorted(md.glob("seed*")) if (sd / "model.pt").exists()}
            ours = vals.get("ours", {})
            for m, v in vals.items():
                if not v:
                    continue
                better = "—" if m == "ours" or not ours else f"{sum(ours[k] > v[k] for k in v if k in ours)}/{sum(k in ours for k in v)}"
                out.append(f"| {sc_dir.name} | {m} | {len(v)} | {np.mean(list(v.values())):.4f} ± {np.std(list(v.values()), ddof=1) if len(v) > 1 else 0:.4f} | {better} |")
        (d / f"{exp}_dice.md").write_text("\n".join(out) + "\n", encoding="utf-8")
        print("\n".join(out))


if __name__ == "__main__":
    main()

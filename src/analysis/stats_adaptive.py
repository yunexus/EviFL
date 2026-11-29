"""Adaptive auditing vs. full intensity in every round (Table 7, Table S30): cost and detection delay (EviFL of L-E03 vs. fixed audit intensity of L-E13).

  Reads protocol_log.csv and log.csv only. Cost: sum of the scoring sample sizes c_q over 50 rounds (savings of the
  cache not included). Detection delay: first round in which the degraded hospital (lowest mean quality score of the
  run) scores below the frozen q_floor.
Output: results/formal/<dataset>/C10_adaptive.md
Usage: python src/analysis/stats_adaptive.py --dataset lgg
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def one(sd, q_floor):
    rows = read(sd / "protocol_log.csv")
    cq = sum(int(r["c_q"] or 0) for r in rows)
    scored = sum(1 for r in rows if int(r["c_q"] or 0) > 0)
    qs = {}
    for r in rows:
        if r["Q"]:
            qs.setdefault(r["site"], []).append((int(r["round"]), float(r["Q"])))
    bad = min(qs, key=lambda s: np.mean([q for _, q in qs[s]]))
    low = [t for t, q in qs[bad] if q < q_floor]
    return cq, scored, len(rows), bad, low[0] if low else None, float(read(sd / "log.csv")[-1]["test_dice"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lgg")
    ap.add_argument("--adaptive", default="L-E03")
    ap.add_argument("--fixed", default="L-E13")
    ap.add_argument("--rules", default="src/evifl/config/aggregation_rules.json")
    ap.add_argument("--scenarios", default="S1,S2")
    args = ap.parse_args()
    d = ROOT / "results" / "formal" / args.dataset
    q_floor = json.loads((ROOT / args.rules).read_text(encoding="utf-8"))["q_floor"]
    lines = [f"# Savings of adaptive auditing ({args.dataset}, q_floor = {q_floor:.4f})", "",
             "| Scenario | Strategy | Runs | Sum of c_q over 50 rounds (mean) | Hospital-rounds with quality scoring | Degraded hospital | First round below q_floor | Final Dice (mean) |",
             "|---|---|---|---|---|---|---|---|"]
    for sc in args.scenarios.split(","):
        base = None
        for name, run in (("full intensity every round", d / args.fixed / sc / "ours_fixed"), ("adaptive", d / args.adaptive / sc / "ours")):
            res = [one(sd, q_floor) for sd in sorted(run.glob("seed*"))]
            cq = np.mean([r[0] for r in res])
            base = base or cq
            lines.append(f"| {sc} | {name} | {len(res)} | {cq:.0f} ({cq / base:.0%}) | {np.mean([r[1] / r[2] for r in res]):.0%} | {', '.join(sorted({r[3] for r in res}))} | "
                         f"{', '.join(str(r[4]) for r in res)} | {np.mean([r[5] for r in res]):.4f} |")
    (d / "C10_adaptive.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

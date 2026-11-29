"""Statistics of the data-substitution runs (L-E14, B-E14): per attack and seed the detection delay, false flags, replay verdicts and final Dice (compared with the attack-free run of the same seed).

  Reads protocol_log.csv and log.csv only; the detection rules and thresholds are frozen. The verdicts of the training
  runs are simulated from the true attack state (strategies.py); real replays are checked by
  src/experiments/replay_formal.py.
  Folders: results/formal/<dataset>/<exp>/S0_attack_<hospital>_<start round>_<payload>/ours/seed*; attack-free
  reference: <base exp>/S0/ours/seed*.
Output: results/formal/<dataset>/<exp>_summary.md
Usage: python src/analysis/stats_trace.py --dataset lgg --exp L-E14 --base L-E03
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lgg")
    ap.add_argument("--exp", default="L-E14")
    ap.add_argument("--base", default="L-E03", help="experiment holding the attack-free reference runs")
    args = ap.parse_args()
    d = ROOT / "results" / "formal" / args.dataset
    lines = [f"# {args.exp} data-substitution statistics ({args.dataset})", "",
             "| Attack | Seed | First detection round (delay) | Detected by | Replays: spot checks + flags | Flagged before the attack | Honest hospitals flagged | Final Dice | Attack-free Dice |",
             "|---|---|---|---|---|---|---|---|---|"]
    summary = []
    for run in sorted((d / args.exp).glob("S0_attack_*")):
        _, _, site, start, how = run.name.split("_", 4)
        how = f"{site} {how}" if args.exp.startswith("B-") else how
        start, res = int(start), []
        for sd in sorted((run / "ours").glob("seed*")):
            rows = read(sd / "protocol_log.csv")
            flagged = [r for r in rows if r["flag"] == "True"]
            atk = [int(r["round"]) for r in rows if r["tee"].endswith("inconsistent")]         # flagged by contribution detection or drawn by the random spot check (strategies.py), whichever comes first
            via = "spot check" if atk and next(r for r in rows if r["tee"].endswith("inconsistent"))["tee"].startswith("spot-") else "contribution"
            spots = sum(r["tee"].startswith("spot-") for r in rows)
            pre = sum(r["site"] == site and int(r["round"]) < start for r in flagged)
            honest = [r for r in flagged if r["site"] != site]
            dice = float(read(sd / "log.csv")[-1]["test_dice"])
            bp = d / args.base / "S0" / "ours" / sd.name / "log.csv"
            base = float(read(bp)[-1]["test_dice"]) if bp.exists() else float("nan")
            lines.append(f"| {how} | {sd.name[4:]} | {f'{atk[0]} ({atk[0] - start})' if atk else 'not detected'} | {via if atk else '-'} | {spots} + {len(flagged)} | {pre} | {len(honest)} | {dice:.4f} | {base:.4f} |")
            res.append((bool(atk), atk[0] - start if atk else None, len(honest), pre, dice, base))
        delays = [r[1] for r in res if r[0]]
        summary.append(f"| {how} | {sum(r[0] for r in res)}/{len(res)} | {np.median(delays) if delays else '—'} | {sum(r[2] for r in res)} | {sum(r[3] for r in res)} | "
                       f"{np.mean([r[4] for r in res]):.4f} | {np.mean([r[5] for r in res]):.4f} |")
    lines += ["", "## Summary per attack", "", "| Attack | Detected | Median delay (rounds) | Honest hospitals flagged (times) | Attacker flagged before the attack (times) | Mean Dice | Mean attack-free Dice |", "|---|---|---|---|---|---|---|"] + summary
    (d / f"{args.exp}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

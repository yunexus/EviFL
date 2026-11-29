"""Detection statistics of the supplementary experiments: reference-set sensitivity R-E01, rule-aware adaptive attacks A-E01, collusion of several hospitals C-E01.

  Reads the protocol records protocol_log.csv and log.csv only. The detection rules and thresholds are frozen; this
  script only counts.
  Per run: first detection round (first round whose tee field ends with "inconsistent", by contribution flag or random
           spot check), detection route, rounds in which the attacker was attacking before it was excluded,
           flags of honest hospitals, flags of the attacker before the attack, final Dice (compared with the attack-free
           run of the same seed).
  R-E01  for every reference-set variant: flags of honest hospitals in the attack-free runs (L0), compared with the
         formal reference set (L-E03 S0); the attack runs disable the random spot check (PFL_SPOT_P=0) and test
         contribution detection only, against the formal reference set with the spot check disabled as well
         (L-E14N).
  A-E01  intermittent attacks (only25: round 25 only; every5from10: rounds 10, 15, ...) and partial-slice attacks
         (noise20, maskflip20: only 20% of the slices changed).
  C-E01  two hospitals (HT, FG) substitute data simultaneously from round 10; detection is counted for each.
Output: results/formal/lgg/S-E_supp.md
Usage: python src/analysis/stats_supp.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from attack_spec import active, parse  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results" / "formal" / "lgg"
SEEDS = [f"seed{k}" for k in range(5)]


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def dice(sd):
    p = sd / "log.csv"
    return float(read(p)[-1]["test_dice"]) if p.exists() else float("nan")


def one(sd, spec):
    """Statistics of one attack run. spec is the attack description string."""
    rows = read(sd / "protocol_log.csv")
    sites, _, _ = parse(spec)
    out = {"dice": dice(sd), "base": dice(D / "L-E03" / "S0" / "ours" / sd.name), "per_site": {}}
    flagged = [r for r in rows if r["flag"] == "True"]
    out["honest_flags"] = sum(r["site"] not in sites for r in flagged)
    for s in sites:
        mine = [r for r in rows if r["site"] == s]
        on = [int(r["round"]) for r in mine if active(spec, s, int(r["round"]))]
        hit = [r for r in mine if r["tee"].endswith("inconsistent")]
        first = int(hit[0]["round"]) if hit else None
        via = ("spot check" if hit[0]["tee"].startswith("spot-") else "contribution") if hit else "—"
        # rounds in which the hospital was attacking and still aggregated before exclusion (effective attack rounds)
        used = sum(1 for r in mine if active(spec, s, int(r["round"])) and r["admitted"] == "True")
        pre = sum(1 for r in flagged if r["site"] == s and int(r["round"]) < min(on, default=10 ** 9))
        out["per_site"][s] = dict(first=first, delay=None if first is None else first - on[0], via=via, on=len(on), used=used, pre=pre)
    return out


def attack_runs(exp):
    """{attack description: [(seed, statistics)]}; the attack description is recovered from the folder name."""
    res = {}
    for run in sorted((D / exp).glob("S0_attack_*")):
        site, sched, kind = run.name[len("S0_attack_"):].split("_", 2)
        spec = f"{site}:{sched}:{kind}"
        for sd in sorted((run / "ours").glob("seed*")):
            if (sd / "log.csv").exists():
                res.setdefault(spec, []).append((sd.name, one(sd, spec)))
    return res


def fmt_site(st):
    return f"{st['first']} ({st['delay']})" if st["first"] is not None else "not detected"


def detail(lines, res):
    lines += ["| Attack | Seed | Hospital | First detection round (delay) | Route | Attack rounds | Rounds still aggregated during the attack | Flagged before the attack | Honest hospitals flagged | Final Dice | Attack-free Dice |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for spec, runs in res.items():
        for seed, r in runs:
            for s, st in r["per_site"].items():
                lines.append(f"| {spec} | {seed[4:]} | {s} | {fmt_site(st)} | {st['via']} | {st['on']} | {st['used']} | {st['pre']} | {r['honest_flags']} | {r['dice']:.4f} | {r['base']:.4f} |")


def summary(lines, res, label=None):
    lines += [f"| {label or 'Attack'} | Hospital | Detected | Median delay (rounds) | Rounds still aggregated during the attack (mean) | Honest hospitals flagged (times) | Mean Dice | Mean attack-free Dice |",
              "|---|---|---|---|---|---|---|---|"]
    for spec, runs in res.items():
        for s in parse(spec)[0]:
            st = [r["per_site"][s] for _, r in runs]
            dl = [x["delay"] for x in st if x["first"] is not None]
            lines.append(f"| {spec} | {s} | {len(dl)}/{len(st)} | {np.median(dl) if dl else '—'} | {np.mean([x['used'] for x in st]):.1f} | "
                         f"{sum(r['honest_flags'] for _, r in runs)} | {np.mean([r['dice'] for _, r in runs]):.4f} | {np.mean([r['base'] for _, r in runs]):.4f} |")


def clean_flags(run_dir):
    """Attack-free runs: number of flagged hospital-rounds and final Dice per seed."""
    out = []
    for sd in sorted(run_dir.glob("seed*")):
        if (sd / "log.csv").exists():
            out.append((sum(r["flag"] == "True" for r in read(sd / "protocol_log.csv")), dice(sd)))
    return out


def main():
    lines = ["# Supplementary experiments: detection statistics (lgg)", "", "All detection rules and thresholds are frozen. Delay = first detection round - first attack round.", ""]
    # R-E01 reference-set sensitivity (contribution detection)
    lines += ["## R-E01 reference-set sensitivity: contribution detection", "",
              "The reference-set variants are used only for the server-side contribution evaluation (leave-one-out loss on the reference set); for the sensitivity of the quality calibration see R-E02_refsens.md. "
              "The attack runs disable the random spot check and test contribution detection only.", "",
              "| Reference set | Attack-free: flagged hospital-rounds (sum over 5 seeds) | Attack-free mean Dice | noise detected | noise median delay | maskflip detected | maskflip median delay | Honest hospitals flagged under attack (times) |",
              "|---|---|---|---|---|---|---|---|"]
    variants = [("formal (about 10% of the patients of each hospital)", D / "L-E03" / "S0" / "ours", D / "L-E14N")]
    variants += [(v, D / f"R-E01_{v}" / "S0" / "ours", D / f"R-E01_{v}") for v in ("small1", "contam10", "singleCS")]
    for name, clean_dir, atk_dir in variants:
        cf = clean_flags(clean_dir)
        if not cf:
            continue
        cells = []
        honest = 0
        for kind in ("noise", "maskflip"):
            spec = f"HT:10:{kind}"
            runs = [one(sd, spec) for sd in sorted((atk_dir / f"S0_attack_HT_10_{kind}" / "ours").glob("seed*")) if (sd / "log.csv").exists()]
            dl = [r["per_site"]["HT"]["delay"] for r in runs if r["per_site"]["HT"]["first"] is not None]
            honest += sum(r["honest_flags"] for r in runs)
            cells += [f"{len(dl)}/{len(runs)}", f"{np.median(dl) if dl else '—'}"]
        lines.append(f"| {name} | {sum(c[0] for c in cf)} ({len(cf)} runs) | {np.mean([c[1] for c in cf]):.4f} | {' | '.join(cells)} | {honest} |")
    # A-E01, C-E01
    for exp, title in (("A-E01", "rule-aware adaptive attacks"), ("C-E01", "collusion of several hospitals")):
        res = attack_runs(exp)
        if not res:
            continue
        lines += ["", f"## {exp} {title}", ""]
        summary(lines, res)
        lines += ["", "### Per run", ""]
        detail(lines, res)
    (D / "S-E_supp.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

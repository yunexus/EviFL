"""Summary of the revision experiments: E1 predictive attacker, E14V sustained attack (VRF rule), E2 cross-stage binding comparison, E3 malicious updates, E3b floorfix.
Reads protocol_log.csv and log.csv under results/formal/<dataset>/<exp>/... only, no training. Missing runs are skipped and
the number of seeds is reported.
Usage: python src/analysis/stats_rev.py -> results/formal/REV_summary.md
"""
import csv
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "results" / "formal"
ATK = {"lgg": "HT", "brats2021": "UPENN"}
DN = {"lgg": "LGG", "brats2021": "BraTS 2021"}


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def final_dice(sd):
    return float(read(sd / "log.csv")[-1]["test_dice"])


def runs(ds, exp, tag, method):
    d = F / ds / exp / tag / method
    return [sd for sd in sorted(d.glob("seed*")) if (sd / "model.pt").exists()]


def first_detect(rows, site, start):
    """-> (detection round, route) or (None, ""): first round in which the forensic replay reports "inconsistent"."""
    for r in rows:
        t = int(r["round"])
        if r["site"] == site and t >= start and r["tee"].endswith("inconsistent"):
            return t, ("spot check" if r["tee"].startswith("spot-") else "contribution")
    return None, ""


def share_until(rows, site, start, end=None):
    """Mean aggregation share of the attacker in rounds [start, end) (excluded or non-update rounds count as 0)."""
    v = [float(r["weight_share"] or 0) for r in rows if r["site"] == site and int(r["round"]) >= start and (end is None or int(r["round"]) < end)]
    return float(np.mean(v)) if v else float("nan")


def fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def e1(ds, out):
    import sys
    sys.path.insert(0, str(ROOT / "src" / "evifl"))
    import paths  # noqa: F401
    import attack_spec as A
    site = ATK[ds]
    pre = "L" if ds == "lgg" else "B"
    out += [f"## E1 predictive attacker ({DN[ds]}; from round 10 {site} substitutes data only in rounds in which the old rule does not draw it)", "",
            "| Spot-check rule | Attack | Seeds | Detected | Detection round (route) | Cheating rounds before detection | Random spot checks / of which in cheating rounds | Final Dice |", "|---|---|---|---|---|---|---|---|"]
    for rule, exp in (("old: public seed hash", f"{pre}-E21P"), ("new: VRF after commitment", f"{pre}-E21V")):
        for atk in (("noise", "maskdrop50") if ds == "lgg" else ("noise",)):
            rr = runs(ds, exp, f"S0_attack_{site}_dodge10_{atk}", "ours")
            det, cheat, spots, dice = [], [], [], []
            for sd in rr:
                seed = int(sd.name[4:])
                rows = read(sd / "protocol_log.csv")
                t, how = first_detect(rows, site, 10)
                det.append(f"{t} ({how})" if t else "not detected")
                end = t if t else 51
                cr = [x for x in range(10, end) if A.active(f"{site}:dodge10:{atk}", site, x, seed=seed)]
                cheat.append(len(cr) + (1 if t else 0))
                sp = {int(r["round"]) for r in rows if r["site"] == site and r["tee"].startswith("spot-") and int(r["round"]) >= 10}
                spots.append(f"{len(sp)}/{len(sp & set(cr + ([t] if t else [])))}")
                dice.append(final_dice(sd))
            if rr:
                out.append(f"| {rule} | {atk} | {len(rr)} | {sum(d != 'not detected' for d in det)}/{len(rr)} | {', '.join(det)} | {', '.join(map(str, cheat))} | "
                           f"{', '.join(map(str, spots))} | {np.mean(dice):.4f} |")
    out += ["", "\"Random spot checks / of which in cheating rounds\": number of rounds from round 10 in which the attacker was drawn for a random replay, and how many of them were rounds in which it was substituting data. Under the old rule the predictive attacker cheats only in rounds in which it is not drawn, so the latter should be 0 and only contribution detection can catch it.", ""]


def e14v(ds, out):
    site_list = ("HT",) if ds == "lgg" else ("UPENN", "CPTAC")
    exp = "L-E14V" if ds == "lgg" else "B-E14V"
    out += [f"## Sustained data substitution under the VRF spot-check rule ({DN[ds]}, data substituted in every round from round 10)", "",
            "| Attacker | Attack | Seeds | Detected | Delay (rounds) | Route | Final Dice |", "|---|---|---|---|---|---|---|"]
    for site in site_list:
        for atk in ("noise", "maskdrop50"):
            rr = runs(ds, exp, f"S0_attack_{site}_10_{atk}", "ours")
            if not rr:
                continue
            ds_ = [first_detect(read(sd / "protocol_log.csv"), site, 10) for sd in rr]
            lat = [t - 10 for t, _ in ds_ if t]
            out.append(f"| {site} | {atk} | {len(rr)} | {len(lat)}/{len(rr)} | median {st.median(lat) if lat else '-'} ({', '.join(map(str, lat))}) | "
                       f"{', '.join(h for _, h in ds_ if h)} | {np.mean([final_dice(sd) for sd in rr]):.4f} |")
    out.append("")


def e2(ds, out):
    site = ATK[ds]
    pre = "L" if ds == "lgg" else "B"
    ref = {"lgg": ("L-E03", "S1"), "brats2021": ("B-E12", "BS1L")}[ds]
    s0 = {"lgg": ("L-E03", "S0"), "brats2021": ("B-E12", "S0")}[ds]
    out += [f"## E2 cross-stage binding comparison ({DN[ds]}: {site} enrols clean data and is scored on clean data, but from round 1 trains on its degraded data of the noise x1 scenario, slice by slice identical to the reference row)", "",
            "| Run | Represented scheme and attack | Seeds | Mean share of the attacker | Detected / detection round | Final Dice |", "|---|---|---|---|---|---|"]
    spec = [("ours_nodetect", "training not verified: self-reported scores, unbound scores, trusted training + independent scoring (A1), bound scores without training verification (A1, A2)"),
            ("ours_spotonly", "random spot-check replay only: trusted training + independent scoring under A2"),
            ("ours", "EviFL (A1, A2)")]
    for m, desc in spec:
        rr = runs(ds, f"{pre}-E22R", f"S0_attack_{site}_1_scen{ref[1]}", m)
        if not rr:
            continue
        sh, det, dice = [], [], []
        for sd in rr:
            rows = read(sd / "protocol_log.csv")
            sh.append(share_until(rows, site, 1))
            t, _ = first_detect(rows, site, 1)
            det.append(t)
            dice.append(final_dice(sd))
        out.append(f"| {m} | {desc} | {len(rr)} | {np.mean(sh):.3f} | {sum(t is not None for t in det)}/{len(rr)}; {', '.join(str(t) if t else '—' for t in det)} | {np.mean(dice):.4f} |")
    for lab, (e, sc), m in (("reference: degraded data enrolled honestly (EviFL)", ref, "ours"), ("reference: degraded data enrolled honestly (FedAvg)", ref, "fedavg"),
                            ("reference: no degradation (FedAvg)", s0, "fedavg"), ("reference: no degradation (EviFL)", s0, "ours")):
        rr = runs(ds, e, sc, m)
        if rr:
            shv = [share_until(read(sd / "protocol_log.csv"), site, 1) for sd in rr] if m == "ours" else None
            out.append(f"| {lab} | - | {len(rr)} | {fmt(np.mean(shv)) if shv else 'by data share'} | - | {np.mean([final_dice(sd) for sd in rr]):.4f} |")
    out.append("")


def e3(ds, out):
    site = ATK[ds]
    pre = "L" if ds == "lgg" else "B"
    out += [f"## E3 malicious updates ({DN[ds]}: {site} trains on its enrolled good data with a normal quality score and from round 10 submits rewritten updates)", "",
            "| Attack | Method | Seeds | Mean share of the attacker before detection | Detection round | Lowest Dice during the attack | Final Dice |", "|---|---|---|---|---|---|---|"]
    for atk in (("signflip", "scale3") if ds == "lgg" else ("signflip",)):
        for m in ("ours", "ours_nocons"):
            rr = runs(ds, f"{pre}-E23", f"S0_attack_{site}_10_{atk}", m)
            if not rr:
                continue
            sh, det, low, dice = [], [], [], []
            for sd in rr:
                rows = read(sd / "protocol_log.csv")
                t, _ = first_detect(rows, site, 10)
                det.append(t)
                sh.append(share_until(rows, site, 10, t))
                curve = [float(r["test_dice"]) for r in read(sd / "log.csv")]
                low.append(min(curve[10:]))
                dice.append(curve[-1])
            out.append(f"| {atk} | {m} | {len(rr)} | {np.mean(sh):.3f} | {', '.join(str(t) if t else '—' for t in det)} | {np.mean(low):.4f} | {np.mean(dice):.4f} |")
    out.append("")


def e3b(out):
    ds = "brats2021"
    out += ["## E3b floor rule using the quality score without the consistency penalty (BraTS 2021, exploratory)", "",
            "| Scenario | Method | Seeds | Non-update rounds (sum over 5 seeds) | Final Dice |", "|---|---|---|---|---|"]
    for sc, ref in (("BS1L", "B-E12"), ("BSLab", "B-E20")):
        for lab, exp, m in (("full scheme", ref, "ours"), ("floorfix", "B-E13F", "ours_floorfix")):
            rr = runs(ds, exp, sc, m)
            if rr:
                sk = sum(len({r["round"] for r in read(sd / "protocol_log.csv") if r["skip"]}) for sd in rr)
                out.append(f"| {sc} | {lab} | {len(rr)} | {sk} | {np.mean([final_dice(sd) for sd in rr]):.4f} |")
    out.append("")


def main():
    out = ["# Summary of the revision experiments (generated by stats_rev.py)", ""]
    for ds in ("lgg", "brats2021"):
        for f in (e1, e14v, e2, e3):
            try:
                f(ds, out)
            except Exception as ex:                 # do not stop when runs are incomplete
                out += [f"({f.__name__} / {ds} summary failed: {ex})", ""]
    e3b(out)
    (F / "REV_summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()

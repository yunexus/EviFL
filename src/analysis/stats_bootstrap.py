"""Paired hierarchical bootstrap of the main results and redefinition of the multiple-comparison families. Reads the records only, CPU only.

Definitions
  Methods: fedavg, krum, trimmed, fltrust, ours (EviFL); training seeds seed0-seed4. A difference is always EviFL - control.
  Dice (per patient, patient_dice.json), paired hierarchical bootstrap, B = 10000, fixed random seed (derived from the
  dataset/scenario name, independent of which other scenarios are included):
    each replicate (1) resamples the 5 training seeds with replacement (the same seeds for all 5 methods, keeping the pairing);
         (2) for every drawn seed position resamples the test patients with replacement, stratified by hospital (each
             hospital keeps its number of patients; the same patients for all 5 methods);
         (3) computes the mean Dice of each method over all (seed position, patient) pairs and the differences
             EviFL - each control.
    Point estimate = value on the original data (mean per-patient Dice over the 5 seeds, equal to the mean test_dice of the
    last row of each log.csv).
    95% interval = bootstrap percentile interval (2.5%, 97.5%). Win fraction = fraction of replicates with difference > 0.
    Two-sided bootstrap p = 2 min(P(diff <= 0), P(diff >= 0)), capped at 1; a value of 0 is set to the lower limit 1/B
    (reported as < 1e-4; Holm also uses 1/B).
  HD95: when per-patient values exist (hd95_patients.csv, eval_hd95.py --patients), the same resamples as for Dice are
    used for a patient-level bootstrap, restricted to patients whose HD95 is defined in all runs; otherwise only the
    per-model means (hd95_models.csv) are used, in a seed-level paired bootstrap (sharing the seeds drawn in step (1)
    with Dice). Smaller HD95 is better: win fraction = fraction with difference < 0.
    Limitation: with only 5 seeds the seed-level bootstrap distribution is very discrete (at most 126 distinct
    resamples); if the 5 seed differences share a sign, p is at the lower limit, the interval is too narrow and p
    optimistic; for reference only.
  Multiple-comparison families: one family per dataset x metric; within a family, EviFL against the 4 controls x all
    (complete) scenarios of the dataset, Holm-corrected; no "main scenarios" are selected. The HD95 family contains only
    scenarios with HD95 records.
  Complete scenario: model.pt, log.csv and patient_dice.json exist for all 5 methods x seed0-seed4; incomplete scenarios
    are skipped entirely and listed in the output.
  Comparison with the earlier test: earlier test = results/formal/<dataset>/<exp>_sig.md (patients first averaged over
    the seeds, then Wilcoxon, Holm within the table); the conclusions "p < 0.05 after Holm or not" are compared.
Output: results/formal/<dataset>/S-E1_bootstrap.md and S-E1_bootstrap.csv
Usage: CUDA_VISIBLE_DEVICES="" PFL_DATASET=lgg python src/analysis/stats_bootstrap.py
     (run once each for brats2021 and brats_africa as well; PFL_DATASET selects the split file)
"""
import csv
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from config_paths import DATASET  # noqa: E402
from dataset import ROOT, load_split  # noqa: E402

from scenario_names import ORDER, display  # noqa: E402

B = 10000
METHODS = ["fedavg", "krum", "trimmed", "fltrust", "ours"]
CONTROLS = ["fedavg", "krum", "trimmed", "fltrust"]
SEEDS = [f"seed{k}" for k in range(5)]
# (experiment, internal scenario) per dataset; incomplete scenarios are skipped automatically
EXPS = {
    "lgg": [("L-E03", "S0"), ("L-E03", "S1"), ("L-E03", "S2"), ("L-E04", "S6b"),
            ("L-E20", "SB"), ("L-E20", "SMo"), ("L-E20", "SLab")],
    "brats2021": [("B-E12", "S0"), ("B-E12", "BS1S"), ("B-E12", "BS1L"), ("B-E12", "BS2"),
                  ("B-E04", "BR1"), ("B-E04", "BR2"), ("B-E04", "BR3"), ("B-E20", "BSB"), ("B-E20", "BSLab")],
    "brats_africa": [("A-2", "S0")],
}
NAME = {"fedavg": "FedAvg", "krum": "Krum", "trimmed": "Trimmed mean", "fltrust": "FLTrust", "ours": "EviFL"}


def holm(p):
    order = np.argsort(p)
    adj, m, run = np.empty(len(p)), len(p), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def load_scenario(d, exp, sc):
    """Return (per-patient Dice array [method, seed, patient], patient list, maximum deviation from log.csv) or (None, description of what is missing)."""
    miss, data = [], {}
    for m in METHODS:
        for s in SEEDS:
            rd = d / exp / sc / m / s
            if not all((rd / f).exists() for f in ("model.pt", "log.csv", "patient_dice.json")):
                miss.append(f"{m}/{s}")
                continue
            pdj = json.loads((rd / "patient_dice.json").read_text(encoding="utf-8"))
            logd = float(list(csv.DictReader(open(rd / "log.csv", encoding="utf-8")))[-1]["test_dice"])
            data[m, s] = ({p: v["dice"] for p, v in pdj.items()}, {p: v.get("site") for p, v in pdj.items()}, logd)
    if miss:
        return None, miss
    pats = sorted(set.intersection(*[set(v[0]) for v in data.values()]))
    allp = set.union(*[set(v[0]) for v in data.values()])
    D = np.array([[[data[m, s][0][p] for p in pats] for s in SEEDS] for m in METHODS])
    err = max(abs(np.mean(list(v[0].values())) - v[2]) for v in data.values())
    sites = data["ours", "seed0"][1]
    return (D, pats, err, len(allp) - len(pats), sites), None


def load_hd95(d):
    f = d / "hd95_models.csv"
    out = {}
    if f.exists():
        for r in csv.DictReader(open(f, encoding="utf-8")):
            try:
                out[r["exp"], r["scenario"], r["method"], r["seed"]] = float(r["hd95_mean"])
            except ValueError:
                pass
    return out


def load_hd95_patients(d):
    """Per-patient HD95 (output of eval_hd95.py --patients): {(experiment, scenario, method, seed, patient): HD95 or nan}; empty if the file does not exist."""
    f = d / "hd95_patients.csv"
    out = {}
    if f.exists():
        for r in csv.DictReader(open(f, encoding="utf-8")):
            out[r["exp"], r["scenario"], r["method"], r["seed"], r["patient"]] = float(r["hd95"]) if r["hd95"] else np.nan
    return out


def pval(diff):
    p = 2 * min(np.mean(diff <= 0), np.mean(diff >= 0))
    return float(min(1.0, max(p, 1.0 / B)))


def fmt_p(p):
    return "< 1e-4" if p <= 1.0 / B + 1e-12 else f"{p:.2g}"


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def parse_old(d):
    """Earlier test <exp>_sig.md: {(experiment, scenario, method): (Holm p, significant)}."""
    out = {}
    for exp in sorted({e for e, _ in EXPS[DATASET]}):
        f = d / f"{exp}_sig.md"
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) == 9 and c[1] in CONTROLS and re.match(r"^[\d.e+-]+", c[8]):
                out[exp, c[0], c[1]] = (float(c[8].split()[0]), c[8].endswith("*"), c[6])
    return out


def main():
    d = ROOT / "results" / "formal" / DATASET
    split = load_split()
    site_of = {p: h for h, c in split["clients"].items() for p in c["test"]}
    hd = load_hd95(d)
    hdp = load_hd95_patients(d)
    scen, skipped, notes = [], [], []
    for exp, sc in EXPS[DATASET]:
        if not (d / exp / sc).is_dir():
            skipped.append(f"{display(DATASET, sc)} ({exp}/{sc}): folder does not exist")
            continue
        res, miss = load_scenario(d, exp, sc)
        if res is None:
            skipped.append(f"{display(DATASET, sc)} ({exp}/{sc}): {len(miss)} runs missing ({', '.join(miss[:6])}{' ...' if len(miss) > 6 else ''})")
            continue
        D, pats, err, ndrop, sites = res
        bad = [p for p in pats if p not in site_of or (sites.get(p) and sites[p] != site_of[p])]
        if bad:
            notes.append(f"{exp}/{sc}: {len(bad)} patients not in the test set of the split file or with a different hospital ({bad[:3]}); the site in patient_dice.json is used")
        if ndrop:
            notes.append(f"{exp}/{sc}: {ndrop} patients not present in all runs, excluded")
        if err > 1e-6:
            notes.append(f"{exp}/{sc}: maximum difference between the per-patient mean and test_dice of log.csv {err:.2e}")
        H = np.array([[hd.get((exp, sc, m, s), np.nan) for s in SEEDS] for m in METHODS])
        H = None if np.isnan(H).any() else H
        if H is None:
            notes.append(f"{display(DATASET, sc)} ({exp}/{sc}): no complete HD95 records in hd95_models.csv; Dice only, not in the HD95 family")
        hosp = [site_of.get(p, sites.get(p)) for p in pats]
        # with per-patient HD95, bootstrap at patient level: only patients whose HD95 is defined in all runs (undefined if empty on one side only)
        Hp = np.array([[[hdp.get((exp, sc, m, s_, p), np.inf) for p in pats] for s_ in SEEDS] for m in METHODS]) if hdp else None
        if Hp is not None and np.isinf(Hp).any():
            Hp = None
        if Hp is not None:
            ok = ~np.isnan(Hp).any(axis=(0, 1))
            notes.append(f"{display(DATASET, sc)}: HD95 from per-patient values ({int(ok.sum())}/{len(pats)} patients defined in all runs)")
            Hp = (Hp, ok)
        scen.append(dict(exp=exp, sc=sc, D=D, pats=pats, hosp=hosp, H=H, Hp=Hp))
    scen.sort(key=lambda s: ORDER.index((DATASET, s["sc"])) if (DATASET, s["sc"]) in ORDER else 999)

    rows_m, rows_c = [], []   # main table (scenario x method) and comparison table (scenario x control)
    for s in scen:
        rng = np.random.default_rng(zlib.crc32(f"S-E1/{DATASET}/{s['exp']}/{s['sc']}".encode()))
        D, P = s["D"], len(s["pats"])
        S = rng.integers(0, 5, size=(B, 5))          # (1) resample the training seeds (shared by all methods)
        C = np.zeros((B, 5, P), dtype=np.float32)     # (2) patient counts resampled within each seed position, stratified by hospital (shared by all methods)
        hosp = np.array(s["hosp"])
        for h in sorted(set(s["hosp"])):
            idx = np.where(hosp == h)[0]
            C[:, :, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=(B, 5))
        bd = {}
        for i, m in enumerate(METHODS):               # (3) bootstrap mean Dice of each method
            bd[m] = np.einsum("bjp,bjp->b", D[i].astype(np.float32)[S], C, dtype=np.float64) / (5 * P)
        pt = {m: float(D[i].mean()) for i, m in enumerate(METHODS)}
        bh, ph = {}, {}
        if s["Hp"] is not None:
            Hv, ok = s["Hp"]
            Cv = C[:, :, ok].astype(np.float64)
            for i, m in enumerate(METHODS):
                bh[m] = np.einsum("bjp,bjp->b", Hv[i][:, ok][S], Cv) / Cv.sum(axis=(1, 2))
                ph[m] = float(Hv[i][:, ok].mean())
        elif s["H"] is not None:
            for i, m in enumerate(METHODS):
                bh[m] = s["H"][i][S].mean(axis=1)
                ph[m] = float(s["H"][i].mean())
        name = display(DATASET, s["sc"])
        for m in METHODS:
            r = dict(dataset=DATASET, exp=s["exp"], scenario=s["sc"], name=name, method=m, n_patients=P,
                     dice=pt[m], hd95=ph.get(m, np.nan))
            if m != "fedavg":
                x = bd[m] - bd["fedavg"]
                r.update(dice_vs_fedavg=pt[m] - pt["fedavg"], dice_vs_fedavg_lo=ci(x)[0], dice_vs_fedavg_hi=ci(x)[1])
                if bh:
                    y = bh[m] - bh["fedavg"]
                    r.update(hd95_vs_fedavg=ph[m] - ph["fedavg"], hd95_vs_fedavg_lo=ci(y)[0], hd95_vs_fedavg_hi=ci(y)[1])
            rows_m.append(r)
        for c in CONTROLS:
            x = bd["ours"] - bd[c]
            r = dict(dataset=DATASET, exp=s["exp"], scenario=s["sc"], name=name, control=c,
                     dice_diff=pt["ours"] - pt[c], dice_lo=ci(x)[0], dice_hi=ci(x)[1], dice_win=float(np.mean(x > 0)), dice_p=pval(x))
            if bh:
                y = bh["ours"] - bh[c]
                r.update(hd95_diff=ph["ours"] - ph[c], hd95_lo=ci(y)[0], hd95_hi=ci(y)[1], hd95_win=float(np.mean(y < 0)), hd95_p=pval(y))
            rows_c.append(r)
    if not rows_c:
        print("no complete scenario"); return
    # one family per metric; within a family, 4 controls x all scenarios
    pd_ = np.array([r["dice_p"] for r in rows_c])
    for r, a in zip(rows_c, holm(pd_)):
        r["dice_p_holm"] = float(a)
    ih = [i for i, r in enumerate(rows_c) if "hd95_p" in r]
    if ih:
        for i, a in zip(ih, holm(np.array([rows_c[i]["hd95_p"] for i in ih]))):
            rows_c[i]["hd95_p_holm"] = float(a)

    # comparison with the earlier test
    old = parse_old(d)
    changes, same, cmp_n = [], 0, 0
    for r in rows_c:
        o = old.get((r["exp"], r["scenario"], r["control"]))
        if o is None:
            continue
        cmp_n += 1
        new_sig = r["dice_p_holm"] < 0.05
        if new_sig != o[1]:
            changes.append((r, o, new_sig))
        else:
            same += 1
        try:
            if abs(float(o[2]) - r["dice_diff"]) > 1e-4:
                notes.append(f"{r['exp']}/{r['scenario']}/{r['control']}: patient-level mean difference {o[2]} of the earlier table differs from the point estimate {r['dice_diff']:+.4f} of this script")
        except ValueError:
            pass

    # ---- write the CSV ----
    keys = ["dataset", "exp", "scenario", "name", "row_type", "method", "control", "n_patients", "dice", "hd95",
            "dice_vs_fedavg", "dice_vs_fedavg_lo", "dice_vs_fedavg_hi", "hd95_vs_fedavg", "hd95_vs_fedavg_lo", "hd95_vs_fedavg_hi",
            "dice_diff", "dice_lo", "dice_hi", "dice_win", "dice_p", "dice_p_holm",
            "hd95_diff", "hd95_lo", "hd95_hi", "hd95_win", "hd95_p", "hd95_p_holm"]
    with open(d / "S-E1_bootstrap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows_m:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in dict(r, row_type="method mean").items()})
        for r in rows_c:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in dict(r, row_type="EviFL vs control").items()})

    # ---- write the Markdown ----
    nd = len(rows_c)
    L = [f"# S-E1 paired hierarchical bootstrap and Holm correction ({DATASET})", "",
         f"- Dice: paired hierarchical bootstrap, B = {B}, fixed random seed (CRC32 of the dataset/scenario name). Each replicate (1) resamples the 5 training seeds with replacement (identical for all methods); "
         "(2) within each drawn seed resamples the test patients with replacement, stratified by hospital (identical for all methods); (3) computes the mean Dice of each method and the differences. "
         "The point estimate is the value on the original data; the interval is the 95% percentile interval; win fraction = fraction of replicates with difference > 0; "
         "two-sided p = 2 min(P(diff <= 0), P(diff >= 0)), lower limit 1/B, reported as < 1e-4.",
         ("- HD95 (mm for the BraTS datasets, voxels for LGG): per-patient values, with the same resamples as Dice (seeds + patients stratified by hospital), restricted to patients whose HD95 is defined in all runs (see the notes below). Smaller HD95 is better; win = difference < 0."
          if any(x["Hp"] is not None for x in scen) else
          "- HD95 (mm): only the per-model means are available, **no per-patient values**, so only a seed-level paired bootstrap is done (the 5 training seeds are resampled, the patients are not). "
          "With only 5 seeds the bootstrap distribution is very discrete; if the 5 seed differences share a sign, p is at the lower limit, the interval is too narrow and p optimistic; for reference only. Smaller HD95 is better; win = difference < 0."),
         f"- Multiple-comparison families: one family per dataset x metric. Dice family of this dataset = EviFL against 4 controls x all {len(scen)} scenarios ({nd} comparisons); "
         f"HD95 family = {len(ih) // 4} scenarios with HD95 records x 4 ({len(ih)} comparisons). Holm correction within each family; no \"main scenarios\" are selected.",
         "- A difference is always EviFL - control (in the main table, the method - FedAvg).", ""]
    if skipped:
        L += ["**Skipped scenarios (incomplete)**: ", ""] + [f"- {x}" for x in skipped] + [""]
    L += ["## Table 1 Means of the methods and differences to FedAvg", "",
          "| Scenario | Method | Mean Dice | Difference to FedAvg [95% CI] | Mean HD95 | Difference to FedAvg [95% CI] |", "|---|---|---|---|---|---|"]
    for r in rows_m:
        dv = "—" if r["method"] == "fedavg" else f"{r['dice_vs_fedavg']:+.4f} [{r['dice_vs_fedavg_lo']:+.4f}, {r['dice_vs_fedavg_hi']:+.4f}]"
        hm = "—" if np.isnan(r["hd95"]) else f"{r['hd95']:.2f}"
        hv = "—" if r["method"] == "fedavg" or "hd95_vs_fedavg" not in r else \
            f"{r['hd95_vs_fedavg']:+.2f} [{r['hd95_vs_fedavg_lo']:+.2f}, {r['hd95_vs_fedavg_hi']:+.2f}]"
        L.append(f"| {r['name']} | {NAME[r['method']]} | {r['dice']:.4f} | {dv} | {hm} | {hv} |")
    L += ["", "## Table 2 EviFL against each control (difference = EviFL - control)", "",
          "| Scenario | Control | Dice difference [95% CI] | Win fraction | p | p (Holm) | HD95 difference [95% CI] | Win fraction | p | p (Holm) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows_c:
        a = f"{r['dice_diff']:+.4f} [{r['dice_lo']:+.4f}, {r['dice_hi']:+.4f}] | {r['dice_win']:.3f} | {fmt_p(r['dice_p'])} | " \
            f"{fmt_p(r['dice_p_holm'])}{' *' if r['dice_p_holm'] < 0.05 else ''}"
        h = (f"{r['hd95_diff']:+.2f} [{r['hd95_lo']:+.2f}, {r['hd95_hi']:+.2f}] | {r['hd95_win']:.3f} | {fmt_p(r['hd95_p'])} | "
             f"{fmt_p(r['hd95_p_holm'])}{' *' if r['hd95_p_holm'] < 0.05 else ''}") if "hd95_p" in r else "— | — | — | —"
        L.append(f"| {r['name']} | {NAME[r['control']]} | {a} | {h} |")
    L += ["", "* marks p < 0.05 after Holm correction within the family.", "",
          "## Comparison with the earlier test (Dice, p < 0.05 after Holm or not)", "",
          f"Earlier test: patients first averaged over the 5 seeds, then paired Wilcoxon, Holm correction within each experiment table ({', '.join(e + '_sig.md' for e in sorted({e for e, _ in EXPS[DATASET]}) if (d / f'{e}_sig.md').exists())}). "
          f"{cmp_n} comparisons can be matched: {same} with the same conclusion, {len(changes)} changed.", ""]
    if changes:
        L += ["| Scenario | Control | Earlier p (Holm) | Earlier conclusion | New Dice difference [95% CI] | New p (Holm) | New conclusion |", "|---|---|---|---|---|---|---|"]
        for r, o, ns in changes:
            L.append(f"| {r['name']} | {NAME[r['control']]} | {o[0]:.2g} | {'significant' if o[1] else 'not significant'} | "
                     f"{r['dice_diff']:+.4f} [{r['dice_lo']:+.4f}, {r['dice_hi']:+.4f}] | {fmt_p(r['dice_p_holm'])} | {'significant' if ns else 'not significant'} |")
        L.append("")
    nold = [f"{r['name']}" for r in rows_c if (r["exp"], r["scenario"], r["control"]) not in old]
    if nold:
        L += [f"Scenarios without a matching earlier test: {', '.join(sorted(set(nold), key=nold.index))}.", ""]
    if notes:
        L += ["## Notes", ""] + [f"- {x}" for x in notes] + [""]
    L += [f"Test patients per scenario: {', '.join(display(DATASET, s['sc']) + ' ' + str(len(s['pats'])) for s in scen)}.", ""]
    (d / "S-E1_bootstrap.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

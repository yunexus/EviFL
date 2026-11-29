"""Sensitivity of the quality calibration to the reference set (Table S29). CPU only, no retraining.

The reference set determines the acceptance bounds of the quality score. Here it is varied, bounds and q_floor are
recalibrated, and all degradation scenarios are scored with the same sampling to see whether identification changes.
  variants  full       all reference patients (the setting of the paper, about 10% of each hospital's patients)
            half       half of the reference patients of each hospital (about 5%)
            one        one reference patient per hospital (about 1%-3%)
            contam5 / contam10   5% / 10% of the reference slices replaced by strongly noised versions (sigma = 0.20)
            single_<hospital>    reference patients of one hospital only (cross-centre domain shift)
            cross_lgg            BraTS calibrated with the LGG reference set (cross-dataset shift; export the LGG
                                 reference metrics with --dump first)
  evaluation: in the degradation scenarios every hospital is sampled with c_q = 50, 200 times: the fraction of degraded
            hospitals below the threshold is the TPR, of normal hospitals the FPR; the threshold-free AUC is also
            reported. Two thresholds: (1) the frozen q_floor of the paper; (2) recomputed on the new reference set as in
            the paper (minimum over 1000 samples with c_q = 20 per hospital on undegraded data). q_floor is a minimum and
            sensitive to sampling randomness: its range over 5 random seeds on the full reference set is reported.
Output: results/formal/<dataset>/R-E02_refsens.md
Usage: PFL_DATASET=lgg python src/analysis/stats_refsens.py --dump        (export the LGG reference metrics for cross_lgg)
       PFL_DATASET=brats2021 python src/analysis/stats_refsens.py
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from audit.calibration import CQ_REF, TOL_K, raw_metrics  # noqa: E402
from config_paths import DATASET  # noqa: E402
from dataset import ROOT, load_site_slices, load_split  # noqa: E402
from degrade import SCENARIOS, add_rician_brain, sub_rng  # noqa: E402
from quality_v2 import qcache  # noqa: E402
from score import SUBS, ratios, sub_scores  # noqa: E402

KEYS = ("brightness", "contrast", "sharpness", "noise")
OUT = ROOT / "results" / "formal" / DATASET
DUMP = ROOT / "work" / "refsens_lgg_ref.npz"
SCEN = {"lgg": ["S1", "S6b", "S2"], "brats2021": ["BS1S", "BR1", "BS1L", "BR2", "BR3", "BS2"]}[DATASET]


def load_ref():
    """Reference slices of every hospital: raw images, patients and the 4 metrics. Patients with naturally missing sequences are dropped (as in the calibration)."""
    split = load_split()
    out = {}
    for s, c in sorted(split["clients"].items()):
        x, _ = load_site_slices(s, "clean")
        clean = sorted(c["clean"])
        pid = np.repeat(clean, [split["patients"][p]["n_slices"] for p in clean])
        ok = np.array([not (split["patients"][p].get("missing_pre") or split["patients"][p].get("missing_post")) for p in pid])
        out[s] = dict(x=x[ok], pid=pid[ok], **raw_metrics(x[ok]))
    return out


def calibrate(ref, rng, n_boot=500):
    """As in audit/calibration.py: bounds = min / max of the hospitals' mean reference features; SE(50) by bootstrap on the pooled set."""
    feats = {s: ratios(*(r[k].mean() for k in KEYS)) for s, r in ref.items()}
    b = {"b_lo": min(f["b"] for f in feats.values()), "b_hi": max(f["b"] for f in feats.values()),
         "c_lo": min(f["c"] for f in feats.values()), "sc_lo": min(f["sc"] for f in feats.values()),
         "ns_hi": max(f["ns"] for f in feats.values())}
    pooled = {k: np.concatenate([r[k] for r in ref.values()]) for k in KEYS}
    n = len(pooled["brightness"])
    vals = {k: [] for k in ("b", "c", "sc", "ns")}
    for _ in range(n_boot):
        idx = rng.choice(n, min(CQ_REF, n), replace=False)
        f = ratios(*(pooled[k][idx].mean() for k in KEYS))
        for k in vals:
            vals[k].append(float(f[k]))
    se = {k: float(np.std(v, ddof=1)) for k, v in vals.items()}
    return b, se


def tolerant(b, se, cq):
    s = math.sqrt(CQ_REF / cq) * TOL_K
    return {"b_lo": b["b_lo"] - s * se["b"], "b_hi": b["b_hi"] + s * se["b"], "c_lo": b["c_lo"] - s * se["c"],
            "sc_lo": b["sc_lo"] - s * se["sc"], "ns_hi": b["ns_hi"] + s * se["ns"]}


def q_of(d, idx, ref):
    f = ratios(*(d[k][idx].mean() for k in KEYS))
    comp = float(np.mean([d["comp_of"][p] for p in sorted(set(d["pid"][idx].tolist()))]))
    sub = sub_scores(f, ref)
    return comp * min(float(sub[k]) for k in SUBS)


def draws(d, ref, cq, n, rng):
    m = len(d["pid"])
    return np.array([q_of(d, rng.choice(m, min(cq, m), replace=False), ref) for _ in range(n)])


def auc(pos, neg):
    """Degraded hospitals should score lower: AUC = P(degraded < normal)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] < neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def variant(name, ref, rng):
    if name == "full":
        return ref
    if name in ("half", "one"):
        out = {}
        for s, r in ref.items():
            pats = list(dict.fromkeys(r["pid"].tolist()))
            keep = pats[: max(1, len(pats) // 2)] if name == "half" else pats[:1]
            m = np.isin(r["pid"], keep)
            out[s] = {k: v[m] for k, v in r.items()}
        return out
    if name.startswith("contam"):
        frac = int(name[6:]) / 100
        out = {}
        for s, r in ref.items():
            r = {k: v.copy() for k, v in r.items()}
            pick = np.flatnonzero(rng.random(len(r["pid"])) < frac)
            if len(pick):
                nrng = sub_rng("refsens-contam", s)
                bad = raw_metrics(np.stack([add_rician_brain(im, 0.20, nrng) for im in r["x"][pick]]))   # consistent with the natural degradation (brain-only Rician noise)
                for k in KEYS:
                    r[k][pick] = bad[k]
            out[s] = r
        return out
    if name.startswith("single_"):
        return {name[7:]: ref[name[7:]]}
    if name == "cross_lgg":
        z = np.load(DUMP)
        return {s: {k: z[f"{s}__{k}"] for k in KEYS} for s in sorted({k.split("__")[0] for k in z.files})}
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()
    ref = load_ref()
    if args.dump:
        np.savez(DUMP, **{f"{s}__{k}": r[k] for s, r in ref.items() for k in KEYS})
        print("exported", DUMP)
        return
    sites = sorted(ref)
    clean = {s: qcache("S0", s) for s in sites}
    deg = {sc: {s: qcache(sc, s) for s in sites} for sc in SCEN}
    q_fixed = json.loads((paths.CONFIG / ("aggregation_rules.json" if DATASET == "lgg" else f"aggregation_rules_{DATASET}.json")).read_text(encoding="utf-8"))["q_floor"]
    b0, se0 = calibrate(ref, np.random.default_rng(2026))
    spread = [min(draws(clean[s], tolerant(b0, se0, 20), 20, 1000, np.random.default_rng(seed)).min() for s in sites) for seed in range(5)]
    names = ["full", "half", "one", "contam5", "contam10"]
    names += ["single_UPENN", "single_CPTAC", "cross_lgg"] if DATASET == "brats2021" else ["single_DU", "single_CS"]
    lines = [f"# Sensitivity of the quality calibration to the reference set ({DATASET})", "",
             f"Bounds recalibrated for every reference set; in the degradation scenarios every hospital is sampled with c_q = 50, 200 times. Fixed threshold: frozen q_floor = {q_fixed}; "
             f"recomputing the threshold with 5 random seeds on the full reference set gives q_floor between {min(spread):.3f} and {max(spread):.3f}.", "",
             "| Reference set | Reference slices | Mean Q degraded | Mean Q normal | AUC | TPR / FPR (fixed threshold) | Recomputed q_floor | TPR / FPR (recomputed threshold) |",
             "|---|---|---|---|---|---|---|---|"]
    for name in names:
        rng = np.random.default_rng(2026)
        r = variant(name, ref, rng)
        b, se = calibrate(r, rng)
        q20, q50 = tolerant(b, se, 20), tolerant(b, se, CQ_REF)
        qf = min(draws(clean[s], q20, 20, 1000, rng).min() for s in sites)
        bad_q, good_q = [], []
        for sc in SCEN:
            for s in sites:
                q = draws(deg[sc][s], q50, CQ_REF, 200, rng)
                (bad_q if s in SCENARIOS[sc] else good_q).append(q)
        rate = lambda qs, t: np.mean([(q < t).mean() for q in qs])
        n_ref = sum(len(v["brightness"]) for v in r.values())
        allb, allg = np.concatenate(bad_q), np.concatenate(good_q)
        lines.append(f"| {name} | {n_ref} | {allb.mean():.3f} | {allg.mean():.3f} | {auc(allb, allg):.3f} | "
                     f"{rate(bad_q, q_fixed):.1%} / {rate(good_q, q_fixed):.1%} | {qf:.3f} | {rate(bad_q, qf):.1%} / {rate(good_q, qf):.1%} |")
        print(lines[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "R-E02_refsens.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

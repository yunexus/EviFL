"""Check of the quality score on a new dataset: can it identify bad data (same criteria as for LGG, size 128x128)?

  A slice level: N_SLICE random test slices, 3 levels per degradation kind (LEVELS of data/degrade.py), looking at the
      matching sub-score: noise -> noise score; blur -> sharpness score. The slice-level reference bounds are calibrated on
      the reference set of the dataset with score.calibrate_slice.
      Pass: AUC >= 0.9 at the strongest level, Spearman (sub-score vs. level 0-3) <= -0.5, medians non-increasing over
      the levels. The bias field is only reported (it is not identified on LGG either).
  B institution level: quality score of all training slices of each institution in each scenario (scoring of the
      formal protocol: calibration configuration of the dataset + tolerance for c_q = 50).
      Pass: Q >= 0.9 for all institutions in S0; in scenarios with degradation, every degraded institution scores lower
      than all undegraded institutions.
Output: results/formal/<dataset>/G4_quality.md
Usage: PFL_DATASET=brats2021 python src/experiments/check_quality.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from audit.calibration import load_config, raw_metrics, tolerant_bounds   # noqa: E402
from config_paths import DATASET   # noqa: E402
from dataset import ROOT, load_site_slices, load_split   # noqa: E402
from degrade import LEVELS, SCENARIOS, add_bias, add_blur, add_noise, sub_rng   # noqa: E402
from quality_v2 import qcache, sampled_quality   # noqa: E402
from score import calibrate_slice, ratios, sub_scores   # noqa: E402

N_SLICE = 1000
SITES = sorted(load_split()["clients"])
DEG = {"noise": ("noise", lambda im, a, rng: add_noise(im, a, rng)), "blur": ("sharpness", lambda im, a, rng: add_blur(im, a)),
       "bias": ("brightness", lambda im, a, rng: add_bias(im, a, rng.uniform(0, 2 * np.pi)))}


def slice_scores(imgs, ref):
    m = raw_metrics(imgs)
    return sub_scores(ratios(m["brightness"], m["contrast"], m["sharpness"], m["noise"]), ref)


def main():
    lines = [f"# {DATASET} quality-score identification check", ""]
    clean = np.concatenate([load_site_slices(s, "clean")[0] for s in SITES])
    m = raw_metrics(clean)
    ref = calibrate_slice(ratios(m["brightness"], m["contrast"], m["sharpness"], m["noise"]))
    test = np.concatenate([load_site_slices(s, "test")[0] for s in SITES])
    rng = np.random.default_rng(0)
    pick = test[rng.choice(len(test), min(N_SLICE, len(test)), replace=False)]
    base = slice_scores(pick, ref)
    lines += [f"## A slice level ({len(pick)} test slices; reference bounds calibrated on {len(clean)} reference slices)", "",
              "| Degradation | Sub-score | Medians per level (0 / 1 / 2 / 3) | AUC at the strongest level | Spearman | Verdict |", "|---|---|---|---|---|---|"]
    ok_all = True
    for kind, (sub, fn) in DEG.items():
        vals, levels = [base[sub]], [np.zeros(len(pick))]
        for li, a in enumerate(LEVELS[kind], 1):
            r = sub_rng("G4", DATASET, kind, li)
            vals.append(slice_scores(np.stack([fn(im, a, r) for im in pick]), ref)[sub])
            levels.append(np.full(len(pick), li))
        med = [float(np.median(v)) for v in vals]
        auc = roc_auc_score(np.r_[np.zeros(len(pick)), np.ones(len(pick))], -np.r_[vals[0], vals[-1]])
        rho = spearmanr(np.concatenate(levels), np.concatenate(vals)).correlation
        mono = all(med[i + 1] <= med[i] + 1e-12 for i in range(3))
        ok = auc >= 0.9 and rho <= -0.5 and mono
        if kind != "bias":
            ok_all &= ok
        lines.append(f"| {kind} | {sub} | {' / '.join(f'{x:.3f}' for x in med)} | {auc:.3f} | {rho:.3f} | "
                     + ("reported only" if kind == "bias" else ("pass" if ok else "**fail**")) + " |")

    cfg = load_config()
    qref = tolerant_bounds(cfg, 50)
    scen = ["S0"] + [k for k, v in SCENARIOS.items() if v and set(v) <= set(SITES)]
    lines += ["", "## B institution level (all training slices; calibration configuration of the formal protocol + tolerance for c_q = 50)", "",
              "| Scenario | " + " | ".join(SITES) + " | Verdict |", "|---|" + "---|" * (len(SITES) + 1)]
    for sc in scen:
        q = {s: sampled_quality(qcache(sc, s), np.arange(len(qcache(sc, s)["pid"])), qref) for s in SITES}
        bad = set(SCENARIOS[sc])
        if not bad:
            ok = all(v >= 0.9 for v in q.values())
        else:
            ok = max(q[s] for s in bad) < min(q[s] for s in SITES if s not in bad)
        ok_all &= ok
        lines.append(f"| {sc} | " + " | ".join((f"**{q[s]:.3f}**" if s in bad else f"{q[s]:.3f}") for s in SITES)
                     + f" | {'pass' if ok else '**fail**'} |")
    lines += ["", f"Conclusion: {'pass' if ok_all else '**fail**'} (the bias field is not part of the verdict)"]
    out = ROOT / "results" / "formal" / DATASET / "G4_quality.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()

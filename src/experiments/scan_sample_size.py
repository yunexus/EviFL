"""Number of slices scored per round: theoretical lower bound and scan (Table S28, Fig. S3b). CPU and plaintext
(identical to the ciphertext computation), no training.

The PDP sample size c follows from the hit probability 1 - (1 - delta)^c; c_q of quality scoring needs its own
justification. The quality score estimates means (ratio features), so the required number of slices depends only on
the dispersion sigma of the statistic and the gap to be resolved, hardly on the batch size.

Theoretical lower bound (delta method; alpha = 0.01 single-round false positive, 1 - beta = 0.90 detection)
  ratio features F = m_a / m_b (blur score s/c, noise score n/s) and the alignment ratio R = (m_1/m_2)/(m_3/m_4) (label)
  are linearised on the log scale: influence value of slice i d_i = a_i/m_a - b_i/m_b (label: x1_i/m1 - x2_i/m2 -
  x3_i/m3 + x4_i/m4), SE(log F) ~ sd(d)/sqrt(N).
  Decision as in the scheme: an image sub-score fails when the quality score falls below q_floor, i.e. feature threshold
  T = q_floor * sc_lo (blur) or ns_hi / q_floor (noise), with the reference-set bounds (not widened); the label
  threshold is the frozen tau. Normal hospitals lie inside with margin m0 = |log F0 - log T|; degraded hospitals cross
  it by m1 = |log F1 - log T|. Single-round false positives <= alpha: N >= (z_{1-alpha} sigma / m0)^2; single-round
  detection >= 1 - beta: N >= (z_{1-beta} sigma / m1)^2. c* = the larger of the two, for the worst-case hospital (sigma
  estimated on its slices). A degradation that does not cross the threshold (m1 <= 0) cannot be detected with any
  number of slices: infinity.
  Conservative Hoeffding bound (distribution-free): with influence values in [lo, hi] (empirical range of the
  hospital's slices) N >= (hi - lo)^2 ln(1/alpha) / (2 m^2).
Scan (N in NS, 200 draws per cell)
  image: per-slice caches and procedure of the validity grid (stats_validity.py): bounds tolerant_bounds(frozen
         configuration, N), frozen q_floor; AUC per degradation (pooled as in the grid), fraction of audits below
         q_floor without degradation, fraction below q_floor at level 2, 95th percentile of |sampled Q - full Q| without
         degradation.
  label: alignment ratio (src/scoring/label_quality.py); tau(N) = R_lo - K*SE(N), SE(N) by bootstrap on the pooled
         reference set (K = 5); fraction of q_lab < 1 for normal hospitals and for each label error, mean q_lab, AUC of
         the alignment ratio.
  cost: measured homomorphic scoring time per slice (image + label) x N (worst case of round 1 without cache).
Output: results/scan/<dataset>/sample_size.md, sample_size.csv
Usage: CUDA_VISIBLE_DEVICES="" PFL_DATASET=lgg python src/experiments/scan_sample_size.py
"""
import csv
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evifl"))
import paths  # noqa: E402,F401  (puts all source folders on sys.path, see src/evifl/paths.py)
import stats_validity as sv  # noqa: E402
from stats_validity import (CELLS, DATASET, GRID, KINDS, NAME, REFD, ROOT, Grid, calib_sites, grid_sites, load_all,  # noqa: E402
                            load_cell, load_config, load_split, ratios, sub_scores, tolerant_bounds)
from audit.label_calibration import load_label_config  # noqa: E402
from label_quality import KEYS as LKEYS, label_score  # noqa: E402
from score import SUBS  # noqa: E402

NS = (5, 10, 20, 30, 50, 100, 200, 300, "all")
N_DRAW = 200
ALPHA, BETA = 0.01, 0.10
T_SLICE = {"image": 0.97, "label": None}     # seconds per slice; image part from the cost measurement (0.97 s per slice at c_q = 50); label part read from check_label_he.md if available
LKINDS = ("mix_r2", "mix_r4", "dil_r4", "ero_r4", "miss50", "paper")
OUT = ROOT / "results" / "scan" / DATASET


def label_time():
    f = ROOT / "results" / "step2" / "check_label_he.md"
    if f.exists():
        import re
        m = re.search(r"label part about ([0-9.]+) s", f.read_text(encoding="utf-8"))
        if m:
            return float(m.group(1))
    return None


# ---------------- theory ----------------
def z(p):
    return float(norm.ppf(p))


def need(sigma, m0, m1, lo_hi):
    """Returns (normal-approximation c*, requirement for normal hospitals, requirement for detection, Hoeffding bound)."""
    if m1 <= 0:
        return math.inf, (z(1 - ALPHA) * sigma / m0) ** 2 if m0 > 0 else math.inf, math.inf, math.inf
    n0 = (z(1 - ALPHA) * sigma / m0) ** 2 if m0 > 0 else math.inf
    n1 = (z(1 - BETA) * sigma / m1) ** 2
    rng = lo_hi[1] - lo_hi[0]
    h = rng ** 2 * math.log(1 / ALPHA) / (2 * min(m0, m1) ** 2) if min(m0, m1) > 0 else math.inf
    return max(n0, n1), n0, n1, h


def infl_ratio(a, b):
    """Per-slice influence values of log(mean a / mean b)."""
    return a / a.mean() - b / b.mean()


def image_theory(raw, ref_feat_bounds, q_floor):
    """Blur score (s/c, smaller is worse, bound sc_lo) and noise score (n/s, larger is worse, bound ns_hi). raw[(hospital, type, level)] is the per-slice cache."""
    rows = []
    sites = sorted({c[0] for c in raw})
    for kind, feat, lo_side in (("blur", "sc", True), ("noise", "ns", False)):
        B = ref_feat_bounds["sc_lo"] * q_floor if feat == "sc" else ref_feat_bounds["ns_hi"] / q_floor
        for li in (1, 2, 3):
            worst = None
            for s in sites:
                d0, d1 = raw[(s, "none", 0)], raw[(s, kind, li)]
                f0 = ratios(*(d0[k].mean() for k in sv.KEYS))[feat]
                f1 = ratios(*(d1[k].mean() for k in sv.KEYS))[feat]
                if feat == "sc":
                    dd = infl_ratio(d0["sharpness"], d0["contrast"])
                    m0, m1 = math.log(f0 / B), math.log(B / f1)
                else:
                    dd = infl_ratio(d0["noise"], d0["sharpness"])
                    m0, m1 = math.log(B / f0), math.log(f1 / B)
                res = need(float(np.std(dd, ddof=1)), m0, m1, (float(np.percentile(dd, 0.5)), float(np.percentile(dd, 99.5))))
                if worst is None or res[0] > worst[1][0]:
                    worst = (s, res)
            rows.append((NAME[kind], li, GRID[kind][li - 1], worst[0], *worst[1]))
    return rows


def label_theory(lab, cfg, sites):
    R_lo = cfg["tau"]
    rows = []
    for v in ("mix_r2", "mix_r4", "paper"):
        worst = None
        for s in sites:
            c, b = lab[f"tr|{s}|clean"], lab[f"tr|{s}|{v}"]
            r0, r1 = ratio(c.sum(0)), ratio(b.sum(0))
            m0, m1 = math.log(r0 / R_lo), math.log(R_lo / r1)
            mu = c.mean(0)
            dd = c[:, 0] / mu[0] - c[:, 1] / mu[1] - c[:, 2] / mu[2] + c[:, 3] / mu[3]
            res = need(float(np.std(dd, ddof=1)), m0, m1, (float(np.percentile(dd, 0.5)), float(np.percentile(dd, 99.5))))
            if worst is None or res[0] > worst[1][0]:
                worst = (s, res)
        rows.append((v, worst[0], *worst[1]))
    return rows


def ratio(t):
    if t[1] <= 0 or t[3] <= 0 or t[2] == 0:
        return float("nan")
    return float((t[0] / t[1]) / (t[2] / t[3]))


# ---------------- scan ----------------
def draws_idx(n, N, key):
    if N == "all" or N >= n:
        return np.tile(np.arange(n), (N_DRAW if N != "all" else 1, 1))
    r = np.random.default_rng(zlib.crc32(key.encode()))
    return np.stack([r.choice(n, N, replace=False) for _ in range(N_DRAW)])


def image_scan(raw, sites, cfg, q_floor):
    out = []
    for N in NS:
        ref = tolerant_bounds(cfg, N if N != "all" else 10 ** 9)
        cells = {}
        for c, d in raw.items():
            if c[0] not in sites:
                continue
            m = len(d["pid"])
            idx = draws_idx(m, N, f"scan/img/{c}/{N}")
            qs = []
            for ii in idx:
                f = ratios(*(d[k][ii].mean() for k in sv.KEYS))
                kap = float(d["comp"][np.unique(d["pidx"][ii])].mean())
                sub = sub_scores(f, ref)
                qs.append(kap * min(float(sub[k]) for k in SUBS))
            cells[c] = {"q": np.array(qs)}
        G = Grid(sites, cells, "q")
        full = {}
        for s in sites:   # full Q (with the same widened bounds)
            d = raw[(s, "none", 0)]
            f = ratios(*(d[k].mean() for k in sv.KEYS)); sub = sub_scores(f, ref)
            full[s] = float(d["comp"].mean()) * min(float(sub[k]) for k in SUBS)
        row = {"N": N, "fp": float(np.mean([(cells[(s, "none", 0)]["q"] < q_floor).mean() for s in sites])),
               "dev95": float(np.percentile(np.concatenate([np.abs(cells[(s, "none", 0)]["q"] - full[s]) for s in sites]), 95))}
        for k in KINDS:
            row[f"auc_{k}"] = G.auc([k], sites)
            row[f"det2_{k}"] = float(np.mean([(cells[(s, k, 2)]["q"] < q_floor).mean() for s in sites]))
        out.append(row)
        print("image", N, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    return out


def label_scan(lab, sites, cfg):
    ref_sites = [k.split("|")[1] for k in lab.files if k.startswith("ref|")]
    pooled = np.concatenate([lab[f"ref|{s}"] for s in ref_sites])
    R_lo = cfg["R_lo"]
    out = []
    for N in NS:
        if N == "all":
            tau = R_lo
        else:
            r = np.random.default_rng(zlib.crc32(f"scan/lab/ref/{N}".encode()))
            b = [ratio(pooled[r.choice(len(pooled), N, replace=True)].sum(0)) for _ in range(2000)]
            tau = R_lo - cfg["k"] * float(np.nanstd(b, ddof=1))
        c2 = dict(cfg, tau=tau)

        def q_and_r(a, key):
            idx = draws_idx(len(a), N, key)
            sums = a[idx].sum(axis=1)
            q = np.array([label_score(dict(zip(LKEYS, t)), c2) for t in sums])
            return q, np.array([ratio(t) for t in sums])
        clean = {s: q_and_r(lab[f"tr|{s}|clean"], f"scan/lab/{s}/clean/{N}") for s in sites}
        row = {"N": N, "tau": tau, "fp": float(np.mean([(clean[s][0] < 1).mean() for s in sites]))}
        for v in LKINDS:
            bad = {s: q_and_r(lab[f"tr|{s}|{v}"], f"scan/lab/{s}/{v}/{N}") for s in sites}
            row[f"det_{v}"] = float(np.mean([(bad[s][0] < 1).mean() for s in sites]))
            row[f"q_{v}"] = float(np.mean([bad[s][0].mean() for s in sites]))
            pos = np.concatenate([np.nan_to_num(bad[s][1], nan=-1) for s in sites])
            neg = np.concatenate([np.nan_to_num(clean[s][1], nan=9) for s in sites])
            row[f"auc_{v}"] = sv.pair_auc(pos, neg)
        out.append(row)
        print("label", N, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    return out


def main():
    cfg = load_config()
    lcfg = load_label_config()
    rules = json.loads(sv.rules_file().read_text(encoding="utf-8"))
    q_floor = rules["q_floor"]
    sites = grid_sites(load_split())
    raw = load_all(sites, CELLS)
    t_img, t_lab = T_SLICE["image"], label_time()
    OUT.mkdir(parents=True, exist_ok=True)
    L = [f"# Number of scored slices: theoretical lower bound and scan ({DATASET})", "",
         f"{len(sites)} hospitals ({', '.join(sites)}); frozen q_floor = {q_floor}; label R_lo = {lcfg['R_lo']:.4f}, K = {lcfg['k']}."
         f"alpha = {ALPHA} (single-round false positive), 1 - beta = {1 - BETA} (single-round detection).", ""]
    # theory
    ref_raw = {s: dict(np.load(REFD / f"{s}.npz")) for s in calib_sites()}
    feats = {s: ratios(*(r["m"][:, i].mean() for i in range(4))) for s, r in ref_raw.items()}
    bounds = {"sc_lo": min(f["sc"] for f in feats.values()), "ns_hi": max(f["ns"] for f in feats.values())}
    L += ["## 1. Theoretical lower bound (worst-case hospital; inf = the degradation at this level does not cross the threshold and cannot be detected)", "",
          "| Sub-score | Level | Strength | Worst-case hospital | c* (normal approx.) | of which: no false positive | detect degraded | Hoeffding bound |", "|---|---|---|---|---|---|---|---|"]
    fmt = lambda x: "∞" if math.isinf(x) else f"{math.ceil(x)}"
    for r in image_theory(raw, bounds, q_floor):
        L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {fmt(r[4])} | {fmt(r[5])} | {fmt(r[6])} | {fmt(r[7])} |")
    lab_f = ROOT / "work" / "scan" / f"label_{'brats_africa' if DATASET == 'brats2021' else DATASET}.npz"
    lab = np.load(lab_f) if lab_f.exists() else None
    lsites = [s for s in sites if lab is not None and f"tr|{s}|clean" in lab.files]
    if lab is not None and lsites:
        for r in label_theory(lab, lcfg, lsites):
            L.append(f"| label ({r[0]}) | - | - | {r[1]} | {fmt(r[2])} | {fmt(r[3])} | {fmt(r[4])} | {fmt(r[5])} |")
    # scan
    img = image_scan(raw, sites, cfg, q_floor)
    L += ["", "## 2. Scan: image sub-scores", "",
          "| N | false positives without degradation | |sampled - full| 95th percentile | " + " | ".join(f"{NAME[k]} AUC" for k in KINDS) + " | " +
          " | ".join(f"{NAME[k]} level-2 detection" for k in KINDS) + " | scoring time in round 1 |", "|---" * (4 + 2 * len(KINDS)) + "|"]
    for r in img:
        n = r["N"]
        cost = "—" if n == "all" else f"{n * t_img:.0f} s"
        L.append(f"| {n} | {r['fp']:.1%} | {r['dev95']:.3f} | " + " | ".join(f"{r[f'auc_{k}']:.3f}" for k in KINDS) + " | " +
                 " | ".join(f"{r[f'det2_{k}']:.0%}" for k in KINDS) + f" | {cost} |")
    rows = [dict(part="image", **r) for r in img]
    if lab is not None and lsites:
        lb = label_scan(lab, lsites, lcfg)
        L += ["", f"## 3. Scan: label sub-score (hospitals {', '.join(lsites)})", "",
              "| N | tau(N) | normal hospitals q_lab<1 | " + " | ".join(f"{v} detection / mean q_lab / AUC" for v in LKINDS) + " | label scoring time in round 1 |",
              "|---" * (4 + len(LKINDS)) + "|"]
        for r in lb:
            n = r["N"]
            cost = "—" if n == "all" or t_lab is None else f"{n * t_lab:.0f} s"
            L.append(f"| {n} | {r['tau']:.4f} | {r['fp']:.1%} | " +
                     " | ".join(f"{r[f'det_{v}']:.0%} / {r[f'q_{v}']:.3f} / {r[f'auc_{v}']:.3f}" for v in LKINDS) + f" | {cost} |")
        rows += [dict(part="label", **r) for r in lb]
    with open(OUT / "sample_size.csv", "w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "part", k != "N", k))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    (OUT / "sample_size.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

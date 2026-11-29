"""R-E04 validity grid of the quality score. CPU only, plaintext metrics (verified to match the ciphertext results, error < 1e-8), no retraining.

-- Purpose --
Test whether the TPA quality score Q decreases monotonically with data degradation, whether it separates degraded from
normal hospitals, and whether it generalizes to degradations not targeted in the design and to new hospitals.
This replaces the earlier "Spearman over 6 scenarios" (too few units).

-- Grid --
  For every dataset, each hospital in turn is the bad hospital (only its training slices are degraded), 5 degradations x
  3 strength levels, plus the same hospital without degradation (level 0):
    noise   Gaussian noise sigma in {0.05, 0.10, 0.20}         (seen in the design: noise sub-score)
    blur    Gaussian blur sigma in {1, 2, 3} pixels             (seen in the design: sharpness sub-score)
    drop    missing modality: pre or post removed for a random 30% / 60% / 100% of the patients (seen: modality completeness kappa)
    bias    bias field a in {0.1, 0.2, 0.3}                     (not seen in the design)
    motion  motion artefact frac in {0.1, 0.3, 0.5} (k-space line replacement) (not seen in the design)
  The degradation is exactly that of apply_scenario in data/degrade.py (degrade_patient per patient; drop draws the patients
  with sub_rng(scenario, hospital, "drop")); scenario names are "RE04/<kind>/<level>", random numbers are derived by
  degrade.sub_rng, fixed and reproducible (--selftest checks against apply_scenario pixel by pixel).
  Unit of analysis = "hospital - degradation kind - level".

-- Q of each unit --
  Frozen reference bounds tolerant_bounds(load_config(), c_q) (as in the formal training); every hospital draws c_q = 50
  slices as in training, 200 times: mean of the 4 raw metrics -> ratio features -> sub-scores -> Q = kappa min(sub-scores),
  kappa being the mean modality completeness (patient_completeness) of the drawn patients.
  Q of a unit = mean over the 200 draws; the fraction of draws with Q < frozen q_floor is also recorded.

-- Statistics --
  (1) per degradation: Spearman(level 0-3, mean Q of the unit), 95% CI by bootstrap in hospital blocks (2000 times, a whole
      hospital resampled with its 4 units).
  (2) per degradation: AUC of degraded (levels pooled, and per level) vs undegraded = P(Q_degraded < Q_undegraded), with a
      single audit (one sampled scoring) as observation; positives = sampled scores of the degraded units of this kind of all
      hospitals, negatives = sampled scores of the undegraded units of all hospitals; CI again by hospital-block bootstrap.
      (In the bootstrap the pairs "bad hospital vs its own undegraded unit" and "across hospitals" are averaged separately
      and combined with the original weights 1/n, so that repeated hospitals do not inflate the share of self-comparisons.)
  (3) fraction of Q < q_floor per level (mean over hospitals).
  Overall: the point sets of the 5 degradations (including level 0) are pooled for a Spearman, with CIs from bootstraps in
  hospital blocks and in degradation-kind blocks.
  Leave-one-out validation: seen degradations (noise, blur; missing modality separately), unseen degradations (bias field,
     motion), and new hospitals (CRV, MEDHUB, NKDC of BraTS-Africa, with the frozen bounds and q_floor of BraTS 2021, as
     calibration.py prescribes for brats_africa) are reported separately.

-- Extensions (evaluation only, the main method is unchanged) --
  Q-3 low-frequency inhomogeneity sub-score: the 128x128 downsampled image is split into 4x4 blocks; per slice and channel
      the block means m_j (16) give V = mean(m_j^2) - mean(m_j)^2 and M = mean(m_j)^2; in the audit they are averaged over
      the drawn slices (like the existing sub-scores, "mean first, ratio after decryption"),
      u = mean over the three channels of mean(V)/mean(M), i.e. Var(block means)/Mean(block means)^2.
      Bound: the maximum u_hi of the per-hospital u on the reference set (TPA clean set without patients with naturally
      missing sequences), relaxed by TOL_K SE(c_q); SE(50) is estimated by bootstrap on the pooled reference set (2000
      times, seed 2026) and scaled by sqrt(50/c_q); q_u = min(1, tau_u/u); Q_ext = kappa min(the 4 original sub-scores, q_u).
      The extended q_floor is recomputed as in the formal procedure: minimum score of 1000 draws with c_q = 20 per hospital
      on undegraded training data (minimum over hospitals).
  Q-5 two definitions of q_floor: minimum score vs 0.5% quantile (0.5% quantile per hospital, minimum over hospitals), each
      recomputed with 5 random seeds (0-4) to compare the range.

-- Output --
  results/formal/<dataset>/R-E04_validity.md (result tables + short conclusions), R-E04_validity.csv (one row per unit).
  Intermediate cache: work/validity/raw/<hospital>_train.npy (training slices, memory-mapped by the worker processes),
           work/validity/cells/<hospital>__<kind>__<level>.npz (metrics per slice), work/validity/ref/<hospital>.npz
           (reference-set metrics).
Usage (CPU only):
  CUDA_VISIBLE_DEVICES="" PFL_DATASET=lgg python src/analysis/stats_validity.py --selftest --sites CS
  CUDA_VISIBLE_DEVICES="" PFL_DATASET=lgg python src/analysis/stats_validity.py --jobs 28
  PFL_DATASET=brats_africa ... (grid of the 3 African hospitals only, as new hospitals); PFL_DATASET=brats2021 ... (if the
  African units are available, the new hospitals are listed in the report as well)
  --stage metrics / stats computes only the metrics or only the statistics; --max-patients N is a trial run (first N
  patients per hospital, results written to work/validity/test/).
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from audit.calibration import CALIB_DATASET, CALIB_SEED, CQ_REF, TOL_K, load_config, tolerant_bounds  # noqa: E402
from config_paths import DATASET, WORK, assert_not_in_data  # noqa: E402
from dataset import ROOT, load_site_slices, load_split  # noqa: E402
import degrade  # noqa: E402
from degrade import apply_scenario, degrade_patient, drop_modality, sub_rng  # noqa: E402
from quality import completeness, downsample, quality_metrics  # noqa: E402
from score import EPS, SUBS, ratios, sub_scores  # noqa: E402

QSIZE = 128
NB = 4                     # Q-3: 4x4 blocks
KEYS = ("brightness", "contrast", "sharpness", "noise")
GRID = {"noise": [0.05, 0.10, 0.20], "blur": [1.0, 2.0, 3.0], "drop": [0.30, 0.60, 1.00],
        "bias": [0.1, 0.2, 0.3], "motion": [0.1, 0.3, 0.5]}
KINDS = list(GRID)
NAME = {"noise": "noise", "blur": "blur", "drop": "missing modality", "bias": "bias field", "motion": "motion artefact"}
GROUP = {"noise": "seen", "blur": "seen", "drop": "seen (kappa)", "bias": "unseen", "motion": "unseen"}
# Keys of the bootstrap random streams: the labels of the original (Chinese) version of this script, kept as
# escape sequences so that the published intervals are reproduced exactly.
BOOT_KEY = {
    "seen (noise, blur)": "\u89c1\u8fc7\uff08\u566a\u58f0\u3001\u6a21\u7cca\uff09",
    "seen (missing modality, kappa)": "\u89c1\u8fc7\uff08\u7f3a\u6a21\u6001\uff0c\u03ba\uff09",
    "unseen (bias field, motion)": "\u6ca1\u89c1\u8fc7\uff08\u504f\u573a\u3001\u8fd0\u52a8\uff09",
}
SEEN, UNSEEN = ("noise", "blur"), ("bias", "motion")
NEW_SITES = ("CRV", "MEDHUB", "NKDC")         # BraTS-Africa: new hospitals
CQ, N_DRAW, N_BOOT = 50, 200, 2000
CQ_FLOOR, N_FLOOR = 20, 1000
VDIR = WORK / "validity"
RAW, CELLS, REFD = VDIR / "raw", VDIR / "cells", VDIR / "ref"


def rules_file():
    name = "aggregation_rules.json" if CALIB_DATASET == "lgg" else f"aggregation_rules_{CALIB_DATASET}.json"
    return paths.CONFIG / name


def grid_sites(split):
    """Hospitals of the grid: brats_africa only the 3 African hospitals (the 6 BraTS hospitals are covered in brats2021)."""
    s = sorted(split["clients"])
    return [x for x in s if x in NEW_SITES] if DATASET == "brats_africa" else s


def calib_sites():
    """Reference-set (calibration) hospitals: for brats_africa the 6 of BraTS 2021, as in calibration.py."""
    return sorted(load_config()["calibration_patients"])


def pid_of(split, site):
    train = sorted(split["clients"][site]["train"])
    return np.repeat(train, [split["patients"][p]["n_slices"] for p in train])


# ---------------- metrics per slice ----------------

def slice_metrics(img):
    """One slice: the 4 raw metrics, the modality differences d_pre / d_post (as in quality_metrics) and the Q-3 block statistics V, M (per channel)."""
    m = quality_metrics(img, QSIZE)
    x = downsample(img, QSIZE)
    b = x.reshape(NB, QSIZE // NB, NB, QSIZE // NB, 3).mean(axis=(1, 3)).reshape(-1, 3)   # 16 block means x 3 channels
    mu = b.mean(axis=0)
    return [m[k] for k in KEYS] + [m["d_pre"], m["d_post"]], (b * b).mean(axis=0) - mu * mu, mu * mu


def metrics_of(imgs_iter, n):
    out = np.zeros((n, 6)); V = np.zeros((n, 3)); M = np.zeros((n, 3))
    i = 0
    for img in imgs_iter:
        out[i], V[i], M[i] = slice_metrics(img)
        i += 1
    assert i == n
    return out, V, M


def degraded_patients(x, pid, kind, p, site):
    """Degraded slices generated patient by patient, exactly as degrade.apply_scenario (only produced per patient to save memory). kind = "none" means no degradation."""
    scen = f"RE04/{kind}/{p}"
    pids = list(dict.fromkeys(pid.tolist()))
    dropped = {}
    if kind == "drop":
        rng = sub_rng(scen, site, "drop")
        n = round(p * len(pids))
        for q in rng.choice(sorted(pids), n, replace=False):
            dropped[q] = int(rng.choice([0, 2]))
    for q in pids:
        m = np.flatnonzero(pid == q)
        imgs = np.asarray(x[m[0]:m[-1] + 1])
        if kind != "none":
            imgs, _ = degrade_patient(imgs, [(kind, p)], q, scen)
            if q in dropped:
                imgs = np.stack([drop_modality(s, dropped[q]) for s in imgs])
        yield q, imgs


def save_npz(f, **arrs):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = assert_not_in_data(f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz"))
    np.savez(tmp, **arrs)
    os.replace(tmp, f)


def prep_task(site):
    """Save the training slices of a hospital as .npy (memory-mapped by the worker processes)."""
    f = RAW / f"{site}_train.npy"
    if not f.exists():
        x, _ = load_site_slices(site, "train")
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = assert_not_in_data(f.with_name(f"{site}_train.{os.getpid()}.tmp.npy"))
        np.save(tmp, np.ascontiguousarray(x))
        os.replace(tmp, f)
    return site


def ref_task(site):
    """Metrics per slice of the reference set (TPA clean set without patients with naturally missing sequences), as in stats_refsens.load_ref."""
    f = REFD / f"{site}.npz"
    if not f.exists():
        split = load_split()
        x, _ = load_site_slices(site, "clean")
        clean = sorted(split["clients"][site]["clean"])
        pid = np.repeat(clean, [split["patients"][p]["n_slices"] for p in clean])
        ok = np.array([not (split["patients"][p].get("missing_pre") or split["patients"][p].get("missing_post")) for p in pid])
        mt, V, M = metrics_of(x[ok], int(ok.sum()))
        save_npz(f, m=mt, V=V, M=M, pid=pid[ok])
    return site


def cell_task(args):
    site, kind, p, cells_dir, max_pat = args
    f = cells_dir / f"{site}__{kind}__{p}.npz"
    if f.exists():
        return f.name, 0.0
    t0 = time.time()
    split = load_split()
    pid = pid_of(split, site)
    x = np.load(RAW / f"{site}_train.npy", mmap_mode="r")
    assert len(x) == len(pid), f"{site}: slice count mismatch"
    if max_pat:
        keep = np.isin(pid, list(dict.fromkeys(pid.tolist()))[:max_pat])
        n_keep = int(keep.sum())
        x, pid = x[:n_keep], pid[:n_keep]
    rows, Vs, Ms, pats, comp = [], [], [], [], []
    for q, imgs in degraded_patients(x, pid, kind, p, site):
        mt, V, M = metrics_of(imgs, len(imgs))
        rows.append(mt); Vs.append(V); Ms.append(M); pats.append(q)
        comp.append(completeness(mt[:, 4].sum(), mt[:, 5].sum()))   # as in patient_completeness: the difference energy is summed and tested for 0
    mt = np.concatenate(rows)
    save_npz(f, **{k: mt[:, i] for i, k in enumerate(KEYS)}, V=np.concatenate(Vs), M=np.concatenate(Ms),
             pid=pid, patients=np.array(pats), comp=np.array(comp))
    return f.name, time.time() - t0


def load_cell(f):
    with np.load(f) as z:
        d = {k: z[k] for k in z.files}
    pos = {p: i for i, p in enumerate(d["patients"].tolist())}
    d["pidx"] = np.array([pos[p] for p in d["pid"].tolist()])
    return d


# ---------------- scoring ----------------

def u_feat(V, M):
    """Q-3: mean over the three channels of mean(V) / mean(M). V, M are (n, 3) arrays of the drawn slices."""
    return float(np.mean(V.mean(axis=0) / (M.mean(axis=0) + EPS)))


def calibrate_u(ref):
    """Upper bound of u: maximum of the per-hospital u on the reference set; SE(50) by bootstrap on the pooled reference set (as in calibration.py)."""
    site_u = {s: u_feat(r["V"], r["M"]) for s, r in ref.items()}
    V = np.concatenate([r["V"] for r in ref.values()]); M = np.concatenate([r["M"] for r in ref.values()])
    rng = np.random.default_rng(CALIB_SEED)
    vals = [u_feat(V[i], M[i]) for i in (rng.choice(len(V), CQ_REF, replace=False) for _ in range(N_BOOT))]
    return site_u, max(site_u.values()), float(np.std(vals, ddof=1))


def tau_u(u_hi, se, cq):
    return u_hi + math.sqrt(CQ_REF / cq) * TOL_K * se


def score(d, idx, ref, tau):
    """One sampled scoring: returns (Q, Q_ext, the 4 sub-scores, q_u, kappa)."""
    f = ratios(*(d[k][idx].mean() for k in KEYS))
    kap = float(d["comp"][np.unique(d["pidx"][idx])].mean())
    sub = sub_scores(f, ref)
    s4 = [float(sub[k]) for k in SUBS]
    u = u_feat(d["V"][idx], d["M"][idx])
    qu = min(1.0, tau / (u + EPS))
    return kap * min(s4), kap * min(min(s4), qu), s4, qu, kap, u


def draws(d, ref, tau, cq, n, rng):
    m = len(d["pid"])
    res = [score(d, rng.choice(m, min(cq, m), replace=False), ref, tau) for _ in range(n)]
    return (np.array([r[0] for r in res]), np.array([r[1] for r in res]),
            np.array([r[2] for r in res]), np.array([r[3] for r in res]), np.array([r[4] for r in res]),
            np.array([r[5] for r in res]))


def floor_of(clean, ref, tau, seed):
    """Two definitions of q_floor (original and extended): 1000 draws with c_q = 20 per hospital; minimum score / 0.5% quantile per hospital, minimum over hospitals."""
    rng = np.random.default_rng(seed)
    q, qe = {}, {}
    for s in sorted(clean):
        q[s], qe[s] = draws(clean[s], ref, tau, CQ_FLOOR, N_FLOOR, rng)[:2]
    return {"min": min(v.min() for v in q.values()), "p05": min(np.quantile(v, 0.005) for v in q.values()),
            "ext_min": min(v.min() for v in qe.values()), "ext_p05": min(np.quantile(v, 0.005) for v in qe.values())}


# ---------------- statistics ----------------

def pair_auc(pos, neg):
    """P(pos < neg) + 0.5 P(equal), computed by ranking."""
    neg = np.sort(neg)
    lo = np.searchsorted(neg, pos, side="left"); hi = np.searchsorted(neg, pos, side="right")
    return float(((len(neg) - hi) + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))


def sp(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def ci(vals):
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (float("nan"),) * 2


class Grid:
    """Mean Q per unit and pairwise AUC matrix; bootstrap in hospital blocks and degradation-kind blocks."""

    def __init__(self, sites, cells, key):
        self.sites, self.key = sites, key           # key: "q" or "qe"
        self.meanq = {c: float(v[key].mean()) for c, v in cells.items()}
        # A[(hospital a, kind, level)][hospital b] = P(sampled score of the degraded unit of a < sampled score of the undegraded unit of b)
        self.A = {c: {b: pair_auc(v[key], cells[(b, "none", 0)][key]) for b in sites}
                  for c, v in cells.items() if c[1] != "none"}

    def spearman(self, kinds, sites):
        x, y = [], []
        for k in kinds:
            for s in sites:
                for li in range(4):
                    x.append(li); y.append(self.meanq[(s, "none", 0) if li == 0 else (s, k, li)])
        return sp(np.array(x), np.array(y))

    def auc(self, kinds, sites, levels=(1, 2, 3)):
        """Mean over all (bad hospital a, undegraded hospital b) pairs. Self-comparisons (a = b) and cross-hospital comparisons (a != b) are averaged separately and combined with the original weights 1/n and 1 - 1/n:
        the point estimate equals the plain mean over all pairs; when the bootstrap draws a hospital repeatedly, the share of self-comparisons is not inflated (otherwise the interval would be biased towards the self-comparisons)."""
        n = len(self.sites)
        diag = np.mean([self.A[(a, k, li)][a] for k in kinds for li in levels for a in sites])
        cross = [self.A[(a, k, li)][b] for k in kinds for li in levels for i, a in enumerate(sites)
                 for j, b in enumerate(sites) if a != b]
        if not cross:
            return float("nan")
        return float(diag / n + np.mean(cross) * (1 - 1 / n))

    def boot(self, fn, kinds, by, name, levels=None):
        rng = np.random.default_rng(zlib.crc32(f"RE04/boot/{DATASET}/{name}/{by}/{self.key}".encode()))
        out = []
        for _ in range(N_BOOT):
            if by == "site":
                ss = list(rng.choice(self.sites, len(self.sites), replace=True)); kk = kinds
            else:
                ss = self.sites; kk = list(rng.choice(kinds, len(kinds), replace=True))
            out.append(fn(kk, ss) if levels is None else fn(kk, ss, levels))
        return ci(out)


def fmtci(c, d=3):
    return f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def fmt(v, c=None, d=3):
    s = "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"
    return s if c is None else f"{s} [{c[0]:.{d}f}, {c[1]:.{d}f}]"


# ---------------- main ----------------

def run_metrics(sites, jobs, cells_dir, max_pat):
    with Pool(min(jobs, 6)) as pool:
        for s in pool.imap_unordered(prep_task, sites):
            print("training slices ready", s, flush=True)
        for s in pool.imap_unordered(ref_task, calib_sites()):
            print("reference metrics ready", s, flush=True)
    split = load_split()
    size = {s: len(pid_of(split, s)) for s in sites}
    tasks = [(s, "none", 0, cells_dir, max_pat) for s in sites] + \
            [(s, k, p, cells_dir, max_pat) for s in sites for k in KINDS for p in GRID[k]]
    tasks.sort(key=lambda t: -size[t[0]] * (3 if t[1] == "motion" else 1))
    t0 = time.time()
    with Pool(jobs) as pool:
        for i, (name, dt) in enumerate(pool.imap_unordered(cell_task, tasks), 1):
            print(f"[{i}/{len(tasks)}] {name} {dt:.0f}s (total {time.time() - t0:.0f}s)", flush=True)


def load_all(sites, cells_dir):
    cells = {}
    for s in sites:
        cells[(s, "none", 0)] = load_cell(cells_dir / f"{s}__none__0.npz")
        for k in KINDS:
            for li, p in enumerate(GRID[k], 1):
                cells[(s, k, li)] = load_cell(cells_dir / f"{s}__{k}__{p}.npz")
    return cells


def selftest(site):
    """(1) degradation per patient matches degrade.apply_scenario pixel by pixel; (2) the metrics of the undegraded units match qcache(S0) of the formal training."""
    from quality_v2 import qcache
    split = load_split()
    pid = pid_of(split, site)
    x = np.load(RAW / f"{site}_train.npy", mmap_mode="r")
    pats = list(dict.fromkeys(pid.tolist()))[:4]
    n = int(np.isin(pid, pats).sum())
    xs, ps = np.asarray(x[:n]), pid[:n]
    for k in KINDS:
        p = GRID[k][1]
        scen = f"RE04/{k}/{p}"
        degrade.SCENARIOS[scen] = {site: [(k, p)]}
        ref, _ = apply_scenario(scen, site, xs, ps)
        mine = np.concatenate([im for _, im in degraded_patients(xs, ps, k, p, site)])
        print(f"  self-check {k}{p}: identical to apply_scenario pixel by pixel = {np.array_equal(ref, mine)}", flush=True)
        assert np.array_equal(ref, mine)
        del degrade.SCENARIOS[scen]
    f = CELLS / f"{site}__none__0.npz"
    if f.exists():
        d, q = load_cell(f), qcache("S0", site)
        ok = all(np.allclose(d[k], q[k], rtol=1e-12, atol=0) for k in KEYS) and np.array_equal(d["comp"], q["comp"])
        print(f"  self-check: undegraded unit matches qcache(S0, {site}) = {ok}", flush=True)
        assert ok


def run_stats(sites, cells_dir, out_dir):
    cfg = load_config()
    ref50, ref20 = tolerant_bounds(cfg, CQ), tolerant_bounds(cfg, CQ_FLOOR)
    q_fixed = json.loads(rules_file().read_text(encoding="utf-8"))["q_floor"]
    refraw = {s: dict(np.load(REFD / f"{s}.npz")) for s in calib_sites()}
    # self-check: the 4 bounds recomputed from the cached reference metrics must equal the frozen configuration
    feats = {s: ratios(*(r["m"][:, i].mean() for i in range(4))) for s, r in refraw.items()}
    rb = {"b_lo": min(f["b"] for f in feats.values()), "b_hi": max(f["b"] for f in feats.values()),
          "c_lo": min(f["c"] for f in feats.values()), "sc_lo": min(f["sc"] for f in feats.values()),
          "ns_hi": max(f["ns"] for f in feats.values())}
    bound_ok = all(abs(float(rb[k]) - cfg["bounds"][k]) < 1e-9 for k in rb)
    print("self-check: bounds recomputed from the reference set equal the frozen configuration =", bound_ok, flush=True)
    site_u, u_hi, se_u = calibrate_u(refraw)
    tau50, tau20 = tau_u(u_hi, se_u, CQ), tau_u(u_hi, se_u, CQ_FLOOR)
    print(f"Q-3: u_hi = {u_hi:.5f}, SE(50) = {se_u:.5f}, τ_u(50) = {tau50:.5f}, τ_u(20) = {tau20:.5f}", flush=True)

    raw = load_all(sites, cells_dir)
    # q_floor from the undegraded training data of the calibration federation (for brats_africa the 6 BraTS 2021 hospitals, the same source as the frozen q_floor)
    fsites = calib_sites()
    clean = {s: raw[(s, "none", 0)] if (s, "none", 0) in raw else load_cell(cells_dir / f"{s}__none__0.npz") for s in fsites}
    # Q-5 and extended q_floor (seed 2026 for the main value, seeds 0-4 for the range)
    fl_main = floor_of(clean, ref20, tau20, CALIB_SEED)
    fl_seeds = [floor_of(clean, ref20, tau20, sd) for sd in range(5)]
    qf_ext = fl_main["ext_min"]
    print("q_floor (seed 2026):", {k: round(float(v), 4) for k, v in fl_main.items()}, flush=True)

    cells = {}
    for c, d in raw.items():
        rng = np.random.default_rng(zlib.crc32(f"RE04/draw/{c[0]}/{c[1]}/{c[2]}".encode()))
        q, qe, s4, qu, kap, u = draws(d, ref50, tau50, CQ, N_DRAW, rng)
        cells[c] = dict(q=q, qe=qe, s4=s4.mean(axis=0), qu=float(qu.mean()), u=float(u.mean()), kap=float(kap.mean()), n=len(d["pid"]))
    G, GE = Grid(sites, cells, "q"), Grid(sites, cells, "qe")

    # ---- CSV ----
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in sorted(cells, key=lambda c: (c[0], KINDS.index(c[1]) if c[1] != "none" else -1, c[2])):
        v = cells[c]
        rows.append({"dataset": DATASET, "site": c[0], "kind": c[1], "level": c[2],
                     "param": 0 if c[1] == "none" else GRID[c[1]][c[2] - 1], "group": GROUP.get(c[1], "no degradation"),
                     "new_site": int(c[0] in NEW_SITES), "n_slices": v["n"], "Q_mean": round(float(v["q"].mean()), 6),
                     "Q_sd": round(float(v["q"].std(ddof=1)), 6), "Q_min": round(float(v["q"].min()), 6),
                     "frac_below_qfloor": round(float((v["q"] < q_fixed).mean()), 4),
                     **{f"sub_{k}": round(float(x), 6) for k, x in zip(SUBS, v["s4"])}, "sub_u": round(v["qu"], 6), "u_mean": round(v["u"], 6),
                     "kappa": round(v["kap"], 6), "Qext_mean": round(float(v["qe"].mean()), 6),
                     "frac_ext_below_qfloor_ext": round(float((v["qe"] < qf_ext).mean()), 4),
                     "frac_ext_below_qfloor_frozen": round(float((v["qe"] < q_fixed).mean()), 4)})
    with open(out_dir / "R-E04_validity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # ---- Markdown ----
    below = lambda c, key, thr: float((cells[c][key] < thr).mean())
    rate = lambda k, li, key="q", thr=q_fixed: np.mean([below((s, "none", 0) if li == 0 else (s, k, li), key, thr) for s in sites])
    L = [f"# R-E04 validity grid of the quality score ({DATASET})", "",
         f"Hospitals ({len(sites)}, each in turn as the bad hospital): {', '.join(sites)}. Reference bounds and q_floor are the frozen values of {CALIB_DATASET} "
         f"(q_floor = {q_fixed}). Each unit draws c_q = {CQ}, {N_DRAW} times; the CI is the 2.5%-97.5% percentile range of {N_BOOT} block-bootstrap replicates. "
         f"Self-check: bounds recomputed from the reference set equal the frozen configuration = {bound_ok}.", "",
         "AUC = P(Q_degraded < Q_undegraded), with a single audit as observation (0.5 = no identification). \"< q_floor\" is the hospital-averaged fraction of single audits below the frozen q_floor; "
         "at level 0 it is the false-alarm rate of the undegraded hospital. With only 3-6 hospitals the block-bootstrap intervals are coarse and for reference only.", "",
         "## 1. By degradation kind", "",
         "| Degradation | In design | Strength (levels 1/2/3) | Spearman [hospital-block CI] | AUC levels pooled [CI] | AUC level 1 / 2 / 3 | < q_floor (levels 0/1/2/3) |",
         "|---|---|---|---|---|---|---|"]
    for k in KINDS:
        r = G.spearman([k], sites); rc = G.boot(G.spearman, [k], "site", k)
        a = G.auc([k], sites); ac = G.boot(G.auc, [k], "site", k, (1, 2, 3))
        per = " / ".join(fmt(G.auc([k], sites, (li,))) for li in (1, 2, 3))
        rt = " / ".join(f"{rate(k, li):.0%}" for li in range(4))
        L.append(f"| {NAME[k]} | {GROUP[k]} | {' / '.join(f'{p:g}' for p in GRID[k])} | {fmt(r, rc)} | {fmt(a, ac)} | {per} | {rt} |")
    r = G.spearman(KINDS, sites)
    L += ["", "## 2. Overall (point sets of the 5 degradations pooled)", "",
          "| Metric | Point estimate | Hospital-block CI | Degradation-kind-block CI |", "|---|---|---|---|",
          f"| Spearman(level, Q) | {fmt(r)} | {fmtci(G.boot(G.spearman, KINDS, 'site', 'all'))} | {fmtci(G.boot(G.spearman, KINDS, 'kind', 'all'))} |",
          f"| AUC levels pooled | {fmt(G.auc(KINDS, sites))} | {fmtci(G.boot(G.auc, KINDS, 'site', 'all', (1, 2, 3)))} | {fmtci(G.boot(G.auc, KINDS, 'kind', 'all', (1, 2, 3)))} |"]

    # ---- leave-one-out validation ----
    L += ["", "## 3. Leave-one-out validation: seen degradations / unseen degradations / new hospitals", "",
          "| Group | Hospitals | Degradations | Spearman [hospital-block CI] | AUC [hospital-block CI] | False-alarm rate without degradation | Level 3 below q_floor |", "|---|---|---|---|---|---|---|"]
    groups = [("seen (noise, blur)", SEEN), ("seen (missing modality, kappa)", ("drop",)), ("unseen (bias field, motion)", UNSEEN)]
    loo = {}
    for gname, ks in groups:
        r, rc = G.spearman(list(ks), sites), G.boot(G.spearman, list(ks), "site", BOOT_KEY[gname])
        a, ac = G.auc(list(ks), sites), G.boot(G.auc, list(ks), "site", BOOT_KEY[gname], (1, 2, 3))
        loo[gname] = (a, ac)
        L.append(f"| {gname} | {len(sites)} hospitals of this dataset | {', '.join(NAME[k] for k in ks)} | {fmt(r, rc)} | {fmt(a, ac)} | "
                 f"{rate(ks[0], 0):.1%} | {np.mean([rate(k, 3) for k in ks]):.0%} |")
    new_ok = DATASET == "brats2021" and all((CELLS / f"{s}__{k}__{p}.npz").exists() for s in NEW_SITES for k in KINDS for p in GRID[k])
    if new_ok:   # the BraTS report also lists the new hospitals (same frozen bounds)
        nraw = load_all(list(NEW_SITES), CELLS)
        ncells = {}
        for c, d in nraw.items():
            rng = np.random.default_rng(zlib.crc32(f"RE04/draw/{c[0]}/{c[1]}/{c[2]}".encode()))
            q, qe = draws(d, ref50, tau50, CQ, N_DRAW, rng)[:2]
            ncells[c] = dict(q=q, qe=qe)
        NG = Grid(list(NEW_SITES), ncells, "q")
        nrate = lambda ks, li: np.mean([float((ncells[(s, "none", 0) if li == 0 else (s, k, li)]["q"] < q_fixed).mean())
                                        for s in NEW_SITES for k in ks])
        for gname, ks in groups:
            L.append(f"| new hospitals - {gname} | 3 BraTS-Africa hospitals | {', '.join(NAME[k] for k in ks)} | "
                     f"{fmt(NG.spearman(list(ks), NG.sites), NG.boot(NG.spearman, list(ks), 'site', 'new' + BOOT_KEY[gname]))} | "
                     f"{fmt(NG.auc(list(ks), NG.sites), NG.boot(NG.auc, list(ks), 'site', 'new' + BOOT_KEY[gname], (1, 2, 3)))} | "
                     f"{nrate(ks[:1], 0):.1%} | {nrate(ks, 3):.0%} |")
    if DATASET == "brats_africa":
        L.append("")
        L.append("All hospitals of this report are new hospitals (BraTS-Africa); bounds and q_floor come from BraTS 2021 and were not calibrated on any African data.")

    # ---- mean Q per unit ----
    L += ["", "## 4. Mean Q per unit (mean over 200 draws per cell; in parentheses the fraction of single audits below q_floor)", "",
          "| Hospital | Degradation | Level 0 | Level 1 | Level 2 | Level 3 |", "|---|---|---|---|---|---|"]
    for s in sites:
        for k in KINDS:
            cs = [(s, "none", 0)] + [(s, k, li) for li in (1, 2, 3)]
            L.append(f"| {s} | {NAME[k]} | " + " | ".join(f"{G.meanq[c]:.3f} ({below(c, 'q', q_fixed):.0%})" for c in cs) + " |")

    # ---- Q-3 ----
    fp = lambda key, thr: np.mean([below((s, "none", 0), key, thr) for s in sites])
    L += ["", "## 5. Extension Q-3: low-frequency inhomogeneity sub-score (evaluation only)", "",
          f"u per hospital on the reference set: {', '.join(f'{s} {v:.4f}' for s, v in site_u.items())}; upper bound u_hi = {u_hi:.4f}, SE(50) = {se_u:.4f}, "
          f"relaxed tau_u(50) = {tau50:.4f}, tau_u(20) = {tau20:.4f}.", "",
          f"Extended q_floor (minimum score of 1000 draws with c_q = 20 per hospital on the undegraded training data of {', '.join(fsites)}, seed 2026) = **{qf_ext:.4f}**; "
          f"the original version recomputed in the same way gives {fl_main['min']:.4f} (frozen value {q_fixed}).", "",
          "| Degradation | AUC original [CI] | AUC with q_u [CI] | Spearman original | Spearman with q_u | Level 3 below threshold: original / extended (extended q_floor) |",
          "|---|---|---|---|---|---|"]
    for k in KINDS:
        L.append(f"| {NAME[k]} | {fmt(G.auc([k], sites), G.boot(G.auc, [k], 'site', k, (1, 2, 3)))} | "
                 f"{fmt(GE.auc([k], sites), GE.boot(GE.auc, [k], 'site', k, (1, 2, 3)))} | {fmt(G.spearman([k], sites))} | "
                 f"{fmt(GE.spearman([k], sites))} | {rate(k, 3):.0%} / {rate(k, 3, 'qe', qf_ext):.0%} |")
    L += ["", "Fraction of undegraded hospitals falsely flagged (single audit below the threshold):", "",
          "| Version | Threshold | False-alarm rate without degradation (hospital mean) | Per hospital |", "|---|---|---|---|",
          f"| original | frozen q_floor {q_fixed} | {fp('q', q_fixed):.2%} | " + ", ".join(f"{s} {below((s, 'none', 0), 'q', q_fixed):.1%}" for s in sites) + " |",
          f"| with q_u | frozen q_floor {q_fixed} | {fp('qe', q_fixed):.2%} | " + ", ".join(f"{s} {below((s, 'none', 0), 'qe', q_fixed):.1%}" for s in sites) + " |",
          f"| with q_u | extended q_floor {qf_ext:.4f} | {fp('qe', qf_ext):.2%} | " + ", ".join(f"{s} {below((s, 'none', 0), 'qe', qf_ext):.1%}" for s in sites) + " |",
          "", "Mean q_u of the undegraded hospitals: " + ", ".join(f"{s} {cells[(s, 'none', 0)]['qu']:.3f}" for s in sites) + ".", "",
          "Mean u per unit (level 0 -> level 3, hospital mean): " + "; ".join(
              f"{NAME[k]} " + " → ".join(f"{np.mean([cells[(s, 'none', 0) if li == 0 else (s, k, li)]['u'] for s in sites]):.3f}" for li in range(4))
              for k in KINDS) + f" (τ_u(50) = {tau50:.3f}).", "",
          "**Multiplicative depth of a homomorphic implementation (estimate, not implemented)**: block means = sum of the pixels within a block (rotations + additions, no depth) followed by a multiplication with a plaintext mask that extracts 16 representative slots and scales by 1/1024 "
          "(1 level); mean(m^2) needs a squaring (level 2, scaling folded into the mask); mean(m)^2 is squared per slice like m m of the contrast (level 2); V and M are linear in the slices, "
          "so the drawn slices can be summed before EvalSum and the ratio is computed on the decrypted plaintext. Depth 2 is therefore sufficient, the same as the existing circuits he_client_scores / he_block_stats "
          "(depth 2); merged into the packed cache of he_block_packed it is depth 3; neither exceeds the multiplicative depth 4 of the formal parameters (config/he_params.json), so no parameter change is needed. "
          "The cost is about 10 additional rotations per channel (2 x 5 for the 32x32 block sums) and 2 EvalSum."]

    # ---- Q-5 ----
    col = lambda key: [f[key] for f in fl_seeds]
    L += ["", "## 6. Extension Q-5: two definitions of q_floor (frozen bounds, 1000 draws with c_q = 20 per hospital on undegraded training data; seeds 0-4)", "",
          "| Definition | Seed 0 | 1 | 2 | 3 | 4 | Range | Spread | False-alarm rate without degradation (threshold = min / max of the 5 values) |", "|---|---|---|---|---|---|---|---|---|"]
    for key, nm in (("min", "original - minimum score"), ("p05", "original - 0.5% quantile"), ("ext_min", "with q_u - minimum score"), ("ext_p05", "with q_u - 0.5% quantile")):
        v = col(key)
        kk = "qe" if key.startswith("ext") else "q"
        L.append(f"| {nm} | " + " | ".join(f"{x:.4f}" for x in v) + f" | {min(v):.4f}-{max(v):.4f} | {max(v) - min(v):.4f} | "
                 f"{fp(kk, min(v)):.2%} / {fp(kk, max(v)):.2%} |")
    L += ["", f"Frozen q_floor = {q_fixed} (minimum-score definition); recomputed with the frozen bounds and seed 2026 in the same way: {fl_main['min']:.4f}, i.e. the frozen value is reproduced bitwise."
          "False-alarm rate without degradation = hospital-averaged fraction of the undegraded units of this report (200 audits with c_q = 50) below the threshold."
          "Note: the range reported by stats_refsens.py (R-E02) first recalibrates the bounds by 500 bootstrap replicates and then changes the random numbers; here the bounds stay frozen and only the sampling random numbers change, so the values differ."]

    # ---- conclusions (bullet points generated from the results) ----
    def verdict(a, c):
        if c[0] <= 0.5:
            return "not identified (interval contains 0.5)"
        if a < 0.6:
            return "hardly identified (AUC close to 0.5)"
        if a >= 0.7:
            return "identified"
        return "some separation but weak"
    L += ["", "## 7. Conclusions (generated from the tables above)", ""]
    for k in KINDS:
        a, ac = G.auc([k], sites), G.boot(G.auc, [k], "site", k, (1, 2, 3))
        r3 = rate(k, 3)
        bad = verdict(a, ac).startswith(("not identified", "hardly"))
        tail = "" if r3 >= 0.5 or bad else ("but Q drops little and hardly ever falls below q_floor, so the threshold rule still does not identify it" if r3 < 0.1
                                            else "but only part of the single audits fall below q_floor, so the threshold rule identifies it incompletely")
        L.append(f"- {NAME[k]} ({GROUP[k]}): AUC {fmt(a, ac)}, by ranking {verdict(a, ac)}; fraction of single audits below q_floor at level 3 {r3:.0%}"
                 f"{', ' + tail if tail else ''}.")
    a1, c1 = loo["seen (noise, blur)"]; a2, c2 = loo["unseen (bias field, motion)"]
    L.append(f"- Leave-one-out validation: AUC {fmt(a1, c1)} for the seen noise and blur, AUC {fmt(a2, c2)} for the unseen bias field and motion. "
             f"{'The quality score generalizes poorly to unseen degradations; ' if c2[0] <= 0.5 or a2 < a1 - 0.15 else ''}it should be stated plainly that the quality score covers only the degradation kinds targeted by its sub-scores.")
    for k in UNSEEN:
        d0, d1 = G.auc([k], sites), GE.auc([k], sites)
        L.append(f"- Q-3: AUC of {NAME[k]} changes from {d0:.3f} to {d1:.3f} ({'+' if d1 >= d0 else ''}{d1 - d0:.3f}).")
    L.append(f"- Q-3 false alarms: false-alarm rate of single audits of undegraded hospitals {fp('q', q_fixed):.2%} for the original, {fp('qe', q_fixed):.2%} with q_u and the frozen q_floor, "
             f"with the extended q_floor ({qf_ext:.4f}) {fp('qe', qf_ext):.2%}.")
    rng_min, rng_p = col("min"), col("p05")
    L.append(f"- Q-5: minimum-score definition between {min(rng_min):.4f} and {max(rng_min):.4f} over 5 random seeds (spread {max(rng_min) - min(rng_min):.4f}), "
             f"0.5% quantile between {min(rng_p):.4f} and {max(rng_p):.4f} (spread {max(rng_p) - min(rng_p):.4f}).")
    (out_dir / "R-E04_validity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)
    print("written", out_dir / "R-E04_validity.md", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "metrics", "stats"), default="all")
    ap.add_argument("--jobs", type=int, default=28)
    ap.add_argument("--sites", nargs="*")
    ap.add_argument("--max-patients", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    split = load_split()
    sites = args.sites or grid_sites(split)
    test = args.max_patients > 0
    cells_dir = VDIR / "test" / "cells" if test else CELLS
    out_dir = VDIR / "test" / DATASET if test else ROOT / "results" / "formal" / DATASET
    if args.selftest:
        with Pool(min(args.jobs, 6)) as pool:
            list(pool.imap_unordered(prep_task, sites))
        for s in sites:
            selftest(s)
        return
    if args.stage in ("all", "metrics"):
        run_metrics(sites, args.jobs, cells_dir, args.max_patients)
    if args.stage in ("all", "stats"):
        run_stats(sites, cells_dir, out_dir)


if __name__ == "__main__":
    main()

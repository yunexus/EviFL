"""Check of the noise degradation (Table S18): does the quality score detect noise only because the background becomes noisy? CPU and plaintext only, no training.

Problem: whole-image Gaussian noise also affects the zero background outside the brain; BraTS is skull-stripped, so real
data never have a noisy background, and the quality score must not rely on it.
Two more realistic noises (same strengths sigma in {0.05, 0.10, 0.20}, pixels scaled to [0,1]):
  gauss_brain   independent Gaussian noise only inside the brain (any channel > 0), background 0, clipped to [0,1]
  rician_brain  Rician noise only inside the brain: y = sqrt((x + n1)^2 + n2^2), n1, n2 ~ N(0, sigma^2) independent (noise
                model of MRI magnitude images)
  random numbers derived from (type, strength, patient), reproducible.
Statistics (as in the quality-validity grid): each hospital in turn degraded; frozen bounds tolerant_bounds(c_q = 50) and
  frozen q_floor; 50 slices x 200 draws per cell; AUC (including cross-hospital comparisons, Grid.auc), fraction below
  q_floor per level, mean Q per level, active sub-scores; next to the original whole-image Gaussian noise. The fraction
  of brain pixels is also reported.
Output: results/formal/<dataset>/noise_check.md; cell cache work/validity/cells_noise/
Usage: CUDA_VISIBLE_DEVICES="" PFL_DATASET=lgg python src/experiments/noise_check.py
"""
import json
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evifl"))
import paths  # noqa: E402,F401  (puts all source folders on sys.path, see src/evifl/paths.py)
import stats_validity as sv  # noqa: E402
from stats_validity import (CELLS, CQ, DATASET, GRID, KEYS, N_DRAW, RAW, ROOT, VDIR, Grid, completeness, draws,  # noqa: E402
                            grid_sites, load_cell, load_config, load_split, metrics_of, pid_of, prep_task, save_npz,
                            tolerant_bounds)
from score import SUBS  # noqa: E402

NCELLS = VDIR / "cells_noise"
NKINDS = ("gauss_brain", "rician_brain")
LEVELS = GRID["noise"]
NAME = {"noise": "whole-image Gaussian (original)", "gauss_brain": "brain-only Gaussian", "rician_brain": "brain-only Rician"}


def add(imgs, kind, sigma, pid):
    rng = np.random.default_rng(zlib.crc32(f"NOISECHK/{kind}/{sigma}/{pid}".encode()))
    x = imgs.astype(np.float64) / 255.0
    brain = (imgs.max(axis=-1) > 0)[..., None]
    n1 = rng.normal(0.0, sigma, x.shape)
    if kind == "gauss_brain":
        y = x + n1
    else:
        n2 = rng.normal(0.0, sigma, x.shape)
        y = np.sqrt((x + n1) ** 2 + n2 ** 2)
    y = np.where(brain, np.clip(y, 0.0, 1.0), 0.0)
    return np.round(y * 255.0).astype(np.uint8), float(brain.mean())


def cell_task(args):
    site, kind, p = args
    f = NCELLS / f"{site}__{kind}__{p}.npz"
    if f.exists():
        return f.name
    split = load_split()
    pid = pid_of(split, site)
    x = np.load(RAW / f"{site}_train.npy", mmap_mode="r")
    rows, Vs, Ms, pats, comp, bfrac = [], [], [], [], [], []
    for q in dict.fromkeys(pid.tolist()):
        m = np.flatnonzero(pid == q)
        imgs, bf = add(np.asarray(x[m[0]:m[-1] + 1]), kind, p, q)
        mt, V, M = metrics_of(imgs, len(imgs))
        rows.append(mt); Vs.append(V); Ms.append(M); pats.append(q); bfrac.append(bf)
        comp.append(completeness(mt[:, 4].sum(), mt[:, 5].sum()))
    mt = np.concatenate(rows)
    save_npz(f, **{k: mt[:, i] for i, k in enumerate(KEYS)}, V=np.concatenate(Vs), M=np.concatenate(Ms),
             pid=pid, patients=np.array(pats), comp=np.array(comp), brain_frac=np.array(bfrac))
    return f.name


def main():
    sites = grid_sites(load_split())
    with Pool(min(len(sites), 6)) as pool:
        list(pool.imap_unordered(prep_task, sites))
    NCELLS.mkdir(parents=True, exist_ok=True)
    tasks = [(s, k, p) for s in sites for k in NKINDS for p in LEVELS]
    t0 = time.time()
    with Pool(12) as pool:
        for name in pool.imap_unordered(cell_task, tasks):
            print("  done", name, f"{time.time() - t0:.0f} s", flush=True)
    ref = tolerant_bounds(load_config(), CQ)
    q_floor = json.loads(sv.rules_file().read_text(encoding="utf-8"))["q_floor"]
    raw = {}
    for s in sites:
        raw[(s, "none", 0)] = load_cell(CELLS / f"{s}__none__0.npz")
        for li, p in enumerate(LEVELS, 1):
            raw[(s, "noise", li)] = load_cell(CELLS / f"{s}__noise__{p}.npz")
            for k in NKINDS:
                raw[(s, k, li)] = load_cell(NCELLS / f"{s}__{k}__{p}.npz")
    cells, binds = {}, {}
    for c, d in raw.items():
        rng = np.random.default_rng(zlib.crc32(f"RE04/draw/{c[0]}/{c[1] if c[1] != 'none' else 'none'}/{c[2]}".encode()))
        q, _, s4, _, kap, _ = draws(d, ref, 1e9, CQ, N_DRAW, rng)
        cells[c] = {"q": q}
        mn = s4.min(axis=1, keepdims=True)
        binds[c] = ((s4 == mn) & (mn < 1)).mean(axis=0)
    G = Grid(sites, cells, "q")
    bf = np.mean([raw[(s, "gauss_brain", 1)]["brain_frac"].mean() for s in sites])
    L = [f"# Noise check: noise only inside the brain, Rician noise ({DATASET})", "",
         f"{len(sites)} hospitals ({', '.join(sites)}). As in the validity grid: frozen bounds (c_q = {CQ}), frozen q_floor = {q_floor}, {N_DRAW} draws per cell."
         f"brain pixels (any channel > 0) make up {bf:.1%} of a slice on average.", "",
         "| Noise | AUC (levels 1/2/3 pooled) | AUC level 1 / 2 / 3 | Mean Q (levels 0/1/2/3) | Below q_floor (levels 1/2/3) | Active sub-scores (level 3: brightness/contrast/blur/noise) |",
         "|---|---|---|---|---|---|"]
    q0 = np.mean([cells[(s, "none", 0)]["q"].mean() for s in sites])
    for k in ("noise",) + NKINDS:
        a = G.auc([k], sites)
        al = [G.auc([k], sites, (li,)) for li in (1, 2, 3)]
        mq = [np.mean([cells[(s, k, li)]["q"].mean() for s in sites]) for li in (1, 2, 3)]
        lf = [np.mean([(cells[(s, k, li)]["q"] < q_floor).mean() for s in sites]) for li in (1, 2, 3)]
        bd = np.mean([binds[(s, k, 3)] for s in sites], axis=0)
        L.append(f"| {NAME[k]} | {a:.3f} | " + " / ".join(f"{v:.3f}" for v in al) + f" | {q0:.3f} / " + " / ".join(f"{v:.3f}" for v in mq) +
                 " | " + " / ".join(f"{v:.0%}" for v in lf) + " | " + " / ".join(f"{v:.0%}" for v in bd) + " |")
    L += ["", "mean Q at level 1 per hospital (original / brain-only Gaussian / brain-only Rician):" +
          "; ".join(f"{s} " + " / ".join(f"{cells[(s, k, 1)]['q'].mean():.3f}" for k in ("noise",) + NKINDS) for s in sites)]
    out = ROOT / "results" / "formal" / DATASET / "noise_check.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

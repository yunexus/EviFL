"""Replay study (Table S27): calibration of the simulated forensic replay on honest updates, and replays under attacks.

Single-round replays only, no federated retraining: the starting points are the global models saved by the
data-substitution runs (--keep-globals). One unit = (seed, round, hospital).
  ref  in the reference environment (this environment, deterministic, GPU 2) the round is replayed with the registered
       data and the update dtheta' is saved; it is also checked that the update hashes of honest rounds in the training
       logs are reproduced bitwise (validation of the replay itself)
  cmp  in a submitter environment (--env), the submitted update dtheta is trained with the registered data (honest) or
       with attacked data / configuration (--attack) and compared with the reference update:
         exact    bitwise-identical update hash
         d_rel    ||dtheta - dtheta'||_2 / ||dtheta||_2 (trainable parameters only)
         d_cos    1 - cos(dtheta, dtheta')
         d_layer  95th percentile of the relative errors of the parameter tensors
         d_func   mean absolute difference of the sigmoid outputs of the two models on a probe set (64 reference slices
                  drawn with a secret seed)
         d_mask   1 - Dice between the predicted masks (threshold 0.5) of the two models on the probe set
Submitter environments (--env): same (same environment and GPU), gpu3 (same environment, GPU 3), nondet (deterministic
  mode off, cuDNN benchmark on), torch26 (separate PyTorch 2.6 / CUDA 12.4 environment, run with the python of
  work/venv_torch26), cpu (CPU, FP32).
Attacks (--attack, trained in the submitter environment):
  sub<p>     a random fraction p of the slices (with labels) replaced by slices of another hospital; sub1b replaces one batch (16 slices)
  del20      a random 20% of the slices removed         flip20 / flip100  labels of a random 20% / all slices inverted
  seed       training seed + 1 (shuffling and augmentation change)      order  storage order shuffled (same seed)
  lr2 / lr05 learning rate x2 / x0.5                    ep2  2 local epochs
Output: work/srfe/<dataset>/ref/*.pt (reference updates), results/formal/<dataset>/R-E10_srfe/<env>__<attack>.csv
Usage: PFL_DATASET=lgg python src/experiments/srfe_replay.py ref --gpu 2
       PFL_DATASET=lgg python src/experiments/srfe_replay.py cmp --env nondet --attack none --gpu 2
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse   # noqa: E402
import csv   # noqa: E402
import sys   # noqa: E402
import time   # noqa: E402
import zlib   # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np   # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from config_paths import DATASET  # noqa: E402
from dataset import ROOT, load_site_slices, load_split  # noqa: E402

RUN = {"lgg": ("L-E14", "S0_attack_HT_10_noise"), "brats2021": ("B-E14", "S0_attack_UPENN_10_noise")}[DATASET]
ATTACKER = {"lgg": "HT", "brats2021": "UPENN"}[DATASET]
ROUNDS = {"lgg": [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50], "brats2021": [5, 25, 45]}[DATASET]
SEEDS = [0, 1, 2, 3, 4]
TRAIN = dict(num_rounds=50, lr=1e-3, local_epochs=1, batch_size=16)
F = ROOT / "results" / "formal" / DATASET
WORK = ROOT / "work" / "srfe" / DATASET
OUT = F / "R-E10_srfe"
PROBE_N = 64


def units(sites):
    return [(s, t, site) for s in SEEDS for t in ROUNDS for site in sites]


def key(u):
    return f"s{u[0]}_r{u[1]:02d}_{u[2]}"


def run_dir(seed):
    return F / RUN[0] / RUN[1] / "ours" / f"seed{seed}"


def global_state(seed, rnd):
    import torch
    return torch.load(run_dir(seed) / "globals" / f"round{rnd:03d}.pt", map_location="cpu", weights_only=False)


def logged_hash(seed, rnd, site):
    with open(run_dir(seed) / "train_log.csv", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["round"]) == rnd and r["site"] == site:
                return r["global_hash"], r["update_hash"]
    return None, None


def attacked(kind, site, sites, x, y, seed, rnd):
    """Training data (images, labels) and training configuration after the attack."""
    rng = np.random.default_rng(zlib.crc32(f"srfe/{kind}/{seed}/{rnd}/{site}".encode()))
    cfg = dict(TRAIN)
    sd = seed
    n = len(x)
    if kind.startswith("sub"):
        other = sites[(sites.index(site) + 1) % len(sites)]
        ox, oy = load_site_slices(other, "train")
        k = 16 if kind == "sub1b" else int(round(float(kind[3:]) / 100 * n))
        pick = rng.choice(n, min(k, n), replace=False)
        src = rng.choice(len(ox), len(pick), replace=len(pick) > len(ox))
        x, y = x.copy(), y.copy()
        x[pick], y[pick] = ox[src], oy[src]
    elif kind == "del20":
        keep = np.sort(rng.choice(n, n - int(round(0.2 * n)), replace=False))
        x, y = x[keep], y[keep]
    elif kind in ("flip20", "flip100"):
        y = y.copy()
        pick = rng.random(n) < 0.2 if kind == "flip20" else np.ones(n, bool)
        y[pick] = 1 - y[pick]
    elif kind == "seed":
        sd = seed + 1
    elif kind == "order":
        perm = rng.permutation(n)
        x, y = x[perm], y[perm]
    elif kind == "lr2":
        cfg["lr"] *= 2
    elif kind == "lr05":
        cfg["lr"] *= 0.5
    elif kind == "ep2":
        cfg["local_epochs"] = 2
    elif kind != "none":
        raise ValueError(kind)
    return x, y, cfg, sd


def train_one(gstate, x, y, seed, rnd, site_index, cfg, device, env):
    import torch
    import local_train as LT
    if env == "nondet":
        orig = LT.set_seed

        def set_seed_nondet(s):
            orig(s)
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
        LT.set_seed = set_seed_nondet
    try:
        xi, yi = torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))
        if DATASET == "lgg" and device != "cpu":            # as in the training runs: the whole LGG data on the GPU
            xi, yi = xi.to(device), yi.to(device)
            dev = None
        else:
            dev = device
        state, _ = LT.local_train(gstate, xi, yi, seed=seed, server_round=rnd, site_index=site_index, device=dev, **cfg)
    finally:
        if env == "nondet":
            LT.set_seed = orig
    return state


def trainable_names(state):
    return [k for k, v in state.items() if v.is_floating_point() and "running_" not in k]


def probe(sites):
    """Probe set: PROBE_N reference slices drawn with a secret seed (separate from contribution detection)."""
    xs = np.concatenate([load_site_slices(s, "clean")[0] for s in sites])
    rng = np.random.default_rng(zlib.crc32(b"srfe-probe-secret"))
    return xs[np.sort(rng.choice(len(xs), PROBE_N, replace=False))]


def predict(state, xp, device):
    import torch
    from model import build_unet
    from train_central import to_input
    m = build_unet().to(device).eval()
    m.load_state_dict(state)
    with torch.no_grad():                                    # 16 slices at a time: less GPU memory when sharing the GPU with training runs
        return np.concatenate([torch.sigmoid(m(to_input(torch.from_numpy(xp[k:k + 16]).to(device))).float()).cpu().numpy()
                               for k in range(0, len(xp), 16)])


def compare(g, sub, ref, xp, device):
    import torch
    from local_train import state_hash
    names = trainable_names(g)
    d_sub = [sub[k].float() - g[k].float() for k in names]
    d_ref = [ref[k].float() - g[k].float() for k in names]
    a, b = torch.cat([t.flatten() for t in d_sub]), torch.cat([t.flatten() for t in d_ref])
    rel = float((a - b).norm() / (a.norm() + 1e-12))
    cos = float(1 - torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))
    layer = float(np.percentile([float((s - r).norm() / (s.norm() + 1e-12)) for s, r in zip(d_sub, d_ref)], 95))
    ps, pr = predict(sub, xp, device), predict(ref, xp, device)
    ms, mr = ps > 0.5, pr > 0.5
    inter, tot = (ms & mr).sum(), ms.sum() + mr.sum()
    return dict(exact=state_hash(sub) == state_hash(ref), d_rel=rel, d_cos=cos, d_layer=layer,
                d_func=float(np.abs(ps - pr).mean()), d_mask=float(1 - 2 * inter / tot) if tot else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ref", "cmp"])
    ap.add_argument("--env", default="same")
    ap.add_argument("--attack", default="none")
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--sites", default="", help="only these hospitals (comma separated); default all")
    args = ap.parse_args()
    if args.env == "gpu3":
        args.gpu = "3"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import torch
    from local_train import state_hash
    sites = sorted(load_split()["clients"])
    use_sites = args.sites.split(",") if args.sites else sites
    device = "cpu" if args.env == "cpu" else "cuda"
    seeds = [int(s) for s in args.seeds.split(",")]
    todo = [u for u in units(use_sites) if u[0] in seeds]
    data = {s: load_site_slices(s, "train") for s in use_sites}
    (WORK / "ref").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "ref":
        out = OUT / "ref_check.csv"
        done = set()
        if out.exists():
            with open(out, newline="") as f:
                done = {r["unit"] for r in csv.DictReader(f)}
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["unit", "global_hash_ok", "logged_update_match", "seconds"])
            for u in todo:
                if key(u) in done:
                    continue
                seed, rnd, site = u
                g = global_state(seed, rnd)
                t0 = time.time()
                st = train_one(g, *data[site], seed, rnd, sites.index(site), dict(TRAIN), device, "same")
                sec = time.time() - t0
                torch.save(st, WORK / "ref" / f"{key(u)}.pt")
                gh, uh = logged_hash(seed, rnd, site)
                honest = not (site == ATTACKER and rnd >= 10)          # after the attack start the attacker submitted attacked updates, which cannot be used for checking
                w.writerow([key(u), gh == state_hash(g), (uh == state_hash(st)) if honest else "", f"{sec:.1f}"])
                f.flush()
                print(key(u), f"{sec:.1f}s", flush=True)
        return
    xp = probe(sites)
    out = OUT / f"{args.env}__{args.attack}.csv"
    done = set()
    if out.exists():
        with open(out, newline="") as f:
            done = {r["unit"] for r in csv.DictReader(f)}
    new = not out.exists()
    fields = ["unit", "seed", "round", "site", "env", "attack", "torch", "exact", "d_rel", "d_cos", "d_layer", "d_func", "d_mask", "seconds"]
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for u in todo:
            if key(u) in done:
                continue
            seed, rnd, site = u
            refp = WORK / "ref" / f"{key(u)}.pt"
            if not refp.exists():
                continue
            g = global_state(seed, rnd)
            x, y, cfg, sd = attacked(args.attack, site, sites, *data[site], seed, rnd)
            t0 = time.time()
            sub = train_one(g, x, y, sd, rnd, sites.index(site), cfg, device, args.env)
            sec = time.time() - t0
            ref = torch.load(refp, map_location="cpu", weights_only=False)
            res = compare(g, sub, ref, xp, "cuda" if torch.cuda.is_available() else "cpu")
            w.writerow(dict(unit=key(u), seed=seed, round=rnd, site=site, env=args.env, attack=args.attack,
                            torch=torch.__version__, seconds=f"{sec:.1f}", **res))
            f.flush()
            print(key(u), args.env, args.attack, res["exact"], f"{res['d_rel']:.2e}", f"{sec:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Detection of labels changed locally after registration by the per-round training-aware PDP (real PDP verification, not only sampling statistics).

Setup
  data: all training slices and labels of one LGG hospital (default DU); PDP block = raw slice + bit-packed label (crypto/commit.pdp_block)
  registration: all slices tagged (tags kept by the auditor)
  attack: after registration K = round(rho*n) random slices get the label of 1 pixel changed (the hardest case: images unchanged)
  each trial: challenge of c blocks from the batch of the round (all training slices, random nonce) -> proof from the
    local (modified) slices and labels -> verification with the stored tags; a failed verification is a detection
  honest control: no change, same challenges and verification, false alarms counted
  theory: exact detection probability without replacement 1 - C(n-K, c) / C(n, c); approximation with replacement 1 - (1 - rho)^c
Interruptible: every trial appends a line to the CSV; a rerun skips finished trials (the trial number determines the seed, so results are reproducible).
Output: results/formal/lgg/C18_label_pdp.csv (per trial), C18_label_pdp.md (summary)
Usage: PFL_DATASET=lgg OMP_NUM_THREADS=1 python src/experiments/label_tamper_pdp.py [--site DU] [--trials 200]
"""
import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from crypto import commit, pdp  # noqa: E402
from dataset import ROOT, load_site_slices  # noqa: E402

OUT = ROOT / "results" / "formal" / "lgg"
SETTINGS = [("tamper", 0.005), ("tamper", 0.01), ("honest", 0.0)]


def exact_detect(n, k, c):
    if k == 0:
        return 0.0
    c = min(c, n)
    return 1.0 - math.comb(n - k, c) / math.comb(n, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="DU")
    ap.add_argument("--c", type=int, default=460)
    ap.add_argument("--trials", type=int, default=200)
    a = ap.parse_args()

    x, y = load_site_slices(a.site, "train")
    n = len(x)
    pp, kp = pdp.setup(commit.PDP_BLOCK_BYTES), pdp.keygen()
    fid = a.site.encode()
    t0 = time.perf_counter()
    blocks = {i: commit.pdp_block(x[i], y[i]) for i in range(n)}
    tags = {i: pdp.tag_block(pp, kp.sk, fid, i, 0, blocks[i]) for i in range(n)}
    print(f"{a.site}: {n} slices, block {commit.PDP_BLOCK_BYTES} B, {pp.s} sectors; tagging at registration {time.perf_counter() - t0:.1f} s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "C18_label_pdp.csv"
    done = set()
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            done = {(r["site"], r["kind"], r["rho"], r["trial"]) for r in csv.DictReader(f)}
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["site", "kind", "rho", "trial", "n", "k", "c", "n_tampered_challenged", "detected", "seconds"])
        for kind, rho in SETTINGS:
            k = round(rho * n)
            for t in range(a.trials):
                key = (a.site, kind, f"{rho}", str(t))
                if key in done:
                    continue
                rng = random.Random(f"label-pdp/{a.site}/{kind}/{rho}/{t}")
                bad = set(rng.sample(range(n), k))
                local = dict(blocks)
                for i in bad:                                   # change the label of 1 pixel only, image unchanged
                    m = y[i].astype(bool).copy()
                    r_, c_ = rng.randrange(m.shape[0]), rng.randrange(m.shape[1])
                    m[r_, c_] = ~m[r_, c_]
                    local[i] = commit.pdp_block(x[i], m)
                ts = time.perf_counter()
                chal = pdp.make_challenge(t, a.site, range(n), rng.randbytes(32), a.c, nonce=rng.randbytes(16))
                proof = pdp.gen_proof_local(pp, kp.pk, chal, {i: local[i] for i, _ in chal.items})
                ok = pdp.verify_with_tpa_tags(pp, kp.pk, fid, chal, proof, {i: 0 for i, _ in chal.items}, tags)
                hit = sum(1 for i, _ in chal.items if i in bad)
                w.writerow([a.site, kind, rho, t, n, k, min(a.c, n), hit, int(not ok), round(time.perf_counter() - ts, 3)])
                f.flush()
                if (t + 1) % 20 == 0:
                    print(f"  {kind} ρ={rho}: {t + 1}/{a.trials}", flush=True)

    with open(csv_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["site"] == a.site]
    lines = [f"# Detection by PDP of labels changed after registration ({a.site}, real PDP verification, label of 1 pixel changed per modified slice)", "",
             "| Setting | n | K | c | Trials | Detected | Detection rate | Theory (without replacement) | Theory (with replacement) | Modified slice drawn but not detected |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for kind, rho in SETTINGS:
        rs = [r for r in rows if r["kind"] == kind and float(r["rho"]) == rho]
        if not rs:
            continue
        nn, kk, cc = int(rs[0]["n"]), int(rs[0]["k"]), int(rs[0]["c"])
        det = sum(int(r["detected"]) for r in rs)
        miss_when_hit = sum(1 for r in rs if int(r["n_tampered_challenged"]) > 0 and not int(r["detected"]))
        name = "honest (false alarms)" if kind == "honest" else f"labels changed rho = {rho:.1%}"
        approx = 1 - (1 - rho) ** cc if kk else 0.0
        lines.append(f"| {name} | {nn} | {kk} | {cc} | {len(rs)} | {det} | {det / len(rs):.3f} | {exact_detect(nn, kk, cc):.3f} | "
                     f"{approx:.3f} | {miss_when_hit} |")
    sec = [float(r["seconds"]) for r in rows]
    lines += ["", f"median time of one challenge (proof + verification) {np.median(sec):.2f} s."]
    (OUT / "C18_label_pdp.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

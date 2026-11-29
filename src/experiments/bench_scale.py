"""Scalability and CKKS parameters (Fig. 6e, Fig. S3c). All measured; timings depend on the machine load, which is recorded.

  --part pdp        time of PDP proof generation and verification vs. the number of challenged blocks c (real DU slices)
  --part score      homomorphic scoring time vs. c_q (parallel per slice, 20 processes x 2 threads, no cache)
  --part resolution scoring time of one slice vs. resolution (one ciphertext has 16384 slots, enough for 128x128 and
                    below; 256x256 would need a different circuit and is not measured)
  --part hospitals  total time of one audit round vs. the number of hospitals (PFL_DATASET=brats2021, the first 60 slices
                    of each hospital, hospitals audited one after another)
  --part fs         server cost per round: credential verification, aggregation, contribution detection (needs a GPU)
  --part ckks       scaling bits and noise-flooding strength: encryption / scoring / decryption time per slice,
                    ciphertext size, relative error against plaintext (3 real DU slices)
Output: results/formal/<dataset>/C8_<part>.md, results/formal/lgg/C9_ckks.md
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "20")

import argparse   # noqa: E402
import sys   # noqa: E402
import time   # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np   # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from audit.full_audit import SLICE_BYTES, AuditService, HospitalNode   # noqa: E402
from audit.parallel_hospital import HospitalPool   # noqa: E402
from audit.parallel_score import ScorePool   # noqa: E402
from config_paths import DATASET   # noqa: E402
from crypto import pdp   # noqa: E402
from dataset import ROOT, load_site_slices, load_split   # noqa: E402
from he import circuit   # noqa: E402
from he.circuit import BLOCK_STATS, HEContext, decrypt_packed, deploy_params, he_block_packed, serialize_ct   # noqa: E402
from quality import brightness, contrast, downsample, noise, sharpness   # noqa: E402

NUMA1 = list(range(20, 40)) + list(range(60, 80))
OUT = ROOT / "results" / "formal" / DATASET
PLAIN = dict(zip(BLOCK_STATS[:4], (brightness, contrast, sharpness, noise)))


def write(name, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join(lines) + f"\n\n1-minute load at the end {os.getloadavg()[0]:.1f}.\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def med(fn, reps=3):
    v = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        v.append(time.perf_counter() - t)
    return float(np.median(v))


def real_slices(site="DU", n=460):
    x, _ = load_site_slices(site, "train")
    return x[:n]


def real_masks(site="DU", n=460):
    return load_site_slices(site, "train")[1][:n]


def part_pdp():
    x = real_slices()
    pp, pool = pdp.setup(SLICE_BYTES), HospitalPool()
    h = HospitalNode("DU", x, ["A"] * len(x), pool=pool, masks=real_masks(n=len(x)))   # PDP block = slice + label
    enr = h.enroll(pp)
    pool.close()
    lines = ["# PDP time vs. number of challenged blocks c (real DU slices, median of 3 runs each)", "", "| c | proof by the hospital | verification by the auditor |", "|---|---|---|"]
    for c in (50, 115, 230, 460):
        chal = pdp.make_challenge(1, "DU", range(len(x)), enr.root, c)
        proof = h.prove(pp, chal)
        tv = med(lambda: pdp.verify_with_tpa_tags(pp, enr.pdp_pk, b"DU", chal, proof, {i: 0 for i, _ in chal.items}, enr.tags))
        lines.append(f"| {c} | {med(lambda: h.prove(pp, chal)):.3f} s | {tv:.3f} s |")
    write("C8_pdp.md", lines)


def part_score():
    x = real_slices(n=100)
    h = HospitalNode("DU", x, ["A"] * len(x), masks=real_masks(n=len(x)))   # with labels: the ciphertexts include the label channel (scoring includes the label sub-score)
    pub, scorer = h.he.public(), ScorePool()
    blobs = [h.ciphertext(i) for i in range(100)]
    scorer.score(pub, blobs[:2])                                    # start the process pool first; its start-up time is not counted
    lines = [f"# Homomorphic scoring time vs. c_q (image + label; {scorer.procs} processes x {scorer.threads} threads in parallel, no cache, real DU slices, median of 3 runs each)", "",
             "| c_q | scoring time | per slice |", "|---|---|---|"]
    for cq in (10, 20, 50, 100):
        t = med(lambda: scorer.score(pub, blobs[:cq]))
        lines.append(f"| {cq} | {t:.1f} s | {t / cq:.2f} s |")
    scorer.close()
    write("C8_score.md", lines)


def part_resolution():
    x = real_slices(n=3)
    lines = ["# Scoring time of one slice vs. resolution (1 process, 20 threads, 3 real DU slices, median of 3 runs each)", "",
             "One ciphertext has 16384 slots and cannot hold 256x256; measuring 256 would need a different circuit and is not done.", "",
             "| Resolution | encryption (per slice) | scoring (per slice) | largest relative error against plaintext | result |", "|---|---|---|---|---|"]
    keep = circuit.SIZE
    he = HEContext(**deploy_params())
    pub = he.public()
    for size in (64, 128):
        circuit.SIZE = size
        try:
            imgs = [downsample(a, size) for a in x]
            te = med(lambda: he.encrypt_slice(imgs[0]))
            cts = he.encrypt_slice(imgs[0])
            ts = med(lambda: he_block_packed(pub, cts))
            got = decrypt_packed(he, he_block_packed(pub, cts))
            err = max(abs(got[k] - fn(imgs[0])) / max(abs(fn(imgs[0])), 1e-12) for k, fn in PLAIN.items())
            lines.append(f"| {size}x{size} | {te:.3f} s | {ts:.2f} s | {err:.1e} | done |")
        except Exception as e:                                      # record the real outcome; not counted as a failure of the experiment
            lines.append(f"| {size}x{size} | - | - | - | not finished: {str(e)[:80]} |")
    circuit.SIZE = keep
    write("C8_resolution.md", lines)


def part_hospitals():
    split = load_split()
    sites = sorted(split["clients"])
    lines = ["# Total time of one audit round vs. number of hospitals (real BraTS slices, first 60 per hospital, round 1 with c_q = 50, hospitals audited one after another, hospital side in parallel)", "",
             "| Hospitals | auditor registration and trap templates in total | round-1 audit in total | per hospital |", "|---|---|---|---|"]
    pp, pool = pdp.setup(SLICE_BYTES), HospitalPool()
    for k in (1, 2, 4, 6):
        tpa = AuditService(pp, seed=0)
        hs, reg = {}, 0.0
        for s in sites[:k]:
            x, y = load_site_slices(s, "train")
            hs[s] = HospitalNode(s, x[:60], ["A"] * 60, pool=pool, masks=y[:60])
            reg += tpa.register(hs[s], hs[s].enroll(pp))
        t = time.perf_counter()
        for s, h in hs.items():
            tpa.audit(s, 1, h.commit(1, range(60)))
        t = time.perf_counter() - t
        tpa.close()
        lines.append(f"| {k} | {reg:.0f} s | {t:.0f} s | {t / k:.0f} s |")
        print(lines[-1], flush=True)
    pool.close()
    write("C8_hospitals.md", lines)


def part_ckks():
    x = [downsample(a, circuit.SIZE) for a in real_slices(n=3)]
    d = deploy_params()
    settings = [("frozen (flooding 2^18.048)", dict(d)), ("flooding 2^24", dict(d, flood_noise=24.0)), ("flooding 2^30", dict(d, flood_noise=30.0)),
                ("statistical security 64 bits", dict(d, stat_sec=64))]
    settings += [(f"no flooding, scaling {b} bits", dict(mult_depth=d["mult_depth"], scale_bits=b, enc_scale=d["enc_scale"], flood_noise=None)) for b in (40, 45, 50, 55)]
    lines = ["# CKKS parameters and noise flooding (ring dimension 32768, depth 4, 3 real DU slices, 1 process, 20 threads)", "",
             "| Setting | key generation | encryption (per slice) | scoring (per slice) | decryption (each) | ciphertext per channel | largest relative error of the 4 statistics | result |", "|---|---|---|---|---|---|---|---|"]
    for name, kw in settings:
        try:
            t = time.perf_counter()
            he = HEContext(**kw)
            pub = he.public()
            tk = time.perf_counter() - t
            te = med(lambda: he.encrypt_slice(x[0]))
            cts = [he.encrypt_slice(a) for a in x]
            ts = med(lambda: he_block_packed(pub, cts[0]))
            scored = [he_block_packed(pub, c) for c in cts]
            td = med(lambda: decrypt_packed(he, scored[0]))
            err = 0.0
            for a, c in zip(x, scored):
                got = decrypt_packed(he, c)
                err = max(err, *(abs(got[k] - fn(a)) / max(abs(fn(a)), 1e-12) for k, fn in PLAIN.items()))
            lines.append(f"| {name} | {tk:.1f} s | {te:.3f} s | {ts:.2f} s | {td:.3f} s | {len(serialize_ct(cts[0][0])) / 1e6:.2f} MB | {err:.1e} | done |")
        except Exception as e:
            lines.append(f"| {name} | - | - | - | - | - | - | not finished: {str(e)[:80]} |")
        print(lines[-1], flush=True)
    write("C9_ckks.md", lines)


def part_fs():
    """Server part of the cost: credential verification, aggregation, contribution detection (leave-one-out, real models, real reference set, GPU)."""
    import ckpt
    from audit.contribution import loo_contributions, weighted_average
    from crypto import credential
    from fl_runner import ServerEvaluator
    kp = credential.tpa_keygen()
    sc = credential.issue(kp.sk, credential.Credential("TPA", "CS", 1, "00", True, 0.9, "A", 1, "fp"))
    tv = med(lambda: credential.check_signature(kp.pk, sc), reps=20)
    from fl_runner import SITES          # hospitals of the current dataset (models taken from the attack-free runs of each seed; the timing does not depend on the model contents)
    src = {"lgg": "results/formal/lgg/L-E03/S0/ours", "brats2021": "results/formal/brats2021/B-E12/S0/ours"}[DATASET]
    states = {site: ckpt.load(ROOT / src / f"seed{i % 5}" / "model.pt") for i, site in enumerate(SITES)}
    w = {site: 1.0 for site in states}
    ta = med(lambda: weighted_average(states, w, list(states)))
    full = weighted_average(states, w, list(states))
    ev = ServerEvaluator(OUT / "analysis", part="clean", log_name="-")
    tl = med(lambda: loo_contributions(full, states, w, ev.dice_of))
    n, dn = len(SITES), {"lgg": "LGG", "brats2021": "BraTS 2021"}[DATASET]
    write("C5_fs.md", [f"# Server cost per round ({dn}, {n} hospitals, real models and reference set, medians)", "", "| Step | Time |", "|---|---|",
                       f"| verify one credential | {tv * 1000:.1f} ms |", f"| aggregate {n} models (CPU) | {ta:.2f} s |", f"| contribution detection: leave-one-out evaluation of {n} hospitals (GPU, reference set) | {tl:.1f} s |"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["pdp", "score", "resolution", "hospitals", "ckks", "fs"])
    ap.add_argument("--whole", action="store_true", help="whole machine (all logical cores of both CPUs; default: CPU 1 only)")
    args = ap.parse_args()
    if not args.whole:
        os.sched_setaffinity(0, NUMA1)
    globals()[f"part_{args.part}"]()

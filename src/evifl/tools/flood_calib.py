"""Noise-flooding decryption: estimate the noise of the worst-case decryption circuit, freeze it in
config/he_params.json, and check the precision after flooding.

Why estimate first: OpenFHE's NOISE_FLOODING_DECRYPT adds fresh random noise at every decryption whose size depends on
the error of the circuit output: the larger that error, the larger the flooding noise must be to cover it. The circuits
the hospitals decrypt are therefore run once in noise-estimation mode, and the log2 of the error is used as parameter
of the evaluation-mode context. The estimate depends on the circuit structure, hardly on the data, so it is computed
once and frozen.

Circuits decrypted by the hospitals (worst case)
  Q quality aggregate: sum of the packed score ciphertexts of c_q slices -> multiplication by the blinding factor a
    (addition chain) -> random cover r (he/blind.py)
  M modality count: sum of the packed score ciphertexts of all slices of a patient -> multiplication by a random
    positive integer -> random cover (he/blind_count.py)
  Traps and the key check at registration are circuits of the same kind on one slice, with smaller errors.
  Worst case: c_q at its maximum cq_max = 50; the patient with the most training slices; a at its maximum 1000; the
  same ciphertext added repeatedly (errors add up in the same direction). Inputs: 3 kinds of slices (all ones, two
  random fake slices); the maximum is taken. Frozen value = maximum over all cases + 1 bit of margin.

Why depth 4: in noise-flooding mode OpenFHE raises the scaling factor to 2^59 to leave precision for the flooding
noise, which lowers the numeric limit of a level: with depth 3 the limit is between 3e3 and 3e4 (measured), while the
blinded values reach 1e6 (random covers) or more and would overflow. One extra level (unused, as margin) raises the
limit above 3e10.

Checks (evaluation-mode context with the frozen value, Q and M circuits run again)
  1 unblinded statistics within relative error 1e-6 of the plaintext circuit; zero d values decrypt below the counting
    threshold
  2 20 decryptions of the same ciphertext all differ (the flooding noise is really added at every decryption) and are finite
  3 recorded: actual scaling factor, ring dimension, ciphertext size, spread of the 20 decryptions

Output: src/evifl/config/he_params.json (frozen), results/step2/flood_calib.md
Usage: python src/evifl/tools/flood_calib.py   (about 10 minutes and 3 GB of memory; do not run alongside training)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "20")   # physical cores of one CPU; 80 threads across two CPUs were about 5 times slower

import datetime   # noqa: E402
import json   # noqa: E402
import math   # noqa: E402
import random   # noqa: E402
import sys   # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402,F401  (sets the module search path, see src/evifl/paths.py)
import config_paths as CP  # noqa: E402  (paths: the data folder is read-only, products go to work/)
import openfhe   # noqa: E402
from crypto.policy import PolicyConfig   # noqa: E402
from dataset import ROOT   # noqa: E402
from he import blind, blind_count   # noqa: E402
from he.circuit import (BLOCK_STATS, HE_PARAMS_FILE, SIZE, SLOTS, HEContext, he_block_packed, pack_scale_vector,   # noqa: E402
                        serialize_ct)
from he.plain_circuit import plain_block_stats   # noqa: E402

DEPTH, SCALE_BITS, ENC_SCALE, STAT_SEC = 4, 50, 1.0 / SIZE, 30
MARGIN_BITS = 1.0
OUT = ROOT / "results" / "step2"
lines = []


def log(m=""):
    print(m, flush=True)
    lines.append(m)


def worst_case_sizes():
    """Maximum c_q and number of slices of the training patient with the most slices."""
    split = json.loads((CP.SPLIT_FILE).read_text(encoding="utf-8"))
    n_p = max(split["patients"][p]["n_slices"] for c in split["clients"].values() for p in c["train"])
    return PolicyConfig().cq_max, n_p


def inputs():
    rng = np.random.default_rng(7)
    return {"all ones": np.ones((SIZE, SIZE, 3)), "random fake slice 1": blind.fake_slice(rng), "random fake slice 2": blind.fake_slice(rng, (False, True))}


def repeat_sum(he, ct, n):
    acc = ct
    for _ in range(n - 1):
        acc = he.cc.EvalAdd(acc, ct)
    return acc


def cover(he, values):
    v = [0.0] * SLOTS
    v[:len(values)] = list(values)
    return he.cc.Encrypt(he.keys.publicKey, he.cc.MakeCKKSPackedPlaintext(v))


def circuits(he, ct, n_q, n_p, rng):
    """Returns {name: (ciphertext to decrypt, blinding parameters of slots 0..5 (total factor, added cover))}."""
    a = blind.A_RANGE[1]
    r = np.array([rng.uniform(-blind.R_MAG, blind.R_MAG) for _ in range(blind.N_COVER)])
    q = he.cc.EvalAdd(blind_count.int_mult(he.cc, repeat_sum(he, ct, n_q), a), cover(he, r))
    am = blind_count.A_MAX
    m_cov = [rng.uniform(-blind_count.MASK_R, blind_count.MASK_R) for _ in range(blind_count.N_HIDE)] + [0.0, 0.0]
    m = he.cc.EvalAdd(blind_count.int_mult(he.cc, repeat_sum(he, ct, n_p), am), cover(he, m_cov))
    return {"Q quality aggregate": (q, n_q * a, r[:6]), "M modality count": (m, n_p * am, np.array(m_cov))}


def decrypt6(he, ct):
    pt = he.cc.Decrypt(ct, he.keys.secretKey)
    pt.SetLength(6)
    return np.array(pt.GetRealPackedValue())


def main():
    n_q, n_p = worst_case_sizes()
    log(f"== worst case: c_q = {n_q}, at most {n_p} slices per patient, blinding a at most {blind.A_RANGE[1]}, multiplier of the modality count at most {blind_count.A_MAX}; "
        f"depth {DEPTH}, statistical security {STAT_SEC} bits ==")
    xs = inputs()

    # ---------------- stage 1: noise estimation
    log("\n== Stage 1: noise estimation (log2) ==")
    he = HEContext(DEPTH, SCALE_BITS, ENC_SCALE, noise_estimation=True)
    rng = random.Random(1)
    est = {}
    for xn, x in xs.items():
        ct = he_block_packed(he, he.encrypt_slice(x))
        for cn, (y, _, _) in circuits(he, ct, n_q, n_p, rng).items():
            est[(xn, cn)] = he.cc.Decrypt(y, he.keys.secretKey).GetLogError()
            log(f"  {xn:8s} {cn}: {est[(xn, cn)]:.3f}")
    vals = list(est.values())
    if not all(math.isfinite(v) for v in vals):
        log("check failed: non-finite noise estimate"); sys.exit(1)
    frozen = round(max(vals) + MARGIN_BITS, 3)
    log(f"  maximum {max(vals):.3f} + margin {MARGIN_BITS} bits -> frozen {frozen}")
    del he
    openfhe.ClearEvalMultKeys()
    openfhe.ReleaseAllContexts()

    # ---------------- stage 2: checks in evaluation mode
    log("\n== Stage 2: checks with an evaluation-mode context built from the frozen value ==")
    he = HEContext(DEPTH, SCALE_BITS, ENC_SCALE, flood_noise=frozen, stat_sec=STAT_SEC)
    problems, rel_max, spread = [], 0.0, {}
    sizes = {}
    for xn, x in xs.items():
        cts = he.encrypt_slice(x)
        sizes["input ciphertext (3 channels) bytes"] = sum(len(serialize_ct(c)) for c in cts)
        ct = he_block_packed(he, cts)
        sizes["packed score ciphertext bytes"] = len(serialize_ct(ct))
        sizes["packed ciphertext log2 scaling factor"] = round(math.log2(ct.GetScalingFactor()), 2)
        truth = np.array([plain_block_stats(x)[k] for k in BLOCK_STATS]) * pack_scale_vector()
        for cn, (y, mult, cov) in circuits(he, ct, n_q, n_p, random.Random(2)).items():
            dec = np.array([decrypt6(he, y) for _ in range(20)])
            if not np.all(np.isfinite(dec)):
                problems.append(f"{xn} {cn}: non-finite decrypted values")
                continue
            un = (dec[0] - cov[:6]) / mult
            slots = range(6) if cn.startswith("Q") else range(4, 6)      # slots 0..3 of the M circuit are covered by large random numbers and not restored
            for j in slots:
                if truth[j] != 0:
                    rel = abs(un[j] - truth[j]) / abs(truth[j])
                    rel_max = max(rel_max, rel)
                    if rel >= 1e-6:
                        problems.append(f"{xn} {cn} {BLOCK_STATS[j]}: relative error {rel:.1e} >= 1e-6")
                elif cn.startswith("M") and abs(dec[0][j]) >= blind_count.D_EPS_BLIND:
                    problems.append(f"{xn} {cn} {BLOCK_STATS[j]}: true value 0 but decrypted {dec[0][j]:.1e} above the counting threshold")
            distinct = len({tuple(r) for r in dec})
            if distinct != len(dec):
                problems.append(f"{xn} {cn}: only {distinct} distinct results in 20 decryptions (flooding noise not applied?)")
            spread[(xn, cn)] = float(np.max(dec.std(axis=0)))
            log(f"  {xn:8s} {cn}: 20 decryptions all distinct {distinct == len(dec)}; largest standard deviation (blinded domain) {spread[(xn, cn)]:.2e}")
    log(f"  largest relative error after unblinding {rel_max:.2e} (limit 1e-6)")
    for k, v in sizes.items():
        log(f"  {k}: {v}")
    log(f"  ring dimension {he.ring_dim}, log2 modulus {math.log2(float(he.cc.GetModulus())):.1f}")

    ok = not problems
    log("\n== Checks: " + ("all passed ==" if ok else "failed ==\n  " + "\n  ".join(problems)))
    if ok:
        cfg = {"frozen_on": datetime.date.today().isoformat(), "mult_depth": DEPTH, "scale_bits": SCALE_BITS,
               "enc_scale": ENC_SCALE, "flood_noise_log2": frozen, "statistical_security": STAT_SEC,
               "decryption_noise_mode": "NOISE_FLOODING_DECRYPT", "openfhe": openfhe.__version__ if hasattr(openfhe, "__version__") else "1.5.1",
               "ring_dim": he.ring_dim, "actual_log2_scale_packed": sizes["packed ciphertext log2 scaling factor"],
               "worst_case": {"c_q": n_q, "patient_slices": n_p, "blind_a_max": blind.A_RANGE[1], "count_a_max": blind_count.A_MAX,
                              "margin_bits": MARGIN_BITS},
               "estimates": {f"{a}/{b}": round(v, 3) for (a, b), v in est.items()},
               "source": "src/evifl/tools/flood_calib.py"}
        HE_PARAMS_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"frozen: {HE_PARAMS_FILE}")
    (OUT / "flood_calib.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

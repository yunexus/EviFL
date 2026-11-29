"""Blinded decryption with checks against misreported decryptions.

The auditor holds no secret key, so the scoring result (a ciphertext) must be decrypted by the hospital, which might
misreport the decrypted values to raise its own quality score.
  blinding: the hospital sees a*value + r (a and r random and known only to the auditor), so it does not know which
            report would be favourable;
  traps / replicas: ciphertexts whose answers the auditor knows are mixed in; the hospital cannot tell them apart, and
            any change is detected.

Blinding (fresh random numbers for every ciphertext)
  y = a (x) ct + Enc(r)
  a: random integer in [10, 1000], applied by a double-and-add chain of additions (no multiplicative depth is left in
     the packed ciphertext)
  r: an independent random number (+-R_MAG) in each of the first N_COVER slots, 0 elsewhere
  The statistics in one ciphertext share a but have independent r: even knowing the true values v_j, each equation
  a*v_j + r_j = decrypted_j has its own unknown r_j, so a and r cannot be solved for. Different ciphertexts never share
  a or r. (Only the hospital-level aggregate is blinded and decrypted, never single slices, so after unblinding the
  auditor obtains only aggregate values.)

Traps: the auditor generates fake slices, encrypts them with the hospital's public key and runs the same scoring
  circuit (he_block_packed) to obtain trap templates; their correct values come from the plaintext circuit
  (plain_circuit.py). The same circuit gives traps the same level, scaling factor and other metadata as real results,
  so the hospital cannot distinguish them by metadata. Templates can be reused because every use is blinded with new
  a and r. Slots 4 and 5 (modality differences) of a template are 0 or non-zero by construction, so templates also
  serve as traps of blind_count.

Check and unblinding
  trap: |decrypted - (a*correct + r)| <= tolerance (relative TRAP_REL*|a*correct| + absolute TRAP_ABS); any violation
        means the hospital cheated
  real result: value = (decrypted - r) / a (the slots hold values multiplied by PACK_SCALE; verify_and_unblind
        converts them back to the original units)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from he import blind_count as bc
from he.circuit import BLOCK_STATS, SIZE, he_block_packed, pack_scale_vector
from he.plain_circuit import plain_block_stats

A_RANGE = (10, 1000)
R_MAG = 1e4
N_COVER = 64
TRAP_REL, TRAP_ABS = 1e-4, 1e-2
N_STATS = len(BLOCK_STATS)


# ---------------------------------------------------------------- trap templates
@dataclass
class TrapBase:
    ct: object                 # packed ciphertext output by the scoring circuit (same level as real results)
    truth: np.ndarray          # correct values of slots 0..5 (plaintext circuit x PACK_SCALE, i.e. the values in the ciphertext slots)
    n_blocks: int = 1


def fake_slice(rng: np.random.Generator, missing=(False, False)) -> np.ndarray:
    """Random fake slice (128x128x3 in [0,1]): smooth random brightness field + some detail; missing selects whether pre/post copy FLAIR."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    x = np.zeros((SIZE, SIZE, 3))
    for c in range(3):
        f = sum(rng.uniform(0, 0.3) * np.sin(2 * np.pi * (rng.uniform(0.5, 4) * xx + rng.uniform(0.5, 4) * yy) + rng.uniform(0, 6))
                for _ in range(3))
        x[..., c] = np.clip(0.3 + f + rng.normal(0, 0.03, (SIZE, SIZE)), 0, 1)
    if missing[0]:
        x[..., 0] = x[..., 1]
    if missing[1]:
        x[..., 2] = x[..., 1]
    return x


def make_trap_pool(he, n: int, seed: int = 0) -> list[TrapBase]:
    """Generate n trap templates, each the result of a fake slice through the complete scoring circuit; the missing-modality pattern cycles through the four combinations."""
    rng = np.random.default_rng(seed)
    pats = [(False, False), (False, True), (True, True), (True, False)]
    pool = []
    for i in range(n):
        x = fake_slice(rng, pats[i % 4])
        truth = plain_block_stats(x)
        ct = he_block_packed(he, he.encrypt_slice(x * 1.0))
        pool.append(TrapBase(ct, np.array([truth[k] for k in BLOCK_STATS]) * pack_scale_vector()))
    return pool


# ---------------------------------------------------------------- blinding
@dataclass
class BlindItem:
    kind: str                  # "real" or "trap"
    a: int
    r: np.ndarray              # r of slots 0..N_COVER-1
    truth: np.ndarray | None = None   # correct values of a trap (slots 0..5)
    tag: object = None         # label of a real result (e.g. hospital name)


def blind(he, ct, rng: random.Random):
    """y = a (x) ct + Enc(r): returns (blinded ciphertext, a, r). New a and r at every call."""
    a = rng.randint(*A_RANGE)
    r = np.array([rng.uniform(-R_MAG, R_MAG) for _ in range(N_COVER)])
    v = [0.0] * (he.ring_dim // 2)
    v[:N_COVER] = r.tolist()
    y = he.cc.EvalAdd(bc.int_mult(he.cc, ct, a), he.cc.Encrypt(he.keys.publicKey, he.cc.MakeCKKSPackedPlaintext(v)))
    return y, a, r


def prepare(he, reals: list, pool: list[TrapBase], n_traps: int, rng: random.Random):
    """Auditor: blind the real results and randomly drawn traps and shuffle them. Returns (ciphertexts for the hospital to decrypt, matching BlindItem list)."""
    items = []
    for tag, ct in reals:
        y, a, r = blind(he, ct, rng)
        items.append((y, BlindItem("real", a, r, None, tag)))
    for tb in rng.sample(pool, n_traps) if n_traps <= len(pool) else [rng.choice(pool) for _ in range(n_traps)]:
        y, a, r = blind(he, tb.ct, rng)
        items.append((y, BlindItem("trap", a, r, tb.truth)))
    rng.shuffle(items)
    return [c for c, _ in items], [m for _, m in items]


def hospital_decrypt(he, cts, cheat=None, n_slots: int = N_STATS):
    """Hospital: decrypt every ciphertext and return slots 0..n_slots-1 (6 for the quality aggregate; 10 for the label aggregate, including slots 6..9). cheat(list) simulates misreporting."""
    out = []
    for ct in cts:
        pt = he.cc.Decrypt(ct, he.keys.secretKey)
        pt.SetLength(n_slots)
        out.append(np.array(pt.GetRealPackedValue()))
    return cheat(out) if cheat else out


def verify_and_unblind(values: list, items: list[BlindItem]):
    """Auditor: check the traps first and unblind the real results only if all pass. Returns (all traps passed, {label: true values of slots 0..5})."""
    for v, it in zip(values, items):
        if it.kind == "trap":
            exp = it.a * it.truth + it.r[:N_STATS]
            tol = TRAP_REL * np.abs(it.a * it.truth) + TRAP_ABS
            if np.any(np.abs(v - exp) > tol):
                return False, {}
    sc = pack_scale_vector()
    return True, {it.tag: (v - it.r[:N_STATS]) / it.a / sc for v, it in zip(values, items) if it.kind == "real"}


# ---------------------------------------------------------------- identical replicas (quality assessment)
# Problem of fake-slice traps here: the real result aggregates c_q slices, a trap is one fake slice, so a*value differs by a factor c_q, which r (+-R_MAG) cannot hide;
# knowing the true statistics of its data, a hospital recognised the real result by its magnitude with probability 0.43-0.67 (instead of 0.2 for m = 4).
# Therefore the same aggregate ciphertext is blinded 1 + m times with independent (a_l, r_l), shuffled and decrypted by the hospital; after unblinding all replicas must agree.
# All replicas encrypt the same value with the same distribution, so the hospital cannot tell them apart; changing the result requires changing every replica according to its own a_l,
# which is hidden by r_l, so changing only some replicas is always detected. Fake-slice traps are kept for the key check at registration (he/keys.py, known-answer test).
def prepare_copies(he, ct, n_extra: int, rng: random.Random, tag="real"):
    """Auditor: 1 + n_extra independently blinded replicas of the aggregate ciphertext ct, shuffled. Returns (ciphertexts for the hospital to decrypt, BlindItem list)."""
    items = []
    for _ in range(1 + n_extra):
        y, a, r = blind(he, ct, rng)
        items.append((y, BlindItem("copy", a, r, None, tag)))
    rng.shuffle(items)
    return [c for c, _ in items], [m for _, m in items]


def verify_copies(values: list, items: list[BlindItem], scale=None):
    """Auditor: passes only if all replicas agree pairwise after unblinding. Returns (passed, {label: true values of slots 0..5 (original units, mean over replicas)}).
    Same tolerance as the fake-slice traps (TRAP_REL*|a*value| + TRAP_ABS on the blinded values), converted to the unblinded values and added."""
    us = [(v - it.r[:len(v)]) / it.a for v, it in zip(values, items)]
    tols = [(TRAP_REL * np.abs(it.a * u) + TRAP_ABS) / it.a for u, it in zip(us, items)]
    for u, t in zip(us[1:], tols[1:]):
        if np.any(np.abs(u - us[0]) > t + tols[0]):
            return False, {}
    return True, {items[0].tag: np.mean(us, axis=0) / (pack_scale_vector() if scale is None else scale)}


def same_metadata(ct1, ct2) -> bool:
    """Whether two ciphertexts have the same level and scaling metadata (traps must match real results, otherwise the hospital could tell them apart)."""
    keys = ("GetLevel", "GetNoiseScaleDeg", "GetScalingFactor")
    return all(getattr(ct1, k)() == getattr(ct2, k)() for k in keys if hasattr(ct1, k))

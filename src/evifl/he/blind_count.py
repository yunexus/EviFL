"""Blinded counting for modality completeness: the auditor learns only how many channel differences d of the drawn
patients are 0 (a hospital-level value), not the situation of each patient.

Modality completeness requires the test "d == 0", a comparison that cannot be done homomorphically, so it is decided
after decryption. Decrypting per patient directly would show the auditor which patient lacks which sequence and how
large the channel differences are.

Flow
  1 the d ciphertexts of every drawn patient (packed: d_pre in slot 4, d_post in slot 5) are blinded: multiplied by a
    random positive integer a (addition chain, no multiplicative depth) so that 0 stays 0 and non-zero magnitudes are
    hidden, and re-randomised by adding a fresh encryption of a random vector with large random numbers in slots 0..3
    (hiding brightness, contrast, ... in the same ciphertext) and 0 in slots 4 and 5; then shuffled
  2 traps are mixed in (fake slices through the same scoring circuit, see he/blind.py, blinded in the same way), and the
    result is shuffled again and decrypted by the hospital
  3 the hospital returns only slots 4 and 5
  4 the auditor checks the traps: a misreport (e.g. reporting a zero as non-zero to hide a missing sequence) is detected
    once it hits a trap; only if all traps are correct are the zeros among the real results counted
Threat model: with the data kept at the hospital, step 1 is done by the auditor itself (csp_blind_shuffle keeps its
historical name), so the auditor learns whether each drawn (pseudonymised) patient lacks a contrast-enhanced sequence
(acquisition metadata, no image content); the hospital-level completeness is unchanged. Only the drawn slices are used
(audit/full_audit.py).
Re-examination: in a few complete patients the contrast channels of some border slices equal FLAIR (d = 0), so a
patient drawn only with such slices would be misjudged; when a patient is judged to lack a sequence, the auditor draws
a few more slices of this patient from the batch of the round and decides again on the sum
(tpa_blind_mix_tracked records the positions).
Threshold (slots hold d multiplied by PACK_SCALE = 1e-4 at packing): decrypted value < D_EPS_BLIND = 1e-3 counts as 0.
  Measured: a missing channel times a = 1000 decrypts to about 1e-8. Complete channels summed over several slices of a
  patient are usually large, but about 275 border slices have d < 10 (10 have d = 0); patients drawn only with such
  slices are caught by the re-examination (without it about 2% of the audits misjudge at least one patient; with it,
  0 in 8000 simulations). d is scaled down by 1e4 at packing so that "sum over all slices of a patient x a" stays below
  the numeric limit of the ciphertext (about 2e6), see PACK_SCALE in he/circuit.py.
"""
from __future__ import annotations

import random

A_MAX = 1000
MASK_R = 1e6
D_EPS_BLIND = 1e-3
D_SLOTS = (4, 5)          # slots of d_pre and d_post in the packed ciphertext (order of he_quality.BLOCK_STATS)
N_HIDE = 4                # slots 0..3 are covered with random numbers


def int_mult(cc, ct, a: int):
    """Multiply a ciphertext by a positive integer a with binary double-and-add (additions only, no multiplicative depth)."""
    acc, base = None, ct
    while a:
        if a & 1:
            acc = base if acc is None else cc.EvalAdd(acc, base)
        base = cc.EvalAdd(base, base)
        a >>= 1
    return acc


def _random_cover(he, rng, d_values=(0.0, 0.0)):
    """Random numbers within +-MASK_R in slots 0..3, the given values in slots 4 and 5, 0 elsewhere -> encrypt."""
    v = [0.0] * (he.ring_dim // 2)
    for j in range(N_HIDE):
        v[j] = rng.uniform(-MASK_R, MASK_R)
    v[D_SLOTS[0]], v[D_SLOTS[1]] = d_values
    return he.cc.Encrypt(he.keys.publicKey, he.cc.MakeCKKSPackedPlaintext(v))


def csp_blind_shuffle(he, cts, rng: random.Random, a_max: int = A_MAX):
    """Blind and shuffle (done by the auditor): every ciphertext is multiplied by a random positive integer and re-randomised with a fresh random covering ciphertext, then the order is shuffled."""
    out = [he.cc.EvalAdd(int_mult(he.cc, ct, rng.randint(1, a_max)), _random_cover(he, rng)) for ct in cts]
    rng.shuffle(out)
    return out


def tpa_mix_traps(he, cts, n_traps: int, rng: random.Random, pool, a_max: int = A_MAX):
    """Auditor: mix in n_traps traps and shuffle. Returns (mixed ciphertexts, {position: (is zero, is zero) of the trap}).

    Traps are trap templates of he/blind.py (fake slices through the complete scoring circuit; slots 4 and 5 are 0 or
    non-zero by construction) and are processed exactly like the real ciphertexts (multiplication by a random positive
    integer + random covering), so they have the same level, scaling factor and other metadata, and the hospital cannot
    distinguish them by metadata.
    """
    items = [("real", ct, None) for ct in cts]
    for _ in range(n_traps):
        tb = rng.choice(pool)
        z = tuple(bool(tb.truth[j] == 0) for j in D_SLOTS)
        y = he.cc.EvalAdd(int_mult(he.cc, tb.ct, rng.randint(1, a_max)), _random_cover(he, rng))
        items.append(("trap", y, z))
    rng.shuffle(items)
    traps = {i: z for i, (kind, _, z) in enumerate(items) if kind == "trap"}
    return [ct for _, ct, _ in items], traps


def hospital_decrypt(he, cts, cheat=None):
    """Hospital: decrypt every ciphertext and return only slots 4 and 5. cheat(values) simulates misreporting."""
    vals = []
    for ct in cts:
        pt = he.cc.Decrypt(ct, he.keys.secretKey)
        pt.SetLength(max(D_SLOTS) + 1)
        v = pt.GetRealPackedValue()
        vals.append((v[D_SLOTS[0]], v[D_SLOTS[1]]))
    return cheat(vals) if cheat else vals


def tpa_check_and_count(values, traps: dict, eps: float = D_EPS_BLIND):
    """Auditor: check the traps first; only if all are correct, count the zeros among the real results. Returns (all traps correct, number of zeros, number of real ciphertexts)."""
    for i, z in traps.items():
        if tuple(abs(x) < eps for x in values[i]) != z:
            return False, None, len(values) - len(traps)
    zeros = sum(abs(x) < eps for i, pair in enumerate(values) if i not in traps for x in pair)
    return True, zeros, len(values) - len(traps)


def tpa_blind_mix_tracked(he, cts, n_traps: int, rng: random.Random, pool, a_max: int = A_MAX):
    """Blinding (random positive integer + random covering) and trap mixing, both done by the auditor, remembering the shuffled position of every real ciphertext.
    Returns (mixed ciphertexts, {position: true values of the trap}, {position: index of the real ciphertext in cts}).
    The positions are needed for the re-examination (audit/full_audit.py): a patient judged to lack a sequence gets additional slices and is judged again.
    The hospital sees exactly what it would see with csp_blind_shuffle + tpa_mix_traps (same blinding, traps and shuffling)."""
    items = [("real", he.cc.EvalAdd(int_mult(he.cc, ct, rng.randint(1, a_max)), _random_cover(he, rng)), j)
             for j, ct in enumerate(cts)]
    for _ in range(n_traps):
        tb = rng.choice(pool)
        z = tuple(bool(tb.truth[j] == 0) for j in D_SLOTS)
        items.append(("trap", he.cc.EvalAdd(int_mult(he.cc, tb.ct, rng.randint(1, a_max)), _random_cover(he, rng)), z))
    rng.shuffle(items)
    traps = {i: v for i, (kind, _, v) in enumerate(items) if kind == "trap"}
    real_pos = {i: v for i, (kind, _, v) in enumerate(items) if kind == "real"}
    return [ct for _, ct, _ in items], traps, real_pos


def tpa_check_and_flags(values, traps: dict, real_pos: dict, eps: float = D_EPS_BLIND):
    """Check the traps first; only if all are correct, return (d_pre is 0, d_post is 0) of every real ciphertext (in the order of cts). Returns (all traps correct, list or None)."""
    for i, z in traps.items():
        if tuple(abs(x) < eps for x in values[i]) != z:
            return False, None
    flags = [None] * len(real_pos)
    for i, j in real_pos.items():
        flags[j] = tuple(abs(x) < eps for x in values[i])
    return True, flags


def completeness_from_count(zeros: int, n_patients: int) -> float:
    """Hospital-level modality completeness = mean over patients of (1 + contrast sequences present) / 3 = (3P - number of zeros) / (3P)."""
    return (3 * n_patients - zeros) / (3 * n_patients)

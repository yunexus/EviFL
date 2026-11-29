"""Registration spot check: closes the gap "tags computed on slice A, ciphertext hash computed from slice B".

At registration both the PDP tags (raw slices) and the ciphertext hashes h_i (ciphertexts of the downsampled slices)
are computed by the hospital. A cheating hospital could tag a real slice A and derive h_i from another slice B: every
round's PDP would then check A and quality scoring would use B, and both would pass.
Spot check: after registration the auditor draws c_reg slices at random (the randomness is fixed only after the
hospital has submitted its dataset commitment); the hospital sends the raw data and seeds (not the seed key) of these
slices sealed to the replay node, which checks (1) the raw slices pass the PDP tags stored by the auditor and
(2) raw slice -> downsampling -> encryption with the seed -> hash equals the registered h_i, and outputs only
"passed / failed". If a fraction rho of the slices are inconsistent, the check is escaped with probability
(1 - rho)^c_reg. Uses check_ct_hashes of audit/replay.py and verify_plain_blocks of crypto/pdp.py, like the replay.
"""
from __future__ import annotations

import secrets
import time

import numpy as np

from audit.replay import DisputeData, PublicContext, check_ct_hashes
from crypto import commit, pdp


def sample_slices(n: int, c_reg: int, rng_seed: bytes | None = None) -> list:
    """The auditor draws c_reg slices after receiving the dataset commitment (reproducible when rng_seed is given, for tests and experiments)."""
    rng = np.random.default_rng(int.from_bytes(rng_seed or secrets.token_bytes(16), "big"))
    return sorted(int(i) for i in rng.choice(n, min(c_reg, n), replace=False))


def spot_check(site: str, indices: list, images: np.ndarray, seeds: dict, *, pp, pdp_pk, tags: dict, hashes: dict,
               he_pub: dict, enc_scale: float, pool=None, masks: np.ndarray | None = None) -> dict:
    """Runs inside the replay node. images (and masks) correspond one-to-one to indices. -> {"ok", "reason", "n", "seconds"}.
    PDP blocks = slice + label, so the hospital also hands in the labels of these slices; masks None means no labels at registration (all-zero labels)."""
    t0 = time.perf_counter()
    blocks = {i: commit.pdp_block(images[k], None if masks is None else masks[k], seeds[i]) for k, i in enumerate(indices)}
    if not pdp.verify_plain_blocks(pp, pdp_pk, site.encode(), blocks, tags, {i: 0 for i in indices}):
        return dict(ok=False, reason="raw slices or labels do not match the PDP tags", n=len(indices), seconds=time.perf_counter() - t0)
    data = DisputeData(site, 0, list(indices), images, masks, seeds)
    ctx = PublicContext(entry=None, global_state={}, hashes=hashes, he_pub=he_pub, scored=None, enc_scale=enc_scale,
                        label_channel=masks is not None)
    ok, n, bad = check_ct_hashes(data, ctx, pool)
    return dict(ok=ok, reason="passed" if ok else f"ciphertext hash of slice {bad} differs from the registered value", n=n, seconds=time.perf_counter() - t0)


def escape_probability(rho: float, c_reg: int) -> float:
    return (1 - rho) ** c_reg

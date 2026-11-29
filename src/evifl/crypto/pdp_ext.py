"""Training-aware extensions of PDP (crypto/pdp.py itself is unchanged).

  binding of the global model and the data version: they are hashed together with the batch root of the round into
      the binding root bound_root, used as commit_root of pdp.Challenge. The challenge randomness and gamma of pdp.py
      are derived from commit_root, so a proof is bound to (batch, global model, data version): with another round,
      another global model or another data version, an old proof fails. The auditor recomputes bound_root from the
      three known items itself and does not trust a value supplied by the hospital.
  data version root: the root of the versioned dataset commitment R_k^v (commit.dataset_leaf):
      leaf = H("DLEAF" || hospital || i || ver_i || h_i || H(label_i)), h_i the ciphertext hash of slice i (the same
      value as used for quality scoring). The PDP tags are computed on (fid, i, ver_i) (pdp.block_id_point), so when a
      hospital adds, removes or replaces slices the version is incremented and the tags are recomputed; old tags fail
      under the new version. The same version root appears in the PDP challenge and in the quality credential, so
      "holding A but having B scored" is impossible within one version (inconsistencies already present at
      registration are caught by the registration spot check, audit/enroll_check.py).
  publicly verifiable challenge randomness: nonce = H(sigma), sigma the auditor's BLS signature on (hospital, round,
      binding root) (in G1, public key in G2). BLS signatures are deterministic and unique and serve as a verifiable
      random function (VRF): the hospital cannot compute the nonce before submitting its batch root, and afterwards
      anyone can verify sigma with the auditor's public key, i.e. that the auditor did not pick favourable positions.
  locating failures after a failed batch verification by bisection: about 2f*log2(K) batch verifications for f failing
      hospitals instead of verifying all hospitals one by one.
"""
from __future__ import annotations

import hashlib

import py_arkworks_bls12381 as bls

from crypto import commit, pdp

G1, G2, GT, Scalar = bls.G1Point, bls.G2Point, bls.GT, bls.Scalar
G2_GEN = G2()


def _h(*parts: bytes) -> bytes:
    m = hashlib.sha256()
    for p in parts:
        m.update(len(p).to_bytes(4, "big") + p)
    return m.digest()


# --------------------------------------------------------------------------- data version root
def version_root(client_id: str, versions: dict, ct_hashes: dict, mask_hashes: dict | None = None) -> bytes:
    """Data version root = root of the versioned dataset commitment R_k^v (see commit.dataset_leaf).
    Leaf H("DLEAF" || hospital || i || ver_i || h_i || H(label_i)); without mask_hashes the label hashes are empty (only for tests and timings without labels)."""
    return commit.commit_dataset(client_id, ct_hashes, mask_hashes, versions).root


# --------------------------------------------------------------------------- binding root
def bound_root(batch_root: bytes, model_hash: bytes, ver_root: bytes) -> bytes:
    return _h(b"BIND", batch_root, model_hash, ver_root)


# --------------------------------------------------------------------------- verifiable randomness
def vrf_message(client_id: str, round_id: int, broot: bytes) -> bytes:
    return _h(b"PDP-VRF", client_id.encode(), round_id.to_bytes(8, "big"), broot)


def vrf_sign(tpa_sk: int, client_id: str, round_id: int, broot: bytes) -> tuple[bytes, bytes]:
    """-> (nonce, compressed bytes of sigma)."""
    sig = pdp.hash_to_g1(vrf_message(client_id, round_id, broot), b"VRF") * Scalar(tpa_sk)
    sb = bytes(sig.to_compressed_bytes())
    return hashlib.sha256(b"PDP-NONCE" + sb).digest()[:16], sb


def vrf_verify(tpa_pk, client_id: str, round_id: int, broot: bytes, nonce: bytes, sig_bytes: bytes) -> bool:
    """Verifiable by anyone: e(sigma, g2) = e(H(m), pk_auditor) and nonce = H(sigma)."""
    try:
        sig = pdp.g1_from_bytes(sig_bytes)          # with subgroup check
    except Exception:
        return False
    if hashlib.sha256(b"PDP-NONCE" + sig_bytes).digest()[:16] != nonce:
        return False
    hm = pdp.hash_to_g1(vrf_message(client_id, round_id, broot), b"VRF")
    return GT.pairing(sig, G2_GEN) == GT.pairing(hm, tpa_pk)


def make_challenge(round_id: int, client_id: str, batch_indices, batch_root: bytes, c: int, *,
                   model_hash: bytes, ver_root: bytes, tpa_sk: int) -> tuple[pdp.Challenge, bytes]:
    """Training-aware challenge: binding root + verifiable nonce. -> (challenge, sigma bytes)."""
    broot = bound_root(batch_root, model_hash, ver_root)
    nonce, sig = vrf_sign(tpa_sk, client_id, round_id, broot)
    return pdp.make_challenge(round_id, client_id, batch_indices, broot, c, nonce=nonce), sig


def check_challenge(chal: pdp.Challenge, batch_indices, batch_root: bytes, c: int, *, model_hash: bytes, ver_root: bytes,
                    tpa_pk, sig_bytes: bytes) -> bool:
    """Third-party verification of a challenge: the binding root is recomputed from the three known items, the nonce comes from the auditor's unique signature, and the drawn blocks and coefficients follow deterministically from them."""
    broot = bound_root(batch_root, model_hash, ver_root)
    if chal.commit_root != broot or not vrf_verify(tpa_pk, chal.client_id, chal.round_id, broot, chal.nonce, sig_bytes):
        return False
    return pdp.make_challenge(chal.round_id, chal.client_id, batch_indices, broot, c, nonce=chal.nonce) == chal


# --------------------------------------------------------------------------- locating failures by bisection
def find_failed_bisect(pp: pdp.PublicParams, jobs: list, counter: list | None = None) -> list:
    """After a failed batch verification, split in halves and batch-verify recursively; returns the indices of the failing hospitals. counter (optional) counts the calls of batch_verify."""
    def rec(ids):
        if counter is not None:
            counter[0] += 1
        if pdp.batch_verify(pp, [jobs[k] for k in ids]):
            return []
        if len(ids) == 1:
            return list(ids)
        mid = len(ids) // 2
        return rec(ids[:mid]) + rec(ids[mid:])
    return rec(list(range(len(jobs))))

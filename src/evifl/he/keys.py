"""Key ownership: the CKKS secret key stays with the hospital; when the auditor registers a hospital's public and
evaluation keys, it checks that they belong to this hospital and work.

Quality scoring is computed by the auditor on ciphertexts with the hospital's public and evaluation keys and finally
decrypted by the hospital. Three questions:
  1 who holds the secret key? Only the hospital. The auditor receives a PublicHE (he/circuit.py) without secret key; it
    can encrypt and evaluate but not decrypt.
  2 is this CKKS public key the hospital's? The hospital BLS-signs the key fingerprint with its PDP secret key and the
    auditor verifies with the registered PDP public key. This binds the CKKS key to the hospital's identity; a key
    submitted by an impostor fails. The fingerprint is also written into the credential (he_key_fp in
    crypto/credential.py), so the server can check that the audit used the registered key.
  3 do the evaluation keys match the public key, and does the hospital hold the matching secret key? A key check at
    registration: the auditor encrypts a fake slice with the hospital's public key, runs the complete scoring circuit
    with the submitted evaluation keys (all multiplication, summation and rotation keys), blinds the result and asks
    the hospital to decrypt it; the auditor checks the result (a trap, see he/blind.py). With fake evaluation keys or
    without the matching secret key the result does not match, and registration is refused.

BLS signature (same construction as the credentials, hash_to_g1 of crypto/pdp):
    sign:   sig = sk_PDP * H("HEKEY" || hospital || fingerprint)
    verify: e(sig, g2) == e(H(...), pk_PDP)
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from crypto import pdp
from he import blind

_TAG = b"HEKEY"   # domain separation: differs from the hash points of PDP blocks and credential signatures


@dataclass(frozen=True)
class KeyRegistration:
    """Key registration message from the hospital to the auditor."""
    client_id: str
    he_key_fp: str          # fingerprint of the CKKS keys (he.circuit.key_fingerprint)
    sig: bytes              # BLS signature of the hospital's PDP secret key on (hospital, fingerprint), 48 bytes


def _point(client_id: str, fp: str):
    return pdp.hash_to_g1(client_id.encode() + b"|" + fp.encode(), _TAG)


def sign_registration(pdp_sk: int, client_id: str, fp: str) -> KeyRegistration:
    """Hospital: sign its CKKS key fingerprint with the PDP secret key."""
    return KeyRegistration(client_id, fp, (_point(client_id, fp) * pdp.Scalar(pdp_sk)).to_compressed_bytes())


def verify_registration(pdp_pk, reg: KeyRegistration, pub) -> tuple[bool, str]:
    """Auditor: (1) the fingerprint of the submitted PublicHE matches the registration message; (2) the signature verifies with the hospital's PDP public key."""
    if pub.fingerprint != reg.he_key_fp:
        return False, "public key does not match the registered fingerprint"
    try:
        sig = pdp.g1_from_bytes(reg.sig)
    except Exception:
        return False, "malformed signature"
    if pdp.GT.pairing(sig, pdp.G2_GEN) != pdp.GT.pairing(_point(reg.client_id, reg.he_key_fp), pdp_pk):
        return False, "bad signature"
    return True, "ok"


def key_check(pub, hospital_decrypt, seed: int = 0) -> bool:
    """Auditor: run the complete scoring circuit on a fake slice (public and evaluation keys only), blind it, have the hospital decrypt it and check the result.

    pub: the PublicHE submitted by the hospital; hospital_decrypt(list of ciphertexts) -> list of decrypted values (slots 0..5), executed by the hospital.
    Returns True if the hospital holds the secret key matching the public key and the evaluation keys are correct.
    """
    rng = random.Random(seed)
    pool = blind.make_trap_pool(pub, 1, seed=rng.randrange(1 << 30))
    cts, items = blind.prepare(pub, [], pool, 1, rng)
    try:
        values = hospital_decrypt(cts)
    except Exception:            # OpenFHE may raise when decrypting with a non-matching secret key; this also counts as a failure
        return False
    ok, _ = blind.verify_and_unblind(values, items)
    return ok

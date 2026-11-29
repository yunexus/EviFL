"""Signed audit credentials: the auditor signs the audit result; the federated server verifies the signature and then
decides whether to admit the hospital and with which weight.

Why: a quality score reported by the hospital itself could be misreported. A credential issued by the auditor cannot
be altered: changing one character invalidates the signature and the server rejects it.

BLS signatures on BLS12-381 (signature in G1, public key in G2, hash_to_g1 of pdp):
    sign:   sig = sk * H(content)
    verify: e(sig, g2) == e(H(content), pk)
The credential binds: auditor, hospital, round, Merkle root of the training batch of the round, integrity result,
quality score / grade, validity (last valid round), and the fingerprint of the hospital's CKKS key used in this audit
(key ownership, see he/keys.py; empty in simplified protocols without homomorphic scoring).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from . import pdp

_TAG = b"CRED"   # domain separation: the hash points of credentials differ from the block hash points of PDP


@dataclass(frozen=True)
class Credential:
    tpa_id: str
    client_id: str
    round_id: int
    commit_root: str            # hexadecimal Merkle root of the training batch
    integrity_ok: bool          # PDP verification result
    quality_score: float | None # None if the hospital was not scored in this round (adaptive auditing skips some rounds)
    quality_grade: str          # e.g. "A" / "B" / "C"; "-" if not scored
    valid_until_round: int
    he_key_fp: str = ""         # fingerprint of the hospital's CKKS key (signature and key check verified by the auditor at registration)

    def __post_init__(self):
        # the quality score is rounded to 6 decimals on creation, so the signed value and the value read by the server are identical;
        # otherwise digits beyond the 6th could be changed without invalidating the signature
        if self.quality_score is not None:
            object.__setattr__(self, "quality_score", round(float(self.quality_score), 6))

    def payload(self) -> bytes:
        """Canonical signed byte string: JSON with sorted keys and no spaces; quality score with 6 decimals, so all parties encode it identically."""
        d = asdict(self)
        if d["quality_score"] is not None:
            d["quality_score"] = round(float(d["quality_score"]), 6)
        return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class SignedCredential:
    cred: Credential
    sig: bytes                  # compressed G1 point, 48 bytes


def tpa_keygen() -> pdp.KeyPair:
    """Signing key pair of the auditor (same kind of BLS key as for PDP)."""
    return pdp.keygen()


def issue(sk: int, cred: Credential) -> SignedCredential:
    """Auditor issues a credential: sig = sk * H(content)."""
    sig = pdp.hash_to_g1(cred.payload(), _TAG) * pdp.Scalar(sk)
    return SignedCredential(cred, sig.to_compressed_bytes())


def check_signature(pk, sc: SignedCredential) -> bool:
    """Verify the signature: e(sig, g2) == e(H(content), pk)."""
    try:
        sig = pdp.g1_from_bytes(sc.sig)          # reject points outside the G1 subgroup
    except Exception:
        return False
    h = pdp.hash_to_g1(sc.cred.payload(), _TAG)
    return pdp.GT.pairing(sig, pdp.G2_GEN) == pdp.GT.pairing(h, pk)


def verify_credential(pk, sc: SignedCredential, client_id: str, current_round: int,
                      committed_root: bytes, expected_key_fp: str | None = None) -> tuple[bool, str]:
    """Admission check at the server; returns (admitted, reason).

    Checks in order: valid signature, credential issued to this hospital, (if expected_key_fp is given) the audit used
    the registered CKKS key, within the validity period, the audited batch is the batch the hospital committed to train
    on, integrity audit passed.
    """
    c = sc.cred
    if not check_signature(pk, sc):
        return False, "bad signature"
    if c.client_id != client_id:
        return False, "credential issued to another client"
    if expected_key_fp is not None and c.he_key_fp != expected_key_fp:
        return False, "audited with an unregistered HE key"
    if not (c.round_id <= current_round <= c.valid_until_round):
        return False, "credential expired or not yet valid"
    if c.commit_root != committed_root.hex():
        return False, "audited batch differs from the committed training batch"
    if not c.integrity_ok:
        return False, "integrity audit failed"
    return True, "ok"

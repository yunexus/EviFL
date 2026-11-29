"""Messages exchanged between the parties (passed by function calls within one process; replacing the transport is all that is needed to split the parties into processes).

  hospital -> auditor      Enrollment       registration package (keys, dataset commitment R, PDP tags, see audit/full_audit.py)
  hospital -> auditor      Commitment       training batch of the round (slice indices and their ciphertext hashes h_i) and Merkle root
  auditor  -> hospital     pdp.Challenge    PDP challenge (which slices, coefficients)
  hospital -> auditor      pdp.Proof        PDP proof (generated from the hospital's local raw slices, without the tag part)
  hospital -> auditor      CiphertextReply  ciphertexts regenerated on demand + membership paths in R (only slices missing from the score cache)
  auditor  -> hospital     DecryptRequest   blinded ciphertexts with traps / replicas (quality aggregate or modality count)
  hospital -> auditor      DecryptResponse  decrypted values (only the needed slots)
  auditor  -> hospital/server  SignedCredential  signed credential (crypto/credential.py)
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Commitment:
    client_id: str
    round_id: int
    root: bytes                 # Merkle root of the training batch
    indices: tuple              # slice indices of this round's training batch
    hashes: tuple = ()          # ciphertext hashes h_i of the indices


@dataclass
class DecryptRequest:
    client_id: str
    round_id: int
    purpose: str                # "quality" (quality aggregate) or "modality" (modality count)
    ciphertexts: list = field(repr=False)


@dataclass
class DecryptResponse:
    values: list = field(repr=False)


@dataclass
class AuditTrace:
    """Record of one audit: duration of every step (seconds) and key intermediate results, for the cost experiments and self-checks."""
    client_id: str
    round_id: int
    times: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

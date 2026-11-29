"""Cryptographic part of the simulated trusted execution environment (audit/tee_sim.py): attestation report, encrypted transfer, signed verdict."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from audit import tee_sim  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey  # noqa: E402
from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: E402


@pytest.fixture()
def tee():
    vendor, kex, sig = Ed25519PrivateKey.generate(), X25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    q = tee_sim.Quote(tee_sim.code_hash(), tee_sim._pub(kex), tee_sim._pub(sig), b"")
    q = tee_sim.Quote(q.code_hash, q.kex_pub, q.sig_pub, vendor.sign(q.body()))
    return vendor, kex, sig, q


def test_quote_checks_vendor_and_code(tee):
    vendor, kex, sig, q = tee
    vpub = vendor.public_key().public_bytes(*tee_sim.RAW)
    assert tee_sim.verify_quote(q, vpub, tee_sim.code_hash())
    assert not tee_sim.verify_quote(q, vpub, "0" * 64)                                           # the program being run is not the public replay program
    other = Ed25519PrivateKey.generate().public_key().public_bytes(*tee_sim.RAW)
    assert not tee_sim.verify_quote(q, other, tee_sim.code_hash())                                # not signed by the vendor
    fake = tee_sim.Quote(q.code_hash, tee_sim._pub(X25519PrivateKey.generate()), q.sig_pub, q.vendor_sig)
    assert not tee_sim.verify_quote(fake, vpub, tee_sim.code_hash())                             # key-agreement public key replaced


def test_sealed_payload_only_opens_inside_tee(tee):
    _, kex, _, q = tee
    sealed = tee_sim.seal_for_tee(q, {"x": 1})
    key = tee_sim._kdf(kex.exchange(X25519PublicKey.from_public_bytes(sealed[:32])))
    import pickle
    assert tee_sim.open_sealed(key, sealed, q.code_hash) == {"x": 1}
    wrong = tee_sim._kdf(X25519PrivateKey.generate().exchange(X25519PublicKey.from_public_bytes(sealed[:32])))
    with pytest.raises(Exception):
        tee_sim.open_sealed(wrong, sealed, q.code_hash)


def test_verdict_signature(tee):
    _, _, sig, q = tee
    js = b'{"consistent": false}'
    s = sig.sign(b"VERDICT|" + js)
    assert tee_sim.verify_verdict(q, js, s)
    assert not tee_sim.verify_verdict(q, b'{"consistent": true}', s)


def test_code_hash_covers_replay_program():
    names = {p.name for p in tee_sim.REPLAY_CODE}
    assert {"replay.py", "local_train.py", "model.py", "pdp.py"} <= names
    assert all(p.exists() for p in tee_sim.REPLAY_CODE)


def test_large_payload_is_chunked(tee, monkeypatch):
    """Disputed data larger than one chunk are encrypted chunk by chunk; deleted or swapped chunks cannot be opened."""
    vendor, kex, sig, q = tee
    monkeypatch.setattr(tee_sim, "CHUNK", 1000)
    payload = {"x": bytes(range(256)) * 20}
    sealed = tee_sim.seal_for_tee(q, payload)
    key = tee_sim._kdf(kex.exchange(X25519PublicKey.from_public_bytes(sealed[:32])))
    assert tee_sim.open_sealed(key, sealed, q.code_hash) == payload
    with pytest.raises(Exception):
        tee_sim.open_sealed(key, sealed[:-10], q.code_hash)

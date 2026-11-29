"""Tests of key ownership (P02) and noise-flooded decryption (P04) (he/keys.py, PublicHE / noise flooding of he/circuit.py).

Run: python -m pytest tests/test_keys.py -v (requires openfhe and config/he_params.json; building the CKKS contexts of two hospitals takes about 1 minute)
"""
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from crypto import credential, pdp  # noqa: E402
from he import blind, keys  # noqa: E402
from he.circuit import BLOCK_STATS, HEContext, deploy_params, he_block_packed, pack_scale_vector  # noqa: E402
from he.plain_circuit import plain_block_stats  # noqa: E402


@pytest.fixture(scope="module")
def he():
    return HEContext(**deploy_params())


@pytest.fixture(scope="module")
def he_other():
    """Another hospital (another set of CKKS keys)."""
    return HEContext(**deploy_params())


def test_public_view_cannot_decrypt(he):
    """The PublicHE given to the TPA contains no secret key."""
    pub = he.public()
    assert not hasattr(pub.keys, "secretKey")
    with pytest.raises(AttributeError):
        _ = pub.keys.secretKey


def test_public_view_can_score_and_hospital_decrypts_correctly(he):
    """The TPA performs encryption + scoring circuit with the public-key view only; the hospital's decryption matches the plaintext circuit."""
    pub = he.public()
    x = blind.fake_slice(np.random.default_rng(3))
    ct = he_block_packed(pub, pub.encrypt_slice(x))
    truth = np.array([plain_block_stats(x)[k] for k in BLOCK_STATS]) * pack_scale_vector()
    got = blind.hospital_decrypt(he, [ct])[0]
    assert np.all(np.isfinite(got))
    assert np.all(np.abs(got - truth) <= 1e-6 * np.abs(truth) + 1e-9)


def test_registration_signature(he, he_other):
    kp, kp_other = pdp.keygen(), pdp.keygen()
    pub = he.public()
    reg = keys.sign_registration(kp.sk, "DU", pub.fingerprint)
    assert keys.verify_registration(kp.pk, reg, pub) == (True, "ok")
    assert keys.verify_registration(kp_other.pk, reg, pub) == (False, "bad signature")          # the PDP public key of an impostor does not verify
    forged = keys.KeyRegistration("HT", reg.he_key_fp, reg.sig)                                   # another hospital's signature moved to one's own name
    assert keys.verify_registration(kp.pk, forged, pub)[0] is False
    assert keys.verify_registration(kp.pk, reg, he_other.public())[0] is False                  # the submitted public key does not match the signed fingerprint
    assert keys.verify_registration(kp.pk, keys.KeyRegistration("DU", reg.he_key_fp, b"\x00" * 48), pub)[0] is False


def test_key_check(he, he_other):
    pub = he.public()
    honest = lambda cts: blind.hospital_decrypt(he, cts)
    assert keys.key_check(pub, honest, seed=1)
    wrong_sk = lambda cts: blind.hospital_decrypt(he_other, cts)                                 # the hospital does not hold the secret key of this public key
    assert not keys.key_check(pub, wrong_sk, seed=2)
    lying = lambda cts: [v + 1.0 for v in blind.hospital_decrypt(he, cts)]                       # decrypted value altered
    assert not keys.key_check(pub, lying, seed=3)


def test_fingerprints_differ_between_hospitals(he, he_other):
    assert he.public().fingerprint != he_other.public().fingerprint
    assert he.public().fingerprint == he.public().fingerprint


def test_credential_binds_key_fingerprint(he, he_other):
    tpa = credential.tpa_keygen()
    root = b"\x01" * 32
    fp = he.public().fingerprint
    sc = credential.issue(tpa.sk, credential.Credential("TPA", "DU", 3, root.hex(), True, 0.9, "A", 3, fp))
    assert credential.verify_credential(tpa.pk, sc, "DU", 3, root, expected_key_fp=fp) == (True, "ok")
    assert credential.verify_credential(tpa.pk, sc, "DU", 3, root,
                                        expected_key_fp=he_other.public().fingerprint)[1] == "audited with an unregistered HE key"
    tampered = credential.SignedCredential(credential.Credential("TPA", "DU", 3, root.hex(), True, 0.9, "A", 3,
                                                                 he_other.public().fingerprint), sc.sig)
    assert credential.verify_credential(tpa.pk, tampered, "DU", 3, root)[1] == "bad signature"


def test_flooding_adds_fresh_noise_but_keeps_precision(he):
    """Noise flooding: every decryption of the same ciphertext gives a different result (fresh noise), but the relative error stays far below 1%."""
    pub = he.public()
    x = blind.fake_slice(np.random.default_rng(5))
    ct = he_block_packed(pub, pub.encrypt_slice(x))
    y, a, r = blind.blind(pub, ct, random.Random(0))
    dec = np.array([blind.hospital_decrypt(he, [y])[0] for _ in range(5)])
    assert np.all(np.isfinite(dec))
    assert len({tuple(v) for v in dec}) == 5
    truth = np.array([plain_block_stats(x)[k] for k in BLOCK_STATS]) * pack_scale_vector()
    un = (dec - r[:6]) / a
    assert np.all(np.abs(un - truth) <= 1e-6 * np.abs(truth) + 1e-9)

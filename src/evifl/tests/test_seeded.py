"""Deterministic encryption with a fixed seed (he/seeded.py).

  1 OpenFHE really uses the random-number engine of this project
  2 the same slice encrypted twice with the same seed: the ciphertexts of the 3 channels are byte-identical
  3 different seeds -> different ciphertexts; without a seed -> different every time (like randomized encryption)
  4 ciphertexts with a fixed seed decrypt correctly
  5 the public-key view (PublicHE held by the TPA / the trusted execution environment) encrypting with the same seed ->
    byte-identical to the hospital's encryption
  6 another process rebuilding the public key from the export package and encrypting with the same seed -> the same
    ciphertext hash as this process (the check of h_i during replay relies on this)
  7 identical results for different numbers of OpenMP threads (1 / 8 / all)
Run: python -m pytest tests/test_seeded.py -v (generating a key set takes about 30 s)
"""
import hashlib
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from audit.full_audit import pack_slice  # noqa: E402
from he import seeded  # noqa: E402
from he.circuit import SIZE, HEContext, deploy_params  # noqa: E402


@pytest.fixture(scope="module")
def he():
    return HEContext(**deploy_params())


@pytest.fixture(scope="module")
def x():
    return np.random.default_rng(0).random((SIZE, SIZE, 3))


def enc(h, x, seed):
    return pack_slice(h.encrypt_slice_seeded(x, seed))


def test_engine_in_use(he):
    assert seeded.engine_instances() > 0


def test_same_seed_same_bytes(he, x):
    s = seeded.slice_seed(b"K" * 32, "CS", 7)
    a, b = enc(he, x, s), enc(he, x, s)
    assert a == b and seeded.last_seeded_draws() > 0


def test_different_or_no_seed_differs(he, x):
    s1, s2 = seeded.slice_seed(b"K" * 32, "CS", 7), seeded.slice_seed(b"K" * 32, "CS", 8)
    assert enc(he, x, s1) != enc(he, x, s2)
    assert seeded.slice_seed(b"K" * 32, "CS", 7) != seeded.slice_seed(b"L" * 32, "CS", 7)
    assert pack_slice(he.encrypt_slice(x)) != pack_slice(he.encrypt_slice(x))


def test_seeded_ciphertext_decrypts(he, x):
    cts = he.encrypt_slice_seeded(x, seeded.slice_seed(b"K" * 32, "DU", 1))
    for ch, ct in enumerate(cts):
        pt = he.cc.Decrypt(ct, he.keys.secretKey)
        pt.SetLength(SIZE * SIZE)
        got = np.array(pt.GetRealPackedValue()) / he.enc_scale
        assert np.max(np.abs(got - x[..., ch].ravel())) < 1e-3


def test_public_view_gives_same_bytes(he, x):
    s = seeded.slice_seed(b"K" * 32, "HT", 3)
    assert enc(he.public(), x, s) == enc(he, x, s)


def test_other_process_same_hash(he, x, tmp_path):
    s = seeded.slice_seed(b"K" * 32, "FG", 11)
    mine = hashlib.sha256(enc(he, x, s)).hexdigest()
    f = tmp_path / "job.pkl"
    f.write_bytes(pickle.dumps({"bundle": he.export_public_bundle(), "enc_scale": he.enc_scale, "x": x, "seed": s}))
    code = (
        "import sys, pickle, hashlib; sys.path.insert(0, %r); import paths\n"
        "from audit.full_audit import pack_slice\n"
        "from he.circuit import PublicHE\n"
        "d = pickle.load(open(%r, 'rb'))\n"
        "pub = PublicHE.from_bundle(d['bundle'], d['enc_scale'])\n"
        "print(hashlib.sha256(pack_slice(pub.encrypt_slice_seeded(d['x'], d['seed']))).hexdigest())\n"
    ) % (os.path.join(os.path.dirname(__file__), ".."), str(f))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == mine


@pytest.mark.parametrize("threads", ["1", "8", ""])
def test_thread_count_does_not_matter(he, x, tmp_path, threads):
    """Start another process that generates the keys and encrypts with a different OMP_NUM_THREADS, and compare with two encryptions within one process (same keys within the process)."""
    code = (
        "import sys, hashlib; sys.path.insert(0, %r); import paths\n"
        "import numpy as np\n"
        "from audit.full_audit import pack_slice\n"
        "from he import seeded\n"
        "from he.circuit import SIZE, HEContext, deploy_params\n"
        "he = HEContext(**deploy_params()); pub = he.public()\n"
        "x = np.random.default_rng(0).random((SIZE, SIZE, 3)); s = seeded.slice_seed(b'K' * 32, 'CS', 7)\n"
        "a = hashlib.sha256(pack_slice(he.encrypt_slice_seeded(x, s))).hexdigest()\n"
        "b = hashlib.sha256(pack_slice(pub.encrypt_slice_seeded(x, s))).hexdigest()\n"
        "print(a == b)\n"
    ) % os.path.join(os.path.dirname(__file__), "..")
    env = dict(os.environ)
    if threads:
        env["OMP_NUM_THREADS"] = threads
    else:
        env.pop("OMP_NUM_THREADS", None)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "True"

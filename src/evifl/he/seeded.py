"""Deterministic encryption with fixed seeds: each slice is encrypted once at registration and only the ciphertext
hash is kept; later the identical ciphertext is regenerated on demand with the same seed.

OpenFHE allows replacing its built-in random engine (he/seeded_prng/seeded_prng.cpp, compiled into
libseeded_prng.so). install() switches OpenFHE to this engine before the process first uses OpenFHE randomness
(before key generation):
  normally: the engine of every thread is keyed with system randomness (std::random_device), as unpredictable as the
            built-in engine;
  with seeded(seed): all random numbers come from one ChaCha20 stream determined by seed, so the same plaintext +
            public key + seed give a byte-identical ciphertext.
OpenFHE samples sequentially in the calling thread during encryption, so the order is fixed (tests/test_seeded.py).

Seeds: seed_i = PRF(K, hospital, i) = HMAC-SHA256(K, "slice-seed" || hospital || i): K is the hospital's secret seed
key; seeds differ between slices and are unpredictable; while K is secret, deterministic ciphertexts are
indistinguishable from randomised encryption.
"""
from __future__ import annotations

import ctypes
import hashlib
import hmac
import threading
from contextlib import contextmanager
from pathlib import Path

LIB_PATH = Path(__file__).resolve().parent / "seeded_prng" / "libseeded_prng.so"
_lib = None
_lock = threading.Lock()


def install():
    """Make OpenFHE use the seedable engine. Must be called before the process first generates keys / encrypts; repeated calls have no effect."""
    global _lib
    if _lib is not None:
        return _lib
    import openfhe  # noqa: F401  load OpenFHE's own libOPENFHEcore first; this library links against the same copy
    if not LIB_PATH.exists():
        raise FileNotFoundError(f"{LIB_PATH} not found; run bash src/evifl/he/seeded_prng/build.sh first")
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.fl_init_engine.argtypes = [ctypes.c_char_p]
    lib.fl_set_seed.argtypes = [ctypes.c_char_p]
    lib.fl_seeded_draws.restype = ctypes.c_uint64
    lib.fl_engine_instances.restype = ctypes.c_uint64
    if lib.fl_init_engine(str(LIB_PATH).encode()) != 0:
        raise RuntimeError("InitPRNGEngine failed")
    _lib = lib
    return lib


def engine_instances() -> int:
    """Number of PRNG instances created by this engine: > 0 shows that OpenFHE really uses it (0 if randomness was used before install)."""
    return int(install().fl_engine_instances())


@contextmanager
def seeded(seed: bytes):
    """Within this block all OpenFHE randomness is determined by the 32-byte seed. Only one seeded block at a time (lock)."""
    assert len(seed) == 32
    lib = install()
    with _lock:
        lib.fl_set_seed(seed)
        try:
            yield
        finally:
            lib.fl_clear_seed()


def last_seeded_draws() -> int:
    return int(install().fl_seeded_draws())


def slice_seed(key: bytes, hospital: str, idx: int) -> bytes:
    """seed_i = HMAC-SHA256(K, "slice-seed" || hospital || i)."""
    msg = b"slice-seed|" + hospital.encode() + b"|" + int(idx).to_bytes(8, "big")
    return hmac.new(key, msg, hashlib.sha256).digest()

"""Parallel per-slice work at the hospital (the one-by-one version is kept for comparison).

  registration: seeded encryption and hashing (the ciphertext is discarded) and PDP tagging, independent per slice
  every round:  seeded re-encryption of the drawn slices (sent on demand)
The results are byte-identical to the one-by-one computation (seeded encryption and PDP tags are deterministic,
tests/test_parallel_hospital.py).
Workers (spawn) rebuild the public-key view from the serialised CKKS context and public key of the hospital (seeded
encryption needs only the public key, he/seeded.py; the same bytes and seed give byte-identical ciphertexts in any
process, tests/test_seeded.py), and regenerate the PDP public parameters (deterministic). The PDP secret key is a
single integer handed to the hospital's own workers (on the hospital's machine; it never leaves the hospital); tags
are returned as compressed bytes. Default 20 processes x 2 threads (PFL_HOSP_PROCS, PFL_HOSP_THREADS). As for
parallel_score, main scripts must use os.environ.setdefault for OMP_NUM_THREADS. Workers exit if their parent dies.
The replay node also uses this pool for the re-encryption check (encrypt_raw); the workers count as inside the
replay node's trust boundary.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time

PROCS = int(os.environ.get("PFL_HOSP_PROCS", "20"))
THREADS = int(os.environ.get("PFL_HOSP_THREADS", "2"))

_pub, _pp = {}, {}


def _public(cc_b, pk_b, enc_scale):
    import openfhe
    from he.circuit import PublicHE
    key = hashlib.sha256(cc_b + pk_b).hexdigest()
    if key not in _pub:
        cc = openfhe.DeserializeCryptoContextString(cc_b, openfhe.BINARY)
        pk = openfhe.DeserializePublicKeyString(pk_b, openfhe.BINARY)
        _pub[key] = PublicHE(cc, pk, enc_scale, key)
    return _pub[key]


def _encrypt(task):
    """(public-key bytes, scale, slice index, downsampled image, seed, hash only) -> (index, hash or packed ciphertext bytes)."""
    cc_b, pk_b, enc_scale, i, x, seed, hash_only = task
    from audit.full_audit import pack_slice
    from crypto import commit
    ct = pack_slice(_public(cc_b, pk_b, enc_scale).encrypt_slice_seeded(x, seed))
    return i, (commit.ct_hash(ct) if hash_only else ct)


def _tag(task):
    block_bytes, sk, name, i, block = task
    from crypto import pdp
    if block_bytes not in _pp:
        _pp[block_bytes] = pdp.setup(block_bytes)
    return i, pdp.tag_block(_pp[block_bytes], sk, name, i, 0, block).to_compressed_bytes()


def _watch(parent: int):
    while True:
        time.sleep(2)
        if os.getppid() != parent:
            os._exit(0)


def _init(parent: int):
    threading.Thread(target=_watch, args=(parent,), daemon=True).start()


def _omp(_):
    time.sleep(0.2)
    return os.environ.get("OMP_NUM_THREADS")


class HospitalPool:
    def __init__(self, procs: int = PROCS, threads: int = THREADS):
        self.procs, self.threads, self._pool = procs, threads, None

    def _start(self):
        import multiprocessing as mp
        old = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = str(self.threads)
        try:
            self._pool = mp.get_context("spawn").Pool(self.procs, initializer=_init, initargs=(os.getpid(),))
        finally:
            if old is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = old
        bad = set(self._pool.map(_omp, range(2 * self.procs), chunksize=1)) - {str(self.threads)}
        if bad:
            self._pool.terminate()
            self._pool = None
            raise RuntimeError(f"OMP_NUM_THREADS of the hospital workers = {sorted(bad)}, expected {self.threads}: use os.environ.setdefault in the main script")

    def _map(self, fn, tasks):
        if self._pool is None:
            self._start()
        return dict(self._pool.imap_unordered(fn, tasks, chunksize=4))

    def encrypt(self, he, items, hash_only: bool) -> dict:
        """he: the hospital's HEContext; items: [(index, downsampled image, seed)] -> {index: hash or packed ciphertext bytes}."""
        cc_b, pk_b = he._public_bytes()
        return self.encrypt_raw(cc_b, pk_b, he.enc_scale, items, hash_only)

    def encrypt_raw(self, cc_b, pk_b, enc_scale, items, hash_only: bool) -> dict:
        """As encrypt, but given the serialised context and public key directly (all the replay node has)."""
        return self._map(_encrypt, [(cc_b, pk_b, enc_scale, i, x, seed, hash_only) for i, x, seed in items])

    def tags(self, block_bytes, sk, name: bytes, blocks) -> dict:
        """blocks: [(index, raw slice bytes)] -> {index: compressed tag bytes}."""
        return self._map(_tag, [(block_bytes, sk, name, i, b) for i, b in blocks])

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

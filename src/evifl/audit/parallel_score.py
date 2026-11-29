"""Parallel per-slice scoring at the auditor.

Why it parallelises: he_block_packed computes one packed ciphertext per slice, independently of the other slices; the
audit adds them as needed. Within one process OpenFHE parallelises only inside single operations (a ciphertext has
only 6 moduli), so most cores stay idle, and 80 threads across two CPUs are even slower.
How: PROCS resident worker processes (spawn), each with OMP_NUM_THREADS = THREADS. The auditor exports "context + public
key + evaluation keys" from its public-key view (public_bundle, no secret key) to a temporary file under work/tmp;
a worker reads and caches it the first time it meets a key (by key fingerprint), after which every task carries only
the ciphertext of one slice. The results are serialised packed ciphertexts, deserialised by the main process and
stored in the score cache; they are byte-identical to computing in the main process (tests/test_parallel_score.py).
Run-time settings (do not affect the results): PFL_SCORE_PROCS (default 20) and PFL_SCORE_THREADS (default 2), the best
combination on the whole machine (50 slices in 20.0 s); PFL_SCORE_PROCS=1 computes slice by slice in the main process.
Workers check every 2 s whether their parent is still alive and exit if it was killed (no orphan processes).
The thread count can only be set through the environment: OpenFHE caches omp_get_max_threads() when it is loaded and
uses it for every parallel region, so omp_set_num_threads afterwards has no effect. spawn re-executes the main script
in the workers, so main scripts must use os.environ.setdefault for OMP_NUM_THREADS and never assign it directly
(otherwise the workers run with the main script's thread count). After start-up every worker reports its
OMP_NUM_THREADS and a mismatch closes the pool with an error (not raised in the initializer, where the Pool would
restart workers forever).
"""
from __future__ import annotations

import atexit
import os
import pickle
import shutil
import tempfile
import threading
import time

import openfhe

import config_paths as CP

PROCS = int(os.environ.get("PFL_SCORE_PROCS", "20"))
THREADS = int(os.environ.get("PFL_SCORE_THREADS", "2"))

_pubs = {}   # inside a worker: {key file: PublicHE}


def public_bundle(pub) -> dict:
    """Export bytes for other processes from the auditor's public-key view (format of HEContext.export_public_bundle, no secret key)."""
    B = openfhe.BINARY
    pk = pub.canonical_pk()
    tag = pk.GetKeyTag()
    return {"cc": openfhe.Serialize(pub.cc, B), "pk": openfhe.Serialize(pk, B),
            "mult": openfhe.SerializeEvalMultKeyString(B, tag),
            "auto": openfhe.SerializeEvalAutomorphismKeyString(B, tag)}


def _peak_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 2 ** 20
    return float("nan")


def _watch(parent: int):
    while True:
        time.sleep(2)
        if os.getppid() != parent:
            os._exit(0)


def _init(parent: int):
    threading.Thread(target=_watch, args=(parent,), daemon=True).start()


def _omp(_):
    time.sleep(0.2)                                              # make every worker receive one
    return os.getpid(), os.environ.get("OMP_NUM_THREADS")


def _score(task):
    path, enc_scale, blob = task
    from audit.full_audit import unpack_slice
    from he.circuit import PublicHE, he_block_packed, serialize_ct
    he = _pubs.get(path)
    if he is None:
        with open(path, "rb") as f:
            he = _pubs[path] = PublicHE.from_bundle(pickle.load(f), enc_scale)
    return serialize_ct(he_block_packed(he, unpack_slice(blob))), os.getpid(), _peak_gb()


class ScorePool:
    """score(public-key view, [slice ciphertext bytes]) -> [packed score ciphertexts], in input order."""

    def __init__(self, procs: int = PROCS, threads: int = THREADS):
        self.procs, self.threads = procs, threads
        self._pool, self._dir, self._paths = None, None, {}
        self.peaks = {}   # {worker pid: peak resident memory in GB}

    def _start(self):
        import multiprocessing as mp
        old = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = str(self.threads)   # read by the spawned children before they import openfhe
        try:
            self._pool = mp.get_context("spawn").Pool(self.procs, initializer=_init, initargs=(os.getpid(),))
        finally:
            if old is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = old
        bad = {v for _, v in self._pool.map(_omp, range(2 * self.procs), chunksize=1)} - {str(self.threads)}
        if bad:
            self._pool.terminate()
            self._pool = None
            raise RuntimeError(f"OMP_NUM_THREADS of the scoring workers = {sorted(bad)}, expected {self.threads}: "
                               "the main script overwrote it at top level (spawn re-executes the main script); use os.environ.setdefault instead")
        CP.TMP.mkdir(parents=True, exist_ok=True)
        self._dir = tempfile.mkdtemp(prefix="score_pool_", dir=CP.TMP)
        atexit.register(self.close)

    def _bundle_path(self, pub) -> str:
        if pub.fingerprint not in self._paths:
            path = os.path.join(self._dir, pub.fingerprint[:16] + ".pkl")
            with open(path, "wb") as f:
                pickle.dump(public_bundle(pub), f, protocol=5)
            self._paths[pub.fingerprint] = path
        return self._paths[pub.fingerprint]

    def score(self, pub, blobs: list) -> list:
        from audit.full_audit import unpack_slice
        from he.circuit import deserialize_ct, he_block_packed
        if not blobs:
            return []
        if self.procs <= 1:
            return [he_block_packed(pub, unpack_slice(b)) for b in blobs]
        if self._pool is None:
            self._start()
        path = self._bundle_path(pub)
        out = self._pool.map(_score, [(path, pub.enc_scale, b) for b in blobs], chunksize=1)
        for _, pid, gb in out:
            self.peaks[pid] = max(self.peaks.get(pid, 0.0), gb)
        return [deserialize_ct(b) for b, _, _ in out]

    def peak_gb(self) -> float:
        """Sum of the peak resident memory of the workers (0 if no worker was started)."""
        return sum(self.peaks.values())

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

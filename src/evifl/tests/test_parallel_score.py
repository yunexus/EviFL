"""audit/parallel_score.py: packed scoring ciphertexts computed in worker processes are byte-identical to those computed directly in the main process.

  1 2 worker processes x 2 threads score 3 slices -> serialized bytes equal those of he_block_packed in the main
    process, in input order
  2 with PFL_SCORE_PROCS = 1 (procs=1) the computation runs in the main process and the result is the same
  3 two different keys (two hospitals) submitted alternately: the workers cache them by key fingerprint and the results
    still match the respective main-process computations
  4 after close() all worker processes have exited and the temporary key files are deleted
Run: python -m pytest tests/test_parallel_score.py -v (generating two key sets and scoring takes about 1 minute)
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from audit.full_audit import pack_slice, unpack_slice  # noqa: E402
from audit.parallel_score import ScorePool  # noqa: E402
from he.circuit import HEContext, deploy_params, he_block_packed, serialize_ct  # noqa: E402


@pytest.fixture(scope="module")
def two():
    out = []
    for seed in (0, 1):
        he = HEContext(**deploy_params())
        x = np.random.default_rng(seed).random((3, 128, 128, 3))
        blobs = [pack_slice(he.encrypt_slice(xi)) for xi in x]
        pub = he.public()
        ref = [serialize_ct(he_block_packed(pub, unpack_slice(b))) for b in blobs]
        out.append((pub, blobs, ref))
    return out


def test_pool_matches_serial(two):
    pub, blobs, ref = two[0]
    pool = ScorePool(procs=2, threads=2)
    try:
        assert [serialize_ct(c) for c in pool.score(pub, blobs)] == ref
        assert len(pool.peaks) >= 1 and pool.peak_gb() > 0
    finally:
        pool.close()


def test_single_process_matches(two):
    pub, blobs, ref = two[0]
    pool = ScorePool(procs=1)
    assert [serialize_ct(c) for c in pool.score(pub, blobs)] == ref
    assert pool.peak_gb() == 0


def test_two_keys_interleaved(two):
    pool = ScorePool(procs=2, threads=2)
    try:
        for pub, blobs, ref in (two[0], two[1], two[0]):
            assert [serialize_ct(c) for c in pool.score(pub, blobs)] == ref
    finally:
        pool.close()


def test_close_cleans_up(two):
    pub, blobs, _ = two[0]
    pool = ScorePool(procs=2, threads=2)
    pool.score(pub, blobs[:1])
    tmp, procs = pool._dir, list(pool._pool._pool)
    pool.close()
    assert not os.path.exists(tmp)
    assert all(not p.is_alive() for p in procs)

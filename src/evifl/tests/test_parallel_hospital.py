"""Slice-parallel processing at the hospital (audit/parallel_hospital.py) is byte-identical to slice-by-slice computation.

  The same hospital (same CKKS / PDP keys and seed key) enrols once slice by slice and once in parallel: ciphertext
  hashes, PDP tags and dataset commitment roots are all identical; ciphertexts sent on demand are byte-identical; when the
  local data are modified, the parallel and sequential paths reflect the change in the same way.
Run: python -m pytest tests/test_parallel_hospital.py -v (about 1 minute)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from audit.full_audit import SLICE_BYTES, HospitalNode  # noqa: E402
from audit.parallel_hospital import HospitalPool  # noqa: E402
from crypto import pdp  # noqa: E402


def test_parallel_equals_serial():
    x = np.random.default_rng(0).integers(20, 200, size=(7, 256, 256, 3), dtype=np.uint8)
    pp = pdp.setup(SLICE_BYTES)
    h = HospitalNode("H", x, ["A"] * 4 + ["B"] * 3)
    e1 = h.enroll(pp)
    hashes1, tags1, root1 = dict(h.hashes), {i: t.to_compressed_bytes() for i, t in e1.tags.items()}, e1.root
    cts1 = [r.ct for r in h.send_ciphertexts([0, 3, 6])]
    pool = HospitalPool(procs=3, threads=1)
    try:
        h.pool = pool
        e2 = h.enroll(pp)
        assert h.hashes == hashes1 and e2.root == root1
        assert {i: t.to_compressed_bytes() for i, t in e2.tags.items()} == tags1
        assert [r.ct for r in h.send_ciphertexts([0, 3, 6])] == cts1
        h.local_override = {3: np.zeros_like(x[3])}
        par = [r.ct for r in h.send_ciphertexts([3])]
        h.pool = None
        assert [r.ct for r in h.send_ciphertexts([3])] == par != [cts1[1]]
    finally:
        pool.close()

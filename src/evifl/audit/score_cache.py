"""Score cache of the auditor: the same data are scored only once, keyed by the ciphertext hash h_i.

Why caching is sound: the ciphertext the hospital regenerates with its fixed seed is identical to the one of
registration (he/seeded.py), and h_i is part of the dataset commitment R. The same h_i means the same ciphertext and a
fully determined score, so scoring again yields no new information. When a slice is drawn for the first time the
hospital sends the ciphertext with its membership path in R, and the auditor checks it, scores it homomorphically and
stores the (encrypted) result; when the slice is drawn again with the same h_i in the batch commitment, the result is
reused and the hospital sends nothing.

Key and invalidation: (hospital, slice index, h_i). A different h_i (the hospital committed other data) is always a
miss and requires the ciphertext and the check against R. When a hospital fails a PDP audit, all its entries are
cleared (invalidate_client).

Privacy: the records are ciphertexts (one packed ciphertext per slice, he/circuit.he_block_packed); the auditor never
decrypts single slices, each round only the ciphertexts of the drawn slices are added and the hospital-level aggregate
is decrypted. This module does not care what the records are; the unit tests use plaintext records.
"""
from __future__ import annotations


class ScoreCache:
    def __init__(self):
        self._d: dict[tuple, object] = {}
        self.hits = 0
        self.misses = 0

    def get(self, client: str, idx: int, h: bytes):
        """Return the cached record on a hit, otherwise None (counted as a miss)."""
        rec = self._d.get((client, idx, h))
        if rec is not None:
            self.hits += 1
            return rec
        self.misses += 1
        return None

    def put(self, client: str, idx: int, h: bytes, record):
        for k in [k for k in self._d if k[0] == client and k[1] == idx]:   # keep only the latest h_i of a slice
            del self._d[k]
        self._d[(client, idx, h)] = record

    def invalidate_client(self, client: str) -> int:
        """Clear all entries of a hospital; returns the number of entries removed."""
        keys = [k for k in self._d if k[0] == client]
        for k in keys:
            del self._d[k]
        return len(keys)

    def __len__(self):
        return len(self._d)

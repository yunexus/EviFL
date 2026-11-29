"""Cost of the secure transfer of the disputed batch in forensics: X25519 key agreement + HKDF + AES-256-GCM encryption and decryption.
The batch size is the real block size (slice + label + seed) x the number of slices of a round's batch; each item is the median of 5 repetitions. CPU computation only, no network.
Usage: python src/experiments/bench_transfer.py"""
import os, statistics as st, time, json
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

def med(f, n=5):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return st.median(ts)

def kex():
    a, b = X25519PrivateKey.generate(), X25519PrivateKey.generate()
    k = a.exchange(b.public_key())
    return HKDF(hashes.SHA256(), 32, None, b"EviFL-replay").derive(k)

BLOCK = 256 * 256 * 3 + 256 * 256 // 8 + 32            # slice + bit-packed label + seed
out = {"kex_ms": 1e3 * med(kex, 200)}
key = kex(); g = AESGCM(key)
blk = os.urandom(BLOCK)                                  # chunk-wise encryption (independent nonce per chunk); total time = time per chunk x slices
nonce = os.urandom(12)
ct = g.encrypt(nonce, blk, None)
e1 = med(lambda: [g.encrypt(nonce, blk, None) for _ in range(200)], 5) / 200
d1 = med(lambda: [g.decrypt(nonce, ct, None) for _ in range(200)], 5) / 200
out["per block"] = {"bytes": BLOCK, "enc_ms": 1e3 * e1, "dec_ms": 1e3 * d1}
for name, n in (("one round of the largest LGG hospital DU (1,306 slices)", 1306), ("one round of the largest BraTS hospital UPENN (12,645 slices)", 12645)):
    out[name] = {"MB": BLOCK * n / 1e6, "enc_s": e1 * n, "dec_s": d1 * n}
print(json.dumps(out, ensure_ascii=False, indent=1))

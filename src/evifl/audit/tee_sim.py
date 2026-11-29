"""Simulated trusted execution environment of the replay node: this machine has no SGX / TDX / SEV, and the RTX 3090
does not support GPU confidential computing, so the replay node is a simulation (as stated in the paper).

| Function of a real trusted execution environment | Simulation |
|---|---|
| hardware isolation: data inside cannot be read from outside | separate process (multiprocessing, spawn); the auditor's process only forwards ciphertexts and receives verdicts |
| remote attestation: hardware-signed statement of the running code | a "hardware vendor" Ed25519 key signs (code hash, X25519 public key of the process, signing public key) as attestation report |
| only the trusted environment can decrypt the data sent to it | after verifying the report the hospital performs an ephemeral X25519 key agreement -> HKDF-SHA256 -> AES-256-GCM encryption of the disputed data |
| trustworthy output | the process signs its verdict (JSON) with its own Ed25519 key; auditor and server verify with the signing key of the report |

Code hash of the replay program = SHA-256 over the contents of the source files in REPLAY_CODE (sorted by path); the
hospital knows the public expected value beforehand and sends no data if the report differs. The extra overhead of a
real trusted execution environment (memory encryption etc.) is not measured here.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import struct
import time
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

SRC = Path(__file__).resolve().parents[2]
REPLAY_CODE = [SRC / "evifl" / "audit" / "replay.py", SRC / "evifl" / "audit" / "tee_sim.py",
               SRC / "fl" / "local_train.py", SRC / "fl" / "model.py", SRC / "fl" / "train_central.py",
               SRC / "fl" / "envfp.py", SRC / "evifl" / "crypto" / "pdp.py", SRC / "evifl" / "crypto" / "commit.py",
               SRC / "evifl" / "audit" / "parallel_hospital.py"]
RAW = serialization.Encoding.Raw, serialization.PublicFormat.Raw


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(REPLAY_CODE, key=lambda p: str(p.relative_to(SRC))):
        h.update(str(p.relative_to(SRC)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def _pub(k) -> bytes:
    return k.public_key().public_bytes(*RAW)


@dataclass(frozen=True)
class Quote:
    """Remote attestation report: the vendor's signature on (code hash, key-agreement public key of the trusted environment, signing public key of the trusted environment)."""
    code_hash: str
    kex_pub: bytes
    sig_pub: bytes
    vendor_sig: bytes

    def body(self) -> bytes:
        return b"QUOTE|" + self.code_hash.encode() + b"|" + self.kex_pub + b"|" + self.sig_pub


def verify_quote(q: Quote, vendor_pub: bytes, expected_code_hash: str) -> bool:
    if q.code_hash != expected_code_hash:
        return False
    try:
        Ed25519PublicKey.from_public_bytes(vendor_pub).verify(q.vendor_sig, q.body())
        return True
    except Exception:
        return False


def _kdf(shared: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"pfl-tee-replay").derive(shared)


CHUNK = 1 << 30      # AES-GCM encrypts at most 2^31 - 1 bytes per call; the disputed data of a large BraTS institution are about 3.3 GB, hence chunks


def _ad(code_hash: str, i: int, n: int) -> bytes:
    """The associated data of every chunk contain its index and the number of chunks: swapped or removed chunks fail decryption."""
    return code_hash.encode() + b"|" + struct.pack(">II", i, n)


def seal_for_tee(q: Quote, payload) -> bytes:
    """Hospital: encrypt the disputed data with the public key of the attestation report.
    Format: ephemeral public key 32 B || base nonce 8 B || number of chunks 4 B || per chunk (length 4 B || AES-GCM ciphertext); nonce of chunk i = base nonce || i."""
    eph = X25519PrivateKey.generate()
    aes = AESGCM(_kdf(eph.exchange(X25519PublicKey.from_public_bytes(q.kex_pub))))
    base = os.urandom(8)
    data = pickle.dumps(payload, protocol=5)
    n = max(1, -(-len(data) // CHUNK))
    out = [_pub(eph), base, struct.pack(">I", n)]
    for i in range(n):
        ct = aes.encrypt(base + struct.pack(">I", i), data[i * CHUNK:(i + 1) * CHUNK], _ad(q.code_hash, i, n))
        out += [struct.pack(">I", len(ct)), ct]
    return b"".join(out)


def open_sealed(key: bytes, sealed: bytes, code_hash: str):
    """Inside the trusted environment: open the output of seal_for_tee (key from the trusted environment's exchange secret key and the first 32 bytes of sealed)."""
    aes, base = AESGCM(key), sealed[32:40]
    (n,) = struct.unpack(">I", sealed[40:44])
    pos, parts = 44, []
    for i in range(n):
        (m,) = struct.unpack(">I", sealed[pos:pos + 4])
        parts.append(aes.decrypt(base + struct.pack(">I", i), sealed[pos + 4:pos + 4 + m], _ad(code_hash, i, n)))
        pos += 4 + m
    if pos != len(sealed):
        raise ValueError("trailing bytes after the disputed data")
    return pickle.loads(b"".join(parts))


def verify_verdict(q: Quote, verdict_json: bytes, sig: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(q.sig_pub).verify(sig, b"VERDICT|" + verdict_json)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- trusted-environment process
def _tee_main(conn, vendor_sk_bytes: bytes, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import gc
    import sys
    sys.path.insert(0, str(SRC / "evifl"))
    import paths  # noqa: F401
    from audit import replay
    from audit.parallel_hospital import HospitalPool
    pool = None
    if int(os.environ.get("PFL_TEE_PROCS", "20")) > 1:          # step 3b runs per slice in parallel (workers inside the trusted-environment boundary); started beforehand, start-up time not counted
        pool = HospitalPool(int(os.environ.get("PFL_TEE_PROCS", "20")), int(os.environ.get("PFL_TEE_THREADS", "2")))
        pool._start()

    kex, sig = X25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    ch = code_hash()
    vendor = Ed25519PrivateKey.from_private_bytes(vendor_sk_bytes)    # simulated "hardware": only inside the trusted-environment process
    q = Quote(ch, _pub(kex), _pub(sig), b"")
    q = Quote(ch, q.kex_pub, q.sig_pub, vendor.sign(q.body()))
    del vendor
    conn.send(("quote", q))
    while True:
        msg = conn.recv()
        if msg[0] == "stop":
            if pool is not None:
                pool.close()
            conn.send(("bye", None))
            return
        _, sealed, ctx = msg                        # ctx: public information forwarded by the auditor (PublicContext)
        t0 = time.perf_counter()
        key = _kdf(kex.exchange(X25519PublicKey.from_public_bytes(sealed[:32])))
        data = open_sealed(key, sealed, ch)
        t_dec = time.perf_counter() - t0
        v = replay.judge(data, ctx, pool)
        v.times["0 decrypt"] = t_dec
        del data, key                               # plaintext destroyed after use
        gc.collect()
        import torch
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
        torch.cuda.reset_peak_memory_stats()
        out = v.to_dict() | {"gpu_peak_gb": round(peak, 3)}
        js = json.dumps(out, ensure_ascii=False, sort_keys=True).encode()
        conn.send(("verdict", js, sig.sign(b"VERDICT|" + js)))


class SimulatedTEE:
    """Simulated trusted execution environment operated by the auditor. The auditor only calls forward(): it forwards the hospital's ciphertext and the public information and receives the signed verdict."""

    def __init__(self, vendor_sk: Ed25519PrivateKey, gpu: str | None = None):
        gpu = gpu if gpu is not None else os.environ.get("PFL_TEE_GPU", "0")   # shared machine: the GPU used for replays can be set through an environment variable
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        sk = vendor_sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                     serialization.NoEncryption())
        # not a daemon: the trusted-environment process spawns the workers of step 3b, which daemon processes may not do; it is terminated via atexit if the main process exits abnormally
        self.proc = ctx.Process(target=_tee_main, args=(child, sk, gpu))
        self.proc.start()
        atexit.register(self._kill)
        kind, self.quote = self.conn.recv()
        assert kind == "quote"

    def _kill(self):
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=10)

    def forward(self, sealed: bytes, public_ctx):
        self.conn.send(("judge", sealed, public_ctx))
        kind, js, sig = self.conn.recv()
        return js, sig

    def close(self):
        self.conn.send(("stop",))
        self.conn.recv()
        self.proc.join(timeout=30)

    def peak_rss_gb(self) -> float:
        try:
            for line in open(f"/proc/{self.proc.pid}/status"):
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 2 ** 20
        except OSError:
            pass
        return float("nan")

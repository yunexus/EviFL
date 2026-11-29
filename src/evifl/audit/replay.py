"""Replay of one round of local training inside the replay node, with a bitwise verdict (forensics).

Inputs
  from the hospital (encrypted with the replay node's key; the auditor never sees them): raw slices and labels of the
    disputed batch and the encryption seed seed_i of every slice (not the seed key K)
  forwarded by the auditor (public or already held by it): the hospital's training-log line, the global model of the
    round, PDP tags and public key, dataset commitment R (with membership paths), h_i of the batch commitment, the
    hospital's CKKS public key, training hyperparameters
Verdict steps (stop at the first failure)
  1 environment: the replay node's environment fingerprint = env_fp in the log (otherwise "environment mismatch": no
    judgement about the hospital; bitwise replay is defined only for identical environments)
  2 global model: state_hash(global model) = global_hash in the log
  3 data binding:
      a the plaintext matches the PDP tags stored by the auditor (one random linear-combination check,
        pdp.verify_plain_blocks)
      b the ciphertext hashes obtained by re-encryption with seed_i equal the committed h_i (needs the hospital's CKKS
        public key; skipped and noted in the verdict otherwise). Only slices actually scored by the auditor are checked
        (PublicContext.scored): only their ciphertexts influenced quality scores; h_i of unscored slices were never used,
        so a mismatch would not benefit the hospital, and their plaintext is fully checked by the PDP check in a.
        Checking every scored slice therefore guarantees deterministically that the scored data are the training data,
        at a cost proportional to the number of scored slices, independent of the dataset size. scored None checks all
        slices of the disputed batch. With pool (audit/parallel_hospital.HospitalPool) the slices are processed in
        parallel with the same result.
      c label hashes and ciphertext hashes belong to the dataset commitment R
  4 replay: re-run the local training of the round from the global model and (seed, round, hospital) (local_train.py,
    the same code as the Flower client); update hash = update_hash in the log -> "consistent", otherwise
    "inconsistent" (the hospital did not train on its committed data)
The verdict contains only (consistent / inconsistent / undecidable, reason, step times) and is signed by the replay
node; the plaintext is destroyed after use.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import time
from dataclasses import dataclass, field

import numpy as np
import torch

import envfp
from crypto import commit, pdp
from local_train import local_train, state_hash


@dataclass(frozen=True)
class LogEntry:
    round_id: int
    site: str
    round_seed: int
    global_hash: str
    update_hash: str
    env_fp: str


def load_train_log(path) -> dict:
    """train_log.csv -> {(round, hospital): LogEntry}"""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            e = LogEntry(int(r["round"]), r["site"], int(r["round_seed"]), r["global_hash"], r["update_hash"], r["env_fp"])
            out[(e.round_id, e.site)] = e
    return out


@dataclass
class DisputeData:
    """Disputed batch handed in by the hospital (plaintext, only inside the replay node)."""
    site: str
    round_id: int
    indices: list
    images: np.ndarray = field(repr=False)     # (n,256,256,3) uint8
    masks: np.ndarray = field(repr=False)      # (n,256,256)
    seeds: dict = field(repr=False)            # {slice index: seed_i}


@dataclass
class PublicContext:
    """Public information, or information the auditor already holds, forwarded to the replay node (bytes or plain data, transferable across processes)."""
    entry: LogEntry
    global_state: dict = field(repr=False)
    block_bytes: int = commit.PDP_BLOCK_BYTES                     # PDP block size (slice + label; determines the public parameters)
    pdp_pk: bytes = field(default=b"", repr=False)               # hospital PDP public key (compressed G2 bytes)
    tags: dict = field(default_factory=dict, repr=False)         # {slice index: PDP tag (compressed G1 bytes)}
    dataset_root: bytes = b""
    hashes: dict = field(default_factory=dict, repr=False)       # {slice index: committed h_i}
    paths: dict = field(default_factory=dict, repr=False)        # {slice index: membership path in R}
    he_pub: dict | None = field(default=None, repr=False)        # serialised CKKS context and public key of the hospital {"cc", "pk"} (for step 3b; None skips it)
    scored: frozenset | None = field(default=None, repr=False)   # indices of the slices scored by the auditor (3b checks those in the disputed batch; None = all)
    enc_scale: float = 1.0
    train_cfg: dict = field(default_factory=dict)                # site_index, num_rounds, lr, local_epochs, batch_size, seed
    label_channel: bool = False                                  # whether the registered ciphertexts include the label channel (the hospital registered labels)


@functools.lru_cache(maxsize=4)
def _pdp_setup(block_bytes: int):
    return pdp.setup(block_bytes)


_HE = {}


def _he_public(he_pub: dict, enc_scale: float):
    """Rebuild the hospital's CKKS public-key view from the serialised bytes (encryption only, no evaluation keys); once per key."""
    import openfhe
    from he.circuit import PublicHE
    key = hashlib.sha256(he_pub["cc"] + he_pub["pk"]).hexdigest()
    if key not in _HE:
        cc = openfhe.DeserializeCryptoContextString(he_pub["cc"], openfhe.BINARY)
        pk = openfhe.DeserializePublicKeyString(he_pub["pk"], openfhe.BINARY)
        _HE[key] = PublicHE(cc, pk, enc_scale, key)
    return _HE[key]


def simulated_scored(seed: int, site: str, n: int, upto_round: int, cq: int = 50) -> frozenset:
    """When no real scoring was run in an experiment, simulate the slices the auditor scored: c_q per round in rounds 1..upto_round (the same sample as quality_v2 during training,
    determined by training seed, round and hospital), accumulated over the rounds."""
    from quality_v2 import sample_index
    out = set()
    for r in range(1, upto_round + 1):
        out.update(int(i) for i in sample_index(seed, r, site, n, cq))
    return frozenset(out)


@dataclass
class Verdict:
    site: str
    round_id: int
    consistent: bool | None        # True consistent / False inconsistent / None undecidable (environment mismatch)
    reason: str
    times: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)

    def to_dict(self):
        return {"site": self.site, "round": self.round_id, "consistent": self.consistent, "reason": self.reason,
                "times": {k: round(v, 4) for k, v in self.times.items()}, "checks": self.checks}


def check_ct_hashes(data: DisputeData, ctx: PublicContext, pool=None):
    """3b: re-encrypt with the seeds and check the committed h_i. Only the slices of the disputed batch scored by the auditor are checked (all if scored is None).
    -> (all consistent, number checked, index of the first inconsistent slice or None)."""
    from audit.full_audit import pack_slice, slice_input
    he = _he_public(ctx.he_pub, ctx.enc_scale)
    todo = [(k, i) for k, i in enumerate(data.indices) if ctx.scored is None or i in ctx.scored]
    if pool is not None:
        got = pool.encrypt_raw(ctx.he_pub["cc"], ctx.he_pub["pk"], ctx.enc_scale,
                               [(i, slice_input(data.images[k], data.masks[k] if ctx.label_channel else None), data.seeds[i])
                                for k, i in todo], hash_only=True)
        for _, i in todo:
            if got[i] != ctx.hashes[i]:
                return False, len(todo), i
        return True, len(todo), None
    for k, i in todo:
        ct = pack_slice(he.encrypt_slice_seeded(slice_input(data.images[k], data.masks[k] if ctx.label_channel else None), data.seeds[i]))
        if commit.ct_hash(ct) != ctx.hashes[i]:
            return False, len(todo), i
    return True, len(todo), None


def judge(data: DisputeData, ctx: PublicContext, pool=None) -> Verdict:
    e = ctx.entry
    v = Verdict(data.site, data.round_id, None, "")
    tick = time.perf_counter

    t = tick()
    if envfp.fingerprint() != e.env_fp:
        v.reason = "environment mismatch (fingerprints of the replay node and of the hospital's training environment differ); undecidable"
        return v
    v.checks["env"] = True
    if state_hash(ctx.global_state) != e.global_hash:
        v.consistent, v.reason = False, "global model does not match the log"
        return v
    v.checks["global"] = True
    v.times["1-2 env+global"] = tick() - t

    t = tick()
    blocks = {i: commit.pdp_block(data.images[k], None if data.masks is None else data.masks[k], data.seeds[i])
              for k, i in enumerate(data.indices)}
    tags = {i: pdp.g1_from_bytes(ctx.tags[i]) for i in data.indices if i in ctx.tags}
    ok_pdp = pdp.verify_plain_blocks(_pdp_setup(ctx.block_bytes), pdp.g2_from_bytes(ctx.pdp_pk), data.site.encode(),
                                     blocks, tags, {i: 0 for i in data.indices})
    v.times["3a pdp"] = tick() - t
    v.checks["pdp"] = ok_pdp
    if not ok_pdp:
        v.consistent, v.reason = False, "submitted images or labels do not match the PDP tags of registration (not the committed data)"
        return v

    t = tick()
    if ctx.he_pub is not None:
        ok, n_checked, bad = check_ct_hashes(data, ctx, pool)
        v.checks["ct_hash_checked"] = n_checked
        if not ok:
            v.consistent, v.reason = False, f"slice {bad} (scored by the auditor): ciphertext hash after seeded re-encryption differs from the commitment"
            v.checks["ct_hash"] = False
            v.times["3b ct hash"] = tick() - t
            return v
        v.checks["ct_hash"] = True
    else:
        v.checks["ct_hash"] = "skipped"
    v.times["3b ct hash"] = tick() - t

    t = tick()
    if ctx.dataset_root:
        for k, i in enumerate(data.indices):
            if not commit.verify_dataset_membership(ctx.dataset_root, data.site, i, ctx.hashes[i], ctx.paths[i],
                                                    commit.mask_hash(data.masks[k], data.seeds[i])):
                v.consistent, v.reason = False, f"label or ciphertext hash of slice {i} does not belong to the dataset commitment R"
                v.checks["dataset"] = False
                return v
        v.checks["dataset"] = True
    else:
        v.checks["dataset"] = "skipped"
    v.times["3c dataset"] = tick() - t

    t = tick()
    c = ctx.train_cfg
    dev = torch.device("cuda")
    state, info = local_train(ctx.global_state, torch.from_numpy(data.images).to(dev), torch.from_numpy(data.masks).to(dev),
                              seed=c["seed"], server_round=data.round_id, site_index=c["site_index"],
                              num_rounds=c["num_rounds"], lr=c["lr"], local_epochs=c["local_epochs"],
                              batch_size=c["batch_size"], where=f"replay {data.site} round {data.round_id}")
    torch.cuda.synchronize()
    v.times["4 replay"] = tick() - t
    v.checks["round_seed"] = info["round_seed"] == e.round_seed
    h = state_hash(state)
    v.consistent = bool(h == e.update_hash and v.checks["round_seed"])
    v.reason = "replayed update bitwise identical to the submitted update" if v.consistent else "replayed update differs from the submitted update (did not train on the committed data)"
    v.checks["update_hash"] = h
    return v

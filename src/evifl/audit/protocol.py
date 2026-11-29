"""One complete audit round (simplified: quality scores computed on plaintext), combining PDP, training commitments,
signed credentials and adaptive auditing. The version with homomorphic scoring is full_audit.py; this file serves
large protocol-level experiments over many rounds and fast unit tests.

Roles (the data stay at the hospital)
  Hospital: holds its local data and PDP secret key; at registration it tags every block and hands the tags to the
            auditor, and registers the content hash h_i of every block (dataset commitment R); before training it
            commits to the batch of the round; on a challenge it proves possession from its local data (which may have
            been modified or deleted, which is what is audited)
  auditor:  checks the commitment -> challenges according to the adaptive policy -> batch-verifies the PDP proofs with
            the tags it stores -> scores a sample -> issues the credential -> updates the reputation
  server:   verifies the credentials and decides which hospitals to admit and with which weights

Round
  1 the hospital calls commit_batch(block indices of the round, h_i) and sends (root, indices, h_i) to the auditor and
    the root to the server
  2 the auditor recomputes the root from the indices; a mismatch fails the audit of the round
  3 the auditor obtains (c, c_q) from AdaptivePolicy.plan and challenges c blocks of the batch
  4 the hospital proves from its local data (without the tag part); the auditor batch-verifies all hospitals with the
    tags stored at registration and locates failures (find_failed)
  5 if c_q > 0, the auditor scores c_q blocks of the batch (plaintext simulation; the ciphertext scoring gives the same
    values) to obtain the quality score Q
  6 the auditor issues the credential (integrity result, Q, batch root, validity) and updates the hospital's reputation
  7 the server verifies the credentials and smooths the signed quality scores exponentially (coefficient 0.7); admitted
    hospitals get weight = slices x max(smoothed^2, 0.1); without a score in this round (Q None) the previous smoothed
    value is used; consistency penalties are deducted at the server; rejected hospitals get weight 0 (fs_weighting.py)
The quality function is passed in by the caller (quality_fn(hospital, block indices) -> Q in [0,1]), so the protocol
does not depend on particular data.
"""
from __future__ import annotations

import hashlib
import random
import secrets
from dataclasses import dataclass, field

from crypto import commit, credential, pdp, policy
from audit.fs_weighting import QualitySmoother
from audit.score_cache import ScoreCache
from audit.fs_weighting import weight as fs_weight


def grade(q: float | None) -> str:
    """Quality grade (written into the credential for readability): A for >= 0.9, B for >= 0.6, C otherwise; "-" if not scored."""
    if q is None:
        return "-"
    return "A" if q >= 0.9 else "B" if q >= 0.6 else "C"


# =====================================================================
# hospital
# =====================================================================
class Hospital:
    def __init__(self, name: str, blocks: dict):
        self.name = name
        self.fid = name.encode()                   # file id (fid of the PDP tags)
        self.kp = pdp.keygen()                     # PDP secret / public key
        self.blocks = dict(blocks)                 # {block index: bytes}, the local data
        self.versions = {i: 0 for i in blocks}     # version of every block (incremented on updates)
        self.hashes = {i: hashlib.sha256(b).digest() for i, b in self.blocks.items()}   # content hashes h_i of registration

    def tag_all(self, pp: pdp.PublicParams) -> dict:
        """Tag all blocks (once, at registration; the tags are handed to the auditor)."""
        return {i: pdp.tag_block(pp, self.kp.sk, self.fid, i, self.versions[i], b) for i, b in self.blocks.items()}

    def commit(self, round_id: int, batch) -> commit.BatchCommitment:
        """Commit to the batch of the round before training (the leaves contain the registered h_i)."""
        return commit.commit_batch(self.name, round_id, batch, self.hashes)

    def prove(self, pp, chal):
        """Prove possession from the local data (KeyError if a challenged block was deleted, which counts as a failed verification)."""
        return pdp.gen_proof_local(pp, self.kp.pk, chal, self.blocks)

    def corrupt(self, fraction: float, rng: random.Random) -> list:
        """Simulate modified local data: change one byte in a random fraction of the blocks. Returns the indices of the changed blocks."""
        victims = rng.sample(sorted(self.blocks), max(1, round(fraction * len(self.blocks))))
        for i in victims:
            b = bytearray(self.blocks[i]); b[len(b) // 2] ^= 0xFF; self.blocks[i] = bytes(b)
        return victims


# =====================================================================
# auditor
# =====================================================================
@dataclass
class AuditRecord:
    """Record of the auditor for one hospital and round (logs and self-checks)."""
    client: str
    round_id: int
    commit_ok: bool
    c: int
    c_q: int
    trust: float
    integrity_ok: bool
    quality: float | None
    credential: credential.SignedCredential
    cache_hits: int = 0        # blocks of this round's quality sample found in the score cache
    cache_misses: int = 0      # blocks that need scoring


class TPA:
    def __init__(self, pp: pdp.PublicParams, quality_fn=None, policy_cfg: policy.PolicyConfig | None = None,
                 seed: int = 0, tpa_id: str = "TPA", block_scorer=None, aggregator=None):
        """Two ways of quality scoring:
          quality_fn(hospital, block indices) -> Q: score the sampled blocks directly (no cache)
          block_scorer(hospital, block index) -> record per block, aggregator(hospital, records) -> Q: score per block with caching
            (the same data are scored once; the cache key contains h_i of the commitment, see score_cache.py; preferred when block_scorer is given)
        """
        self.pp = pp
        self.kp = credential.tpa_keygen()          # signing key of the credentials
        self.quality_fn = quality_fn
        self.block_scorer, self.aggregator = block_scorer, aggregator
        self.cache = ScoreCache()
        self.policy = policy.AdaptivePolicy(policy_cfg, seed=seed)
        self.tpa_id = tpa_id
        self.pks, self.versions, self.tags = {}, {}, {}   # PDP public keys, version tables and tags of the hospitals (received at registration, fixed afterwards)

    def register(self, h: Hospital, tags: dict):
        self.pks[h.name] = h.kp.pk
        self.versions[h.name] = dict(h.versions)
        self.tags[h.name] = dict(tags)

    def audit_round(self, round_id: int, submissions: dict, hospitals: dict) -> dict:
        """submissions: {hospital: (committed root, batch indices, {index: h_i})}; hospitals: {hospital: Hospital} (communication channel)
        -> {hospital: AuditRecord}."""
        plans, jobs, names, commit_ok = {}, [], [], {}
        # steps 2 and 3: check the commitments, challenge according to the policy, let the hospitals prove
        for name, (root, batch, hashes) in submissions.items():
            commit_ok[name] = commit.recompute_root(name, round_id, batch, hashes) == root
            plans[name] = self.policy.plan(name, batch_size=len(set(batch)))
            if not commit_ok[name]:
                continue
            chal = pdp.make_challenge(round_id, name, batch, root, plans[name].c)
            try:
                proof = pdp.with_tpa_sigma(hospitals[name].prove(self.pp, chal), chal, self.tags[name])
            except KeyError:                       # a challenged block is no longer held by the hospital
                continue
            jobs.append(pdp.AuditJob(self.pks[name], name.encode(), chal, proof, self.versions[name]))
            names.append(name)
        # step 4: batch verification, locating failures
        integrity = {n: False for n in submissions}
        if jobs:
            if pdp.batch_verify(self.pp, jobs):
                integrity.update({n: True for n in names})
            else:
                failed = set(pdp.find_failed(self.pp, jobs))
                integrity.update({n: k not in failed for k, n in enumerate(names)})
        # steps 5 and 6: quality scoring, credential issuance, reputation update
        out = {}
        for name, (root, batch, hashes) in submissions.items():
            plan = plans[name]
            ok = commit_ok[name] and integrity[name]
            if not integrity[name]:
                self.cache.invalidate_client(name)     # PDP failure: the hospital's cache is invalidated
            q, hits, misses = None, 0, 0
            if ok and plan.c_q > 0:
                # the quality sample also uses fresh randomness of the auditor and is drawn only from the committed batch
                seed = hashlib.sha256(root + round_id.to_bytes(8, "big") + secrets.token_bytes(16)).digest()
                sample = random.Random(seed).sample(sorted(set(batch)), min(plan.c_q, len(set(batch))))
                if self.block_scorer is not None:
                    recs = []
                    for i in sample:
                        rec = self.cache.get(name, i, hashes[i])
                        if rec is None:
                            rec = self.block_scorer(name, i)
                            self.cache.put(name, i, hashes[i], rec)
                            misses += 1
                        else:
                            hits += 1
                        recs.append(rec)
                    q = float(self.aggregator(name, recs))
                else:
                    q = float(self.quality_fn(name, sample))
            cred = credential.Credential(self.tpa_id, name, round_id, root.hex(), ok, q, grade(q), round_id)
            sc = credential.issue(self.kp.sk, cred)
            self.policy.update(name, ok, q)
            out[name] = AuditRecord(name, round_id, commit_ok[name], plan.c, plan.c_q, plan.trust, ok, q, sc, hits, misses)
        return out


# =====================================================================
# federated server
# =====================================================================
@dataclass
class FederatedServer:
    tpa_pk: object
    smoother: QualitySmoother = field(default_factory=QualitySmoother)   # exponential smoothing of the signed quality scores (fs_weighting.py)
    key_fps: dict = field(default_factory=dict)   # {hospital: registered CKKS key fingerprint}; empty: not checked (simplified protocol without homomorphic scoring)

    def admit(self, round_id: int, roots: dict, creds: dict, n_examples: dict, penalties: dict | None = None) -> dict:
        """roots: commitment roots received by the server; creds: credentials handed in by the hospitals; penalties: consistency penalties of the server (optional)
        -> {hospital: (admitted, reason, weight)}. Weight = slices x max(smoothed quality score^2, 0.1)."""
        penalties = penalties or {}
        out = {}
        for name, root in roots.items():
            sc = creds.get(name)
            if sc is None:
                out[name] = (False, "no credential", 0.0)
                continue
            ok, why = credential.verify_credential(self.tpa_pk, sc, name, round_id, root, self.key_fps.get(name))
            if not ok:
                out[name] = (False, why, 0.0)          # rejected: not aggregated in this round, smoothed value not updated
                continue
            s = self.smoother.update(name, sc.cred.quality_score, penalties.get(name, 0.0))
            if s is None:
                out[name] = (False, "no certified quality score yet", 0.0)
                continue
            out[name] = (True, "ok", fs_weight(n_examples[name], s))
        return out

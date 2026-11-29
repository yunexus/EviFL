"""Complete audit with homomorphic scoring: the data stay at the hospital and are encrypted and scored on demand.
The auditor exposes only audit(hospital, round, commitment) -> credential.

Registration (once per hospital, HospitalNode.enroll)
  1 CKKS keys (the secret key stays at the hospital; the public key, the evaluation keys and the PDP-key signature on
    their fingerprint go to the auditor, which performs a key check).
  2 for every training slice x_i (raw 256x256x3 uint8): seed_i = HMAC(K, hospital, i) (K the hospital's secret seed key);
    c_i = Enc(pk, downsample(x_i); seed_i); h_i = H(c_i) is computed and c_i discarded at once (he/seeded.py: the same
    seed regenerates a byte-identical ciphertext later); the PDP tag sigma_i is computed on "raw slice + bit-packed
    label + random sectors" (one block per slice).
  3 dataset commitment R = Merkle( H("DLEAF", hospital, i, ver_i, h_i, label hash_i) ), published to auditor and server.
  4 the PDP tags are handed to the auditor (the hospital knows the PDP secret key, so the tags must be fixed at the
    auditor, see crypto/pdp.gen_proof_local).
  The auditor also receives the patient pseudonym of every slice (needed for per-patient modality completeness; no
  patient identity).

Internal flow of auditor.audit(hospital, round, commitment) (every step timed in AuditTrace)
  1 commit     the commitment contains the slice indices of the batch and their h_i; the auditor recomputes the Merkle
               root and checks it
  2 plan       adaptive policy: number of PDP blocks c and of scored slices c_q
  3 pdp        challenge c slices of the batch -> the hospital proves from its local raw slices (random masking) -> the
               auditor verifies with its stored tags; on failure a credential with integrity failure is issued and the
               hospital's score cache is cleared
  4 score      draw c_q of the slices verified by PDP in this round. Cache hits (key: hospital, index, h_i) are reused;
               for misses the hospital regenerates the ciphertexts with their seeds and attaches membership paths in R;
               the auditor checks H(c_i) = h_i and that (i, h_i) belongs to R, then scores homomorphically (parallel per
               slice, audit/parallel_score.py; byte-identical to slice-by-slice computation)
  5 quality    add the score ciphertexts of the drawn slices -> blinded identical replicas -> decryption by the hospital
               -> replica check -> unblinding -> means of the statistics
  6 modality   drawn slices only: per-patient sums of the score ciphertexts -> blinding and shuffling -> traps ->
               decryption by the hospital -> trap check, count of zeros. Re-examination: in some complete patients the
               contrast channels of border slices equal FLAIR (d = 0), so a patient drawn only with such slices would be
               misjudged; if a patient is judged to lack a sequence, up to recheck more slices of this patient are drawn
               from the batch (scored on demand as in step 4), added to the drawn ones and judged again; the
               re-examination decides. Extra slices are used only for the modality decision, not for the quality aggregate.
  7 credential quality score from the calibrated bounds + tolerance -> credential issued -> reputation updated
If any step detects cheating (inconsistent replicas or traps, ciphertexts inconsistent with the commitment), a
credential with integrity_ok = False is issued (rejected by the server) and the reputation is reset. A tampered
decryption (conclusive evidence) additionally stops auditing the hospital for the rest of the training: all its later
credentials have integrity_ok = False, i.e. it is no longer admitted (if only the current round were rejected, a cheater
could retry). Whether a later training run admits it again is up to the participation agreement of the consortium.
A PDP failure (local data modified or damaged) does not lead to exclusion.

Privacy note: since the blinding of the modality count is done by the auditor itself, the auditor learns whether each
drawn pseudonymised patient lacks a contrast-enhanced sequence (acquisition metadata, no image content); the
hospital-level completeness is unchanged.
"""
from __future__ import annotations

import hashlib
import random
import secrets
import struct
import time
from dataclasses import dataclass, field

import numpy as np

from audit.calibration import load_config, tolerant_bounds
from audit.messages import AuditTrace, Commitment, DecryptRequest, DecryptResponse
from audit.parallel_score import ScorePool
from audit.score_cache import ScoreCache
from crypto import commit, credential, pdp, policy
from he import blind, blind_count, keys
from he.circuit import (LABEL_PACK_SCALE, LABEL_SLOT0, LABEL_STATS, SIZE, HEContext, deploy_params, deserialize_ct,
                        pack_scale_vector, serialize_ct)
from he.seeded import slice_seed
from quality import downsample
from score import quality_score, ratios

def slice_input(image, mask=None):
    """One slice before encryption: (128,128,3) downsampled image; with labels a 4th channel = label 256 -> 128 by 2x2 means (label sub-score).
    Used for on-demand encryption at the hospital, parallel registration and the ciphertext-hash check of the replay, so the same slice gives a byte-identical ciphertext everywhere."""
    x = downsample(image, SIZE)
    if mask is None:
        return x
    from label_quality import pool_mask
    return np.concatenate([x, pool_mask(mask)[..., None]], axis=-1)


SLICE_BYTES = commit.PDP_BLOCK_BYTES  # one PDP block = raw slice + bit-packed label (+ random sectors)


def pack_slice(cts) -> bytes:
    """3 channel ciphertexts -> one byte string (each part prefixed by its 8-byte length)."""
    out = bytearray()
    for ct in cts:
        b = serialize_ct(ct)
        out += struct.pack(">Q", len(b)) + b
    return bytes(out)


def unpack_slice(b: bytes):
    cts, pos = [], 0
    while pos < len(b):
        (n,) = struct.unpack(">Q", b[pos:pos + 8])
        cts.append(deserialize_ct(b[pos + 8:pos + 8 + n]))
        pos += 8 + n
    return cts


def grade(q):
    return "-" if q is None else "A" if q >= 0.9 else "B" if q >= 0.6 else "C"


@dataclass
class Enrollment:
    """Registration package from the hospital to the auditor."""
    name: str
    pub: object                    # CKKS public-key view PublicHE
    key_reg: object                # PDP-key signature on the key fingerprint
    pdp_pk: object
    root: bytes                    # dataset commitment R
    tags: dict = field(repr=False)          # {slice index: PDP tag}
    patient_of: dict = field(repr=False)    # {slice index: patient pseudonym}
    times: dict = field(default_factory=dict)


@dataclass
class CiphertextReply:
    """Hospital -> auditor: ciphertexts regenerated on demand + membership paths in the dataset commitment."""
    idx: int
    ct: bytes = field(repr=False)
    path: list = field(repr=False)
    mask_h: bytes = b""            # label hash of the slice (part of the leaf of the dataset commitment, needed to check the path; reveals nothing about the label)


# =====================================================================
class HospitalNode:
    """Hospital: holds the local plaintext, the CKKS secret key, the PDP secret key and the seed key K."""

    def __init__(self, name: str, images, patients, he: HEContext | None = None, seed_key: bytes | None = None, masks=None,
                 pool=None):
        self.name = name
        self.pool = pool                             # audit/parallel_hospital.HospitalPool: registration and on-demand encryption in parallel per slice; None = one by one (byte-identical results)
        self.he = he or HEContext(**deploy_params())  # the hospital generates its keys (with noise flooding); the secret key never leaves the hospital
        self.images = images                         # (N,256,256,3) uint8, local raw slices
        self.masks = masks                           # (N,256,256) labels; if given, their hashes are written into the dataset commitment (needed by the replay)
        self.patients = np.asarray(patients)
        self.pdp_kp = pdp.keygen()
        self.seed_key = seed_key or secrets.token_bytes(32)
        self.cheat = None                            # tests: function that misreports decryptions
        self.local_override = {}                     # tests: {slice index: modified image}, simulates locally modified data
        self.mask_override = {}                      # tests: {slice index: modified label}, simulates labels modified locally after registration

    # ---- local data ----
    def image(self, i: int):
        return self.local_override.get(i, self.images[i])

    def mask(self, i: int):
        return self.mask_override.get(i, None if self.masks is None else self.masks[i])

    def block(self, i: int) -> bytes:
        """PDP block: local (current) slice + label."""
        return commit.pdp_block(self.image(i), self.mask(i), slice_seed(self.seed_key, self.name, i))

    def _reg_block(self, i: int) -> bytes:
        """Block tagged at registration: the registered raw slice + label."""
        return commit.pdp_block(self.images[i], None if self.masks is None else self.masks[i], slice_seed(self.seed_key, self.name, i))

    def ciphertext(self, i: int) -> bytes:
        """(Re-)encrypt slice i with its fixed seed: the same slice always gives a byte-identical ciphertext."""
        x = slice_input(self.image(i), self.mask(i))
        return pack_slice(self.he.encrypt_slice_seeded(x, slice_seed(self.seed_key, self.name, i)))

    # ---- registration ----
    def key_registration(self):
        pub = self.he.public()
        return pub, keys.sign_registration(self.pdp_kp.sk, self.name, pub.fingerprint)

    def _items(self, ids):
        return [(i, slice_input(self.image(i), self.mask(i)), slice_seed(self.seed_key, self.name, i)) for i in ids]

    def enroll(self, pp) -> Enrollment:
        n = len(self.images)
        t0 = time.perf_counter()
        if self.pool is None:
            self.hashes = {i: commit.ct_hash(self.ciphertext(i)) for i in range(n)}   # the ciphertext is discarded at once
        else:
            h = self.pool.encrypt(self.he, self._items(range(n)), hash_only=True)
            self.hashes = {i: h[i] for i in range(n)}
        t1 = time.perf_counter()
        if self.pool is None:
            tags = {i: pdp.tag_block(pp, self.pdp_kp.sk, self.name.encode(), i, 0, self._reg_block(i)) for i in range(n)}
        else:
            tb = self.pool.tags(SLICE_BYTES, self.pdp_kp.sk, self.name.encode(), [(i, self._reg_block(i)) for i in range(n)])
            tags = {i: pdp.g1_from_bytes(tb[i]) for i in range(n)}
        t2 = time.perf_counter()
        mh = None if self.masks is None else {i: commit.mask_hash(self.masks[i], slice_seed(self.seed_key, self.name, i))
                                              for i in range(len(self.images))}
        self.dataset = commit.commit_dataset(self.name, self.hashes, mh)
        pub, reg = self.key_registration()
        return Enrollment(self.name, pub, reg, self.pdp_kp.pk, self.dataset.root, tags,
                          {i: str(p) for i, p in enumerate(self.patients)},
                          {"encrypt_hash": t1 - t0, "pdp_tag": t2 - t1})

    # ---- every round ----
    def commit(self, round_id: int, slice_ids) -> Commitment:
        c = commit.commit_batch(self.name, round_id, slice_ids, self.hashes)
        return Commitment(self.name, round_id, c.root, c.indices, c.hashes)

    def prove(self, pp, chal):
        """PDP proof from the blocks formed by the local (current) raw slices and labels."""
        return pdp.gen_proof_local(pp, self.pdp_kp.pk, chal, {i: self.block(i) for i, _ in chal.items})

    def send_ciphertexts(self, ids) -> list:
        ids = list(ids)
        if self.pool is not None and "ciphertext" not in self.__dict__ and ids:    # one by one when the tests replaced the ciphertext (simulated ciphertext substitution)
            cts = self.pool.encrypt(self.he, self._items(ids), hash_only=False)
        else:
            cts = {i: self.ciphertext(i) for i in ids}
        return [CiphertextReply(i, cts[i], commit.dataset_proof(self.dataset, i),
                                self.dataset.mask_hashes[self.dataset.indices.index(i)]) for i in ids]

    def decrypt(self, req: DecryptRequest) -> DecryptResponse:
        if req.purpose == "label":
            vals = blind.hospital_decrypt(self.he, req.ciphertexts, n_slots=LABEL_SLOT0 + len(LABEL_STATS))
        else:
            mod = blind_count if req.purpose == "modality" else blind
            vals = mod.hospital_decrypt(self.he, req.ciphertexts)
        return DecryptResponse(self.cheat(req.purpose, vals) if self.cheat else vals)


# =====================================================================
class AuditService:
    """Auditor. Interface: audit(hospital, round, commitment) -> (signed credential, AuditTrace)."""

    def __init__(self, pp, policy_cfg: policy.PolicyConfig | None = None, n_traps: int = 4, seed: int = 0, recheck: int = 3,
                 scorer: ScorePool | None = None, label: bool = True):
        self.pp = pp
        # label sub-score: used when the hospital registered labels (4th ciphertext channel) and a calibration exists; label=False is the variant without it
        self.lcfg = None
        if label:
            from audit.label_calibration import CONFIG as _LCFG, load_label_config
            self.lcfg = load_label_config() if _LCFG.exists() else None
        self.scorer = scorer or ScorePool()    # parallel homomorphic scoring (numbers of processes and threads affect only the speed)
        self.kp = credential.tpa_keygen()
        self.policy = policy.AdaptivePolicy(policy_cfg, seed=seed)
        self.cache = ScoreCache()
        self.cfg = load_config()
        self.n_traps = n_traps
        self.recheck = recheck                 # slices drawn per patient for the modality re-examination (0 = no re-examination)
        self.rng = random.Random(seed)
        self.hospitals, self.trap_pool, self.enr = {}, {}, {}
        self.pub, self.key_fp = {}, {}
        self.excluded = {}                     # {hospital: (round, reason)}: tampered decryption detected; not admitted in the remaining rounds
        self.scored = {}                       # {hospital: scored slice indices} (including re-examination slices): given to the replay node, step 3b checks only these (audit/replay.py)
                                               # recorded separately instead of derived from the score cache: the cache is cleared on PDP failure, but these scores have already influenced quality scores

    def register(self, h: HospitalNode, enr: Enrollment, n_pool: int = 6):
        """Register a hospital: verify the signature on the CKKS fingerprint -> key check -> store the dataset commitment R and the PDP tags -> generate trap templates.
        h serves only as communication channel (decryption, proofs, ciphertexts); the auditor never reads plaintext of the hospital."""
        t0 = time.perf_counter()
        ok, why = keys.verify_registration(enr.pdp_pk, enr.key_reg, enr.pub)
        if not ok:
            raise ValueError(f"{enr.name}: key registration refused: {why}")
        dec = lambda cts: h.decrypt(DecryptRequest(enr.name, 0, "keycheck", cts)).values
        if not keys.key_check(enr.pub, dec, seed=self.rng.randrange(1 << 30)):
            raise ValueError(f"{enr.name}: key registration refused: key check failed (evaluation keys do not match the public key, or the hospital lacks the secret key)")
        name = enr.name
        self.hospitals[name], self.pub[name], self.key_fp[name], self.enr[name] = h, enr.pub, enr.key_reg.he_key_fp, enr
        self.trap_pool[name] = blind.make_trap_pool(enr.pub, n_pool, seed=self.rng.randrange(1 << 30))
        return time.perf_counter() - t0

    def _issue(self, name, round_id, root, ok, q):
        cred = credential.Credential("TPA", name, round_id, root.hex(), ok, q, grade(q), round_id, self.key_fp[name])
        self.policy.update(name, ok, q)
        return credential.issue(self.kp.sk, cred)

    def _fail(self, name, round_id, root, tr, why):
        tr.info["fail"] = why
        if why in ("quality traps", "modality traps"):
            self.excluded[name] = (round_id, why)
        return self._issue(name, round_id, root, False, None), tr

    def _records(self, name, ids, hash_of):
        """Score records of slices ids: cache hits are reused; for misses the hospital regenerates the ciphertexts with their seeds, the auditor checks H(c_i) = h_i and membership in R, then scores.
        Returns (records, number newly scored, ciphertext bytes received); None if a ciphertext is inconsistent with the commitment."""
        h, he, enr = self.hospitals[name], self.pub[name], self.enr[name]
        recs = {i: self.cache.get(name, i, hash_of[i]) for i in ids}
        need = [i for i in ids if recs[i] is None]
        reps = h.send_ciphertexts(need) if need else []
        for rep in reps:                                             # check all first, then score them together
            hi = hash_of[rep.idx]
            if commit.ct_hash(rep.ct) != hi or \
                    not commit.verify_dataset_membership(enr.root, name, rep.idx, hi, rep.path, rep.mask_h):
                return None
        for rep, rec in zip(reps, self.scorer.score(he, [rep.ct for rep in reps])):
            recs[rep.idx] = rec
            self.cache.put(name, rep.idx, hash_of[rep.idx], rec)
        return recs, len(need), sum(len(rep.ct) for rep in reps)

    def scored_slices(self, name: str) -> frozenset:
        """Indices of the hospital's slices scored so far (PublicContext.scored of the replay)."""
        return frozenset(self.scored.get(name, ()))

    def close(self):
        """Stop the scoring workers."""
        self.scorer.close()

    def _modality_flags(self, name, round_id, groups, recs):
        """Per group of slices (one patient): add the score ciphertexts -> blinding + traps + shuffling -> decryption by the hospital -> trap check. Returns (d_pre is 0, d_post is 0) per group, or None if a trap fails."""
        he = self.pub[name]
        pc = []
        for ids in groups:
            a = recs[ids[0]]
            for i in ids[1:]:
                a = he.cc.EvalAdd(a, recs[i])
            pc.append(a)
        mixed, traps, real_pos = blind_count.tpa_blind_mix_tracked(he, pc, self.n_traps, self.rng, self.trap_pool[name])
        resp = self.hospitals[name].decrypt(DecryptRequest(name, round_id, "modality", mixed))
        ok, flags = blind_count.tpa_check_and_flags(resp.values, traps, real_pos)
        return flags if ok else None

    def audit(self, name: str, round_id: int, cm: Commitment):
        h, he, enr = self.hospitals[name], self.pub[name], self.enr[name]   # he is a public-key view: the auditor can evaluate but not decrypt
        tr = AuditTrace(name, round_id)
        tick = time.perf_counter
        if name in self.excluded:                                    # cheating already detected by a trap / replica check: no more audits in this training
            r0, why0 = self.excluded[name]
            tr.info["fail"] = f"excluded since round {r0} ({why0})"
            return self._issue(name, round_id, cm.root, False, None), tr

        t = tick()                                                   # 1 commitment
        hash_of = dict(zip(cm.indices, cm.hashes))
        ok_commit = len(cm.hashes) == len(cm.indices) and \
            commit.recompute_root(name, round_id, cm.indices, hash_of) == cm.root
        tr.times["1 commit"] = tick() - t
        if not ok_commit:
            return self._fail(name, round_id, cm.root, tr, "commitment")

        t = tick()                                                   # 2 plan
        plan = self.policy.plan(name, batch_size=len(cm.indices))
        c_q = min(plan.c_q, len(cm.indices))
        tr.info.update(c=plan.c, c_q=c_q, trust=round(plan.trust, 3))
        tr.times["2 plan"] = tick() - t

        t = tick()                                                   # 3 PDP (the hospital proves from its local data, the auditor verifies with its stored tags)
        chal = pdp.make_challenge(round_id, name, cm.indices, cm.root, plan.c)
        proof = h.prove(self.pp, chal)
        tr.times["3a pdp prove(hospital)"] = tick() - t
        t = tick()
        ok_pdp = pdp.verify_with_tpa_tags(self.pp, enr.pdp_pk, name.encode(), chal, proof,
                                          {i: 0 for i, _ in chal.items}, enr.tags)
        tr.times["3b pdp verify"] = tick() - t
        if not ok_pdp:
            self.cache.invalidate_client(name)
            return self._fail(name, round_id, cm.root, tr, "pdp")

        q = None
        if c_q > 0:
            t = tick()                                               # 4 on-demand scoring (only slices verified by PDP)
            verified = sorted(i for i, _ in chal.items)
            seed = hashlib.sha256(cm.root + secrets.token_bytes(16)).digest()
            sample = sorted(random.Random(seed).sample(verified, min(c_q, len(verified))))
            got = self._records(name, sample, hash_of)
            if got is None:
                return self._fail(name, round_id, cm.root, tr, "ciphertext binding")
            recs, n_new, n_bytes = got
            self.scored.setdefault(name, set()).update(sample)
            patients = sorted({enr.patient_of[i] for i in sample})
            tr.info.update(sample=sample, patients=patients, scored_new=n_new, cache_hits=len(sample) - n_new,
                           ct_bytes_received=n_bytes, verified_slices=len(verified))
            tr.times["4 score"] = tick() - t

            t = tick()                                               # 5 quality aggregate: blinding + replicas + decryption by the hospital
            acc = recs[sample[0]]
            for i in sample[1:]:
                acc = he.cc.EvalAdd(acc, recs[i])
            cts, items = blind.prepare_copies(he, acc, self.n_traps, self.rng, tag=name)   # identical replicas instead of fake-slice traps (he/blind.py)
            resp = h.decrypt(DecryptRequest(name, round_id, "quality", cts))
            ok_q, res = blind.verify_copies(resp.values, items)
            tr.times["5 quality decrypt"] = tick() - t
            if not ok_q:
                return self._fail(name, round_id, cm.root, tr, "quality traps")
            mean = res[name] / len(sample)

            t = tick()                                               # 6 modality count: drawn slices only, per-patient sums -> blinding and shuffling -> traps -> decryption by the hospital
            groups = {p: [i for i in sample if enr.patient_of[i] == p] for p in patients}
            flags = self._modality_flags(name, round_id, [groups[p] for p in patients], recs)
            if flags is None:
                return self._fail(name, round_id, cm.root, tr, "modality traps")
            flags = dict(zip(patients, flags))
            suspect = [p for p in patients if any(flags[p])]
            extra = {}
            if suspect and self.recheck > 0:                         # 6b re-examination: draw more slices of this patient
                taken = set(sample)
                for p in suspect:
                    pool = [i for i in cm.indices if enr.patient_of[i] == p and i not in taken]
                    extra[p] = sorted(self.rng.sample(pool, min(self.recheck, len(pool))))
                extra = {p: v for p, v in extra.items() if v}
            if extra:
                got = self._records(name, [i for v in extra.values() for i in v], hash_of)
                if got is None:
                    return self._fail(name, round_id, cm.root, tr, "ciphertext binding")
                recs.update(got[0])
                self.scored.setdefault(name, set()).update(i for v in extra.values() for i in v)
                tr.info.update(scored_new=tr.info["scored_new"] + got[1], ct_bytes_received=tr.info["ct_bytes_received"] + got[2])
                rp = sorted(extra)
                f2 = self._modality_flags(name, round_id, [groups[p] + extra[p] for p in rp], recs)
                if f2 is None:
                    return self._fail(name, round_id, cm.root, tr, "modality traps")
                flags.update(zip(rp, f2))
            tr.info.update(modality_suspect=suspect, modality_recheck={p: v for p, v in extra.items()},
                           modality_recheck_new=0 if not extra else got[1])
            tr.times["6 modality count"] = tick() - t
            comp = blind_count.completeness_from_count(sum(sum(f) for f in flags.values()), len(patients))

            t = tick()                                               # 7 quality score
            ref = tolerant_bounds(self.cfg, len(sample))
            q = float(quality_score(ratios(mean[0], mean[1], mean[2], mean[3]), ref, comp)[0])
            tr.info.update(stats=[float(v) for v in mean[:4]], completeness=comp, Q=q)
            tr.times["7 quality score"] = tick() - t

            if self.lcfg is not None and h.masks is not None:        # 7b label sub-score: aggregate ciphertext of the same c_q slices (slots 6..9) -> identical replicas -> decryption by the hospital
                from label_quality import label_score
                t = tick()
                acc = recs[sample[0]]
                for i in sample[1:]:
                    acc = he.cc.EvalAdd(acc, recs[i])
                cts, items = blind.prepare_copies(he, acc, self.n_traps, self.rng, tag=name)
                resp = h.decrypt(DecryptRequest(name, round_id, "label", cts))
                scale = np.concatenate([pack_scale_vector(), [LABEL_PACK_SCALE[k] for k in LABEL_STATS]])
                ok_l, res = blind.verify_copies(resp.values, items, scale=scale)
                if not ok_l:
                    return self._fail(name, round_id, cm.root, tr, "label copies")
                sums = {k: float(res[name][LABEL_SLOT0 + j]) for j, k in enumerate(LABEL_STATS)}
                q_lab = label_score(sums, self.lcfg, len(sample))
                q = min(q, comp * q_lab)
                tr.info.update(label_sums=sums, q_lab=q_lab, Q=q)
                tr.times["7b label score"] = tick() - t

        t = tick()
        sc = self._issue(name, round_id, cm.root, True, q)
        tr.times["8 credential"] = tick() - t
        return sc, tr

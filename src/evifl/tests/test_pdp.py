"""Correctness and attack tests of crypto/pdp.py. Run: python -m pytest tests/test_pdp.py -v

Each test simulates one possible cheat or fault of the CSP and checks that PDP detects it (or, by design, does not).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from crypto import pdp  # noqa: E402

BLOCK_BYTES = 2048      # small blocks keep the tests fast
N_BLOCKS = 40
ROOT = b"\x11" * 32     # stands in for the Merkle root of this round's training batch


class Hospital:
    """File outsourced by a hospital to the CSP: data blocks + tags."""

    def __init__(self, pp, name, seed):
        self.kp = pdp.keygen()
        self.fid = name.encode()
        self.name = name
        rnd = __import__("random").Random(seed)
        self.blocks = {i: bytes(rnd.getrandbits(8) for _ in range(BLOCK_BYTES)) for i in range(N_BLOCKS)}
        self.versions = {i: 0 for i in range(N_BLOCKS)}
        self.tags = {i: pdp.tag_block(pp, self.kp.sk, self.fid, i, 0, b) for i, b in self.blocks.items()}

    def challenge(self, round_id=1, c=10, nonce=b"n" * 16):
        return pdp.make_challenge(round_id, self.name, range(N_BLOCKS), ROOT, c, nonce)

    def prove(self, pp, chal, blocks=None, tags=None):
        return pdp.gen_proof(pp, self.kp.pk, chal, blocks or self.blocks, tags or self.tags)

    def check(self, pp, chal, proof):
        return pdp.verify(pp, self.kp.pk, self.fid, chal, proof, self.versions)


@pytest.fixture(scope="module")
def pp():
    return pdp.setup(BLOCK_BYTES)


@pytest.fixture(scope="module")
def hosp(pp):
    return Hospital(pp, "HT", seed=1)


def test_hash_to_g1_is_in_subgroup_and_deterministic():
    p1 = pdp.hash_to_g1(b"abc", b"t")
    assert p1 == pdp.hash_to_g1(b"abc", b"t")
    assert p1 != pdp.hash_to_g1(b"abd", b"t")
    assert p1 != pdp.G1.identity()
    # checked deserialization accepts only points in the prime-order subgroup
    assert pdp.g1_from_bytes(p1.to_compressed_bytes()) == p1


def test_honest_proof_verifies(pp, hosp):
    chal = hosp.challenge()
    assert hosp.check(pp, chal, hosp.prove(pp, chal))


def test_tampered_challenged_block_is_detected(pp, hosp):
    chal = hosp.challenge()
    victim = chal.items[0][0]
    blocks = dict(hosp.blocks)
    blocks[victim] = bytes([blocks[victim][0] ^ 1]) + blocks[victim][1:]   # change 1 bit only
    assert not hosp.check(pp, chal, hosp.prove(pp, chal, blocks=blocks))


def test_tampering_outside_the_sample_is_not_seen(pp, hosp):
    """PDP is probabilistic: only the drawn blocks are checked, and changes to blocks that are not drawn go undetected."""
    chal = hosp.challenge()
    sampled = {i for i, _ in chal.items}
    victim = next(i for i in range(N_BLOCKS) if i not in sampled)
    blocks = dict(hosp.blocks)
    blocks[victim] = b"\x00" * BLOCK_BYTES
    assert hosp.check(pp, chal, hosp.prove(pp, chal, blocks=blocks))


def test_deleted_block_cannot_be_proven(pp, hosp):
    chal = hosp.challenge()
    victim = chal.items[0][0]
    blocks = {i: b for i, b in hosp.blocks.items() if i != victim}
    with pytest.raises(KeyError):
        hosp.prove(pp, chal, blocks=blocks)
    blocks[victim] = b"\x00" * BLOCK_BYTES                       # the CSP guesses the lost content
    assert not hosp.check(pp, chal, hosp.prove(pp, chal, blocks=blocks))


def test_block_substitution_is_detected(pp, hosp):
    """The CSP passes off another block with its (valid) tag as the lost block."""
    chal = hosp.challenge()
    victim = chal.items[0][0]
    other = next(i for i in range(N_BLOCKS) if i != victim)
    blocks, tags = dict(hosp.blocks), dict(hosp.tags)
    blocks[victim], tags[victim] = hosp.blocks[other], hosp.tags[other]
    assert not hosp.check(pp, chal, hosp.prove(pp, chal, blocks=blocks, tags=tags))


def test_replayed_proof_from_previous_round_fails(pp, hosp):
    old = hosp.challenge(round_id=1, nonce=b"a" * 16)
    proof = hosp.prove(pp, old)
    new = hosp.challenge(round_id=2, nonce=b"b" * 16)
    assert not hosp.check(pp, new, proof)


def test_same_round_new_nonce_gives_new_sample(hosp):
    a = hosp.challenge(nonce=b"a" * 16)
    b = hosp.challenge(nonce=b"b" * 16)
    assert a.items != b.items


def test_stale_version_is_detected(pp):
    h = Hospital(pp, "CS", seed=2)
    # the hospital updates block 3 to version 1 and publishes the new version number
    new_block = b"\x42" * BLOCK_BYTES
    h.versions[3] = 1
    good_blocks, good_tags = dict(h.blocks), dict(h.tags)
    good_blocks[3] = new_block
    good_tags[3] = pdp.tag_block(pp, h.kp.sk, h.fid, 3, 1, new_block)
    chal = pdp.make_challenge(1, h.name, [3, 4, 5], ROOT, 3, b"v" * 16)
    assert h.check(pp, chal, h.prove(pp, chal, good_blocks, good_tags))
    # the CSP still serves the old block and old tag
    assert not h.check(pp, chal, h.prove(pp, chal, h.blocks, h.tags))


def test_wrong_public_key_fails(pp, hosp):
    other = Hospital(pp, "DU", seed=3)
    chal = hosp.challenge()
    proof = hosp.prove(pp, chal)
    assert not pdp.verify(pp, other.kp.pk, hosp.fid, chal, proof, hosp.versions)


def test_blinding_randomizes_mu(pp, hosp):
    """Two proofs for the same challenge: mu' differs but both are valid (the TPA sees randomly masked values and learns nothing about the data)."""
    chal = hosp.challenge()
    p1, p2 = hosp.prove(pp, chal), hosp.prove(pp, chal)
    assert p1.mu != p2.mu and p1.R != p2.R
    assert hosp.check(pp, chal, p1) and hosp.check(pp, chal, p2)


def test_batch_verify(pp):
    hs = [Hospital(pp, n, seed=10 + k) for k, n in enumerate(["CS", "DU", "FG", "HT"])]
    jobs = []
    for h in hs:
        chal = h.challenge(c=8)
        jobs.append(pdp.AuditJob(h.kp.pk, h.fid, chal, h.prove(pp, chal), h.versions))
    assert pdp.batch_verify(pp, jobs)

    # drawn block of hospital 2 tampered -> batch verification fails and identifies the hospital
    h = hs[2]
    chal = jobs[2].chal
    blocks = dict(h.blocks)
    blocks[chal.items[0][0]] = b"\x00" * BLOCK_BYTES
    jobs[2] = pdp.AuditJob(h.kp.pk, h.fid, chal, h.prove(pp, chal, blocks=blocks), h.versions)
    assert not pdp.batch_verify(pp, jobs)
    assert pdp.find_failed(pp, jobs) == [2]


def test_batch_rejects_cross_hospital_cancellation(pp):
    """The CSP tampers with sigma of hospital 0 and cancels the error in sigma of hospital 1.

    Each proof fails on its own; an unweighted batch check would still pass because sum gamma_k sigma_k is unchanged.
    batch_verify uses random weights and must reject (this test failed before the fix, reproducing the flaw).
    """
    hs = [Hospital(pp, n, seed=30 + k) for k, n in enumerate(["CS", "DU"])]
    jobs = []
    for h in hs:
        chal = h.challenge(c=6)
        jobs.append(pdp.AuditJob(h.kp.pk, h.fid, chal, h.prove(pp, chal), h.versions))
    g0 = pdp._gamma(jobs[0].proof.R, jobs[0].chal)
    g1 = pdp._gamma(jobs[1].proof.R, jobs[1].chal)
    delta = pdp.hash_to_g1(b"attack", b"t")
    k = g0 * pow(g1, -1, pdp.R_ORDER) % pdp.R_ORDER          # gamma_0 / gamma_1 (division modulo r)
    p0, p1 = jobs[0].proof, jobs[1].proof
    bad0 = pdp.Proof(sigma=p0.sigma + delta, mu=p0.mu, R=p0.R)
    bad1 = pdp.Proof(sigma=p1.sigma - delta * pdp.Scalar(k), mu=p1.mu, R=p1.R)
    jobs = [pdp.AuditJob(j.pk, j.fid, j.chal, p, j.versions) for j, p in zip(jobs, [bad0, bad1])]
    assert pdp.find_failed(pp, jobs) == [0, 1]       # each proof fails on its own
    assert not pdp.batch_verify(pp, jobs)            # ... so the batch verification must reject as well


# ---------------------------------------------------------------- proofs generated locally by the hospital, tags kept by the TPA
def test_local_proof_verifies_with_tpa_tags(pp, hosp):
    chal = hosp.challenge(c=12)
    proof = pdp.gen_proof_local(pp, hosp.kp.pk, chal, hosp.blocks)
    assert proof.sigma == pdp.G1.identity()                                   # the proof contains no tag part
    assert pdp.verify_with_tpa_tags(pp, hosp.kp.pk, hosp.fid, chal, proof, hosp.versions, hosp.tags)
    assert not pdp.verify(pp, hosp.kp.pk, hosp.fid, chal, proof, hosp.versions)   # cannot be verified without the TPA's tags


def test_hospital_with_private_key_cannot_forge(pp, hosp):
    """The hospital knows the secret key: changes the data + re-tags + proves with the new tags. The old verification (tags supplied by the prover) passes, the verification with the TPA's tags fails."""
    chal = hosp.challenge(c=12)
    fake = {i: bytes(BLOCK_BYTES) for i in hosp.blocks}
    fake_tags = {i: pdp.tag_block(pp, hosp.kp.sk, hosp.fid, i, 0, b) for i, b in fake.items()}
    forged = pdp.gen_proof(pp, hosp.kp.pk, chal, fake, fake_tags)
    assert hosp.check(pp, chal, forged)
    assert not pdp.verify_with_tpa_tags(pp, hosp.kp.pk, hosp.fid, chal, forged, hosp.versions, hosp.tags)
    local = pdp.gen_proof_local(pp, hosp.kp.pk, chal, fake)
    assert not pdp.verify_with_tpa_tags(pp, hosp.kp.pk, hosp.fid, chal, local, hosp.versions, hosp.tags)


def test_unknown_block_in_challenge_fails(pp, hosp):
    chal = hosp.challenge(c=12)
    tags = dict(hosp.tags)
    del tags[chal.items[0][0]]
    proof = pdp.gen_proof_local(pp, hosp.kp.pk, chal, hosp.blocks)
    assert not pdp.verify_with_tpa_tags(pp, hosp.kp.pk, hosp.fid, chal, proof, hosp.versions, tags)


def test_verify_plain_blocks(pp, hosp):
    """The trusted execution environment, given the plaintext, checks all blocks against the TPA's tags at once: unchanged passes; a changed bit, a swapped block or a missing tag fails."""
    assert pdp.verify_plain_blocks(pp, hosp.kp.pk, hosp.fid, hosp.blocks, hosp.tags, hosp.versions)
    b = dict(hosp.blocks)
    x = bytearray(b[7]); x[3] ^= 1; b[7] = bytes(x)
    assert not pdp.verify_plain_blocks(pp, hosp.kp.pk, hosp.fid, b, hosp.tags, hosp.versions)
    b = dict(hosp.blocks); b[3], b[4] = b[4], b[3]
    assert not pdp.verify_plain_blocks(pp, hosp.kp.pk, hosp.fid, b, hosp.tags, hosp.versions)
    tags = dict(hosp.tags); del tags[5]
    assert not pdp.verify_plain_blocks(pp, hosp.kp.pk, hosp.fid, hosp.blocks, tags, hosp.versions)

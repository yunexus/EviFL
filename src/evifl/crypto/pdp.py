"""PDP (provable data possession): privacy-preserving, publicly verifiable remote data-integrity auditing on BLS12-381.

Idea: an auditor wants to confirm that stored data have been neither deleted nor modified without downloading them.
  1. before storing, each data block receives a tag (a signature with the owner's secret key);
  2. in every audit the auditor challenges c randomly chosen blocks;
  3. the prover computes a short proof from these c blocks;
  4. the auditor verifies the proof with the public key only; it passes only if data and tags match.
If any challenged block was changed or lost, the proof fails. With a corrupted fraction rho, a challenge of c blocks
detects the corruption with probability 1 - (1 - rho)^c (about 99% for rho = 1%, c = 460).

Construction: Shacham-Waters compact proofs of retrievability (publicly verifiable, each block split into s sectors)
with the random masking of Wang et al. ("Privacy-Preserving Public Auditing for Secure Cloud Storage", IEEE TC 2013):
the linear combination of the data in the proof is masked, so the auditor learns nothing about the data content.
Asymmetric (Type-3) pairing e: G1 x G2 -> GT.

Roles in EviFL (data stay at the hospital): the hospital generates its keys (keygen), tags its blocks at registration
(tag_block) and hands the tags to the auditor; in every round the hospital proves possession from its local data with
gen_proof_local (without sigma), and the auditor verifies with the tags it stores (verify_with_tpa_tags). gen_proof is
the classic version where the storage provider holds the tags. One block per slice: raw slice + bit-packed label +
two random sectors (see crypto/commit.py:pdp_block).

Formulas (additive notation in G1/G2, multiplicative in GT):
  tag      sigma_i = x * ( H(fid, i, ver_i) + sum_j m_ij * u_j )      x = hospital secret key, m_ij = sector j of block i
  proof    sigma   = sum_{i in I} nu_i * sigma_i
           mu_j    = sum_{i in I} nu_i * m_ij                (mod r)
           R       = e( sum_j r_j * u_j , v ),  gamma = h(R, chal)    r_j = random masks of the prover
           mu'_j   = r_j + gamma * mu_j                      (mod r)
  verify   R * e(gamma * sigma, g2) == e( gamma * sum nu_i H_i + sum_j mu'_j u_j , v )
"""
from __future__ import annotations

import functools
import hashlib
import random
import secrets
from dataclasses import dataclass, field

import py_arkworks_bls12381 as bls

G1, G2, Scalar, GT = bls.G1Point, bls.G2Point, bls.Scalar, bls.GT

# BLS12-381 constants: group order r, base-field prime p, cofactor of G1
R_ORDER = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
P_FIELD = int(
    "1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab", 16
)
G1_COFACTOR = 0x396C8C005555E1568C00AAAB0000AAAB

SECTOR_BYTES = 31  # 31-byte sectors < 2^248 < r, so every sector is a valid scalar
DST = b"FL-AUDIT-PDP-v1"   # domain-separation tag: hashes of this protocol differ from hashes used for other purposes

G1_GEN = G1()   # generator of G1
G2_GEN = G2()   # generator of G2


# --------------------------------------------------------------------------- helpers
def _enc(*parts) -> bytes:
    """Unambiguous encoding: each part is prefixed by its 4-byte length, so ("ab","c") and ("a","bc") differ."""
    out = bytearray()
    for p in parts:
        if isinstance(p, int):
            p = p.to_bytes(8, "big")
        elif isinstance(p, str):
            p = p.encode()
        out += len(p).to_bytes(4, "big") + p
    return bytes(out)


def _sc(v: int) -> Scalar:
    """Integer modulo r as a Scalar of the library."""
    return Scalar(v % R_ORDER)


def hash_to_g1(msg: bytes, tag: bytes) -> G1:
    """Hash an arbitrary byte string to a point of the prime-order subgroup of G1 (used as a random oracle).

    The hash value is used as x coordinate and the curve equation is solved (on failure a counter is incremented and the
    hash recomputed); the point is then multiplied by the cofactor to move it into the prime-order subgroup. All inputs
    are public (block ids, generator labels), so no constant-time implementation is needed.
    """
    ctr = 0
    while True:
        d = hashlib.sha512(_enc(DST, tag, ctr, msg)).digest()
        x = int.from_bytes(d, "big") % P_FIELD
        buf = bytearray(x.to_bytes(48, "big"))
        buf[0] |= 0x80 | (0x20 if d[-1] & 1 else 0)  # compression flag + sign bit of y
        ctr += 1
        try:
            pt = G1.from_compressed_bytes_unchecked(bytes(buf))  # on the curve, but not necessarily in the subgroup
        except Exception:
            continue  # no curve point with this x
        q = pt * Scalar(G1_COFACTOR)
        if q != G1.identity():
            return q


def hash_to_scalar(*parts) -> int:
    """Hash several parts to an integer modulo r."""
    return int.from_bytes(hashlib.sha512(_enc(DST, *parts)).digest(), "big") % R_ORDER


def to_sectors(block: bytes, s: int) -> list[int]:
    """Split a data block into s sectors of 31 bytes, each read as an integer (zero padded)."""
    if len(block) > s * SECTOR_BYTES:
        raise ValueError(f"block of {len(block)} bytes exceeds {s} sectors x {SECTOR_BYTES} bytes")
    padded = block + b"\x00" * (s * SECTOR_BYTES - len(block))
    return [int.from_bytes(padded[j * SECTOR_BYTES:(j + 1) * SECTOR_BYTES], "little") for j in range(s)]


def sectors_needed(block_bytes: int) -> int:
    """Number of sectors of a block (rounded up)."""
    return -(-block_bytes // SECTOR_BYTES)


# --------------------------------------------------------------------------- public parameters / keys
@dataclass(frozen=True)
class PublicParams:
    s: int                 # sectors per block
    u: tuple               # s generators of G1 with unknown mutual discrete logarithms (obtained by hashing)


def setup(block_bytes: int) -> PublicParams:
    """Public parameters for a block size: number of sectors s and s independent generators u_j."""
    s = sectors_needed(block_bytes)
    u = tuple(hash_to_g1(j.to_bytes(4, "big"), b"u") for j in range(s))
    return PublicParams(s=s, u=u)


@dataclass(frozen=True)
class KeyPair:
    sk: int                # secret key x (known only to the hospital)
    pk: G2                 # public key v = x * g2 (given to the auditor)


def keygen() -> KeyPair:
    """Hospital key pair: the secret key is a random integer in [1, r-1]."""
    x = secrets.randbelow(R_ORDER - 1) + 1
    return KeyPair(sk=x, pk=G2_GEN * Scalar(x))


@functools.lru_cache(maxsize=1 << 17)
def block_id_point(fid: bytes, idx: int, ver: int) -> G1:
    """H(fid, i, ver): G1 point of file id + block index + version.

    Public and deterministic, so the auditor can cache it across rounds (block_id_point.cache_clear() when measuring cold-start verification).
    It includes the version: after a block is updated, the old block with its old tag fails verification.
    """
    return hash_to_g1(_enc(fid, idx, ver), b"H")


# --------------------------------------------------------------------------- hospital: tagging
def tag_block(pp: PublicParams, sk: int, fid: bytes, idx: int, ver: int, block: bytes) -> G1:
    """sigma_i = x * ( H(fid, i, ver) + sum_j m_ij * u_j ): tag a block with the secret key."""
    m = to_sectors(block, pp.s)
    base = G1.multiexp_unchecked([block_id_point(fid, idx, ver), *pp.u], [Scalar(1), *map(Scalar, m)])
    return base * Scalar(sk)


# --------------------------------------------------------------------------- auditor: challenge
@dataclass(frozen=True)
class Challenge:
    round_id: int
    client_id: str
    commit_root: bytes     # Merkle root of the training batch of the round (training-aware auditing: challenge only data declared for training)
    nonce: bytes           # fresh random number of the auditor, so that answers cannot be prepared in advance
    items: tuple           # ((block idx, coefficient nu), ...)

    def context(self) -> bytes:
        """Encode the identity of the challenge and mix it into the hash of gamma: a proof of one round cannot be used in another."""
        return _enc(self.round_id, self.client_id, self.commit_root, self.nonce)


def make_challenge(round_id: int, client_id: str, batch_indices, commit_root: bytes, c: int,
                   nonce: bytes | None = None) -> Challenge:
    """Draw c blocks from the committed training batch, each with a coefficient nu_i in [1, 2^128).

    All randomness is derived from (round, hospital, root, nonce): anyone can recompute the challenge, and a proof
    cannot be reused in another round. The auditor must first check that batch_indices match commit_root.
    """
    nonce = nonce if nonce is not None else secrets.token_bytes(16)
    seed = hashlib.sha256(_enc(b"CHAL", round_id, client_id, commit_root, nonce)).digest()
    pool = sorted(set(batch_indices))
    picked = sorted(random.Random(seed).sample(pool, min(c, len(pool))))
    items = tuple(
        (i, (int.from_bytes(hashlib.sha256(seed + i.to_bytes(8, "big")).digest()[:16], "big") or 1))
        for i in picked
    )
    return Challenge(round_id, client_id, commit_root, nonce, items)


# --------------------------------------------------------------------------- prover: proof
@dataclass(frozen=True)
class Proof:
    sigma: G1              # linear combination of the tags of the challenged blocks
    mu: tuple              # masked linear combination of the data mu'_j, j = 1..s
    R: GT                  # commitment to the masks


def _gamma(R: GT, chal: Challenge) -> int:
    """gamma = h(R, challenge): determined by the prover's mask commitment and the challenge together, so the prover cannot steer it."""
    return hash_to_scalar(b"gamma", str(R), chal.context()) or 1


def gen_proof(pp: PublicParams, pk: G2, chal: Challenge, blocks: dict, tags: dict) -> Proof:
    """blocks[idx] -> data bytes, tags[idx] -> G1 tag. KeyError if a challenged block is missing."""
    mu_blind, R = _masked_mu(pp, pk, chal, blocks)
    return Proof(sigma=tpa_sigma(chal, tags), mu=mu_blind, R=R)


def gen_proof_local(pp: PublicParams, pk: G2, chal: Challenge, blocks: dict) -> Proof:
    """EviFL: the data stay at the hospital, which proves possession itself. The proof contains no tag part (sigma is the identity);
    sigma is computed by the auditor from the tags it received at registration (verify_with_tpa_tags).

    Why: the hospital knows the PDP secret key; if it supplied sigma, it could re-tag modified data and produce a
    passing proof. With the tags fixed at the auditor, sigma refers to the original data, and the hospital must give
    the mu of the original data to pass (tests/test_pdp.py checks that knowing the secret key does not help to forge).
    """
    mu_blind, R = _masked_mu(pp, pk, chal, blocks)
    return Proof(sigma=G1.identity(), mu=mu_blind, R=R)


def tpa_sigma(chal: Challenge, tags: dict) -> G1:
    """sigma = sum nu_i * sigma_i: linear combination of the tags of the challenged blocks with the challenge coefficients."""
    return G1.multiexp_unchecked([tags[i] for i, _ in chal.items], [Scalar(nu) for _, nu in chal.items])


def _masked_mu(pp: PublicParams, pk: G2, chal: Challenge, blocks: dict):
    # mu_j = sum nu_i * m_ij: linear combination of the challenged data (exact Python integer accumulation first)
    mu = [0] * pp.s
    for i, nu in chal.items:
        mu = [a + nu * b for a, b in zip(mu, to_sectors(blocks[i], pp.s))]

    # random masking: mu'_j = r_j + gamma * mu_j; the auditor sees values hidden by random numbers and learns nothing about the data
    r = [secrets.randbelow(R_ORDER) for _ in range(pp.s)]
    R = GT.pairing(G1.multiexp_unchecked(list(pp.u), [Scalar(x) for x in r]), pk)
    g = _gamma(R, chal)
    mu_blind = tuple((rj + g * mj) % R_ORDER for rj, mj in zip(r, mu))
    return mu_blind, R


# --------------------------------------------------------------------------- auditor: verification
def _rhs_point(pp: PublicParams, fid: bytes, chal: Challenge, versions: dict, mu, g: int) -> G1:
    """G1 point on the right-hand side of the verification equation: gamma * sum nu_i H_i + sum_j mu'_j u_j (one multi-scalar multiplication)."""
    pts = [block_id_point(fid, i, versions[i]) for i, _ in chal.items] + list(pp.u)
    scs = [_sc(nu * g) for _, nu in chal.items] + [Scalar(m) for m in mu]
    return G1.multiexp_unchecked(pts, scs)


def verify(pp: PublicParams, pk: G2, fid: bytes, chal: Challenge, proof: Proof, versions: dict) -> bool:
    """Verification of one hospital: R * e(gamma * sigma, g2) == e(right-hand point, v). versions[idx] is the current version published by the hospital."""
    if len(proof.mu) != pp.s:
        return False
    g = _gamma(proof.R, chal)
    lhs = proof.R * GT.pairing(proof.sigma * _sc(g), G2_GEN)
    rhs = GT.pairing(_rhs_point(pp, fid, chal, versions, proof.mu, g), pk)
    return lhs == rhs


def with_tpa_sigma(proof: Proof, chal: Challenge, tpa_tags: dict) -> Proof:
    """Replace sigma in the proof by the value the auditor computes from its own stored tags (the sigma submitted by the hospital is never used)."""
    return Proof(sigma=tpa_sigma(chal, tpa_tags), mu=proof.mu, R=proof.R)


def verify_with_tpa_tags(pp: PublicParams, pk: G2, fid: bytes, chal: Challenge, proof: Proof, versions: dict,
                         tpa_tags: dict) -> bool:
    """Verification with the auditor's tags: sigma is computed from the stored tags; fails if a challenged block has no stored tag."""
    if any(i not in tpa_tags for i, _ in chal.items):
        return False
    return verify(pp, pk, fid, chal, with_tpa_sigma(proof, chal, tpa_tags), versions)


def verify_plain_blocks(pp: PublicParams, pk: G2, fid: bytes, blocks: dict, tags: dict, versions: dict) -> bool:
    """With the plaintext at hand (before the replay), check all blocks against the auditor's tags at once: random coefficients nu_i and one pairing check,
        e( sum nu_i sigma_i , g2 ) == e( sum nu_i H_i + sum_j (sum nu_i m_ij) u_j , v )
    If any block does not match its tag, the equation holds with probability about 2^-128 (nu_i are chosen here and unknown to the submitter)."""
    idx = sorted(blocks)
    if not idx or any(i not in tags for i in idx):
        return False
    nus = [secrets.randbits(128) | 1 for _ in idx]
    sigma = G1.multiexp_unchecked([tags[i] for i in idx], [Scalar(nu) for nu in nus])
    mu = [0] * pp.s
    for i, nu in zip(idx, nus):
        mu = [a + nu * b for a, b in zip(mu, to_sectors(blocks[i], pp.s))]
    pts = [block_id_point(fid, i, versions[i]) for i in idx] + list(pp.u)
    scs = [Scalar(nu) for nu in nus] + [_sc(m) for m in mu]
    return GT.pairing(sigma, G2_GEN) == GT.pairing(G1.multiexp_unchecked(pts, scs), pk)


@dataclass
class AuditJob:
    """Audit task of one hospital in a round: public key, file id, challenge, proof, version table."""
    pk: G2
    fid: bytes
    chal: Challenge
    proof: Proof
    versions: dict = field(repr=False)


BATCH_WEIGHT_BITS = 64   # bit length of the random weights of batch verification: a cheat passes with probability about 2^-64


def _gt_pow(x: GT, e: int) -> GT:
    """Power x^e in GT by square-and-multiply (the library offers multiplication in GT but no exponentiation)."""
    out = GT.one()
    while e:
        if e & 1:
            out = out * x
        x = x * x
        e >>= 1
    return out


def batch_verify(pp: PublicParams, jobs: list, weights: list | None = None) -> bool:
    """Check K hospitals at once: K+1 pairings instead of 2K (Wang et al., IEEE TC 2013), with a small-exponent test
    (Bellare-Garay-Rabin 1998):

        prod_k R_k^{w_k} * e( sum_k w_k gamma_k sigma_k , g2 ) == prod_k e( w_k X_k , pk_k )

    w_k are random 64-bit weights chosen by the auditor after receiving the proofs. Without them, an error in the sigma of
    one hospital could be cancelled in the sigma of another: two individually failing proofs would pass the batch check
    (tests/test_pdp.py reproduces this attack); with the weights such a cheat succeeds with probability about 2^-64.
    The weights argument is for tests only.

    With many sectors per block (s = 6609 for slice + label), the time is dominated by the multi-scalar multiplication
    in _rhs_point, so the pairings saved by batching matter little (about the same time as one-by-one for 4 hospitals).
    """
    if not jobs or any(len(j.proof.mu) != pp.s for j in jobs):
        return False
    if weights is None:
        weights = [secrets.randbits(BATCH_WEIGHT_BITS) | 1 for _ in jobs]
    sigma_sum = G1.identity()
    R_prod = GT.one()
    xs, pks = [], []
    for j, w in zip(jobs, weights):
        g = _gamma(j.proof.R, j.chal)
        sigma_sum = sigma_sum + j.proof.sigma * _sc(g * w)
        R_prod = R_prod * _gt_pow(j.proof.R, w)
        xs.append(_rhs_point(pp, j.fid, j.chal, j.versions, j.proof.mu, g) * _sc(w))
        pks.append(j.pk)
    return R_prod * GT.pairing(sigma_sum, G2_GEN) == GT.multi_pairing(xs, pks)


def find_failed(pp: PublicParams, jobs: list) -> list:
    """After a failed batch verification, verify the hospitals one by one to locate the failing ones."""
    return [k for k, j in enumerate(jobs) if not verify(pp, j.pk, j.fid, j.chal, j.proof, j.versions)]


# --------------------------------------------------------------------------- wire format
def g1_from_bytes(b: bytes) -> G1:
    """Checked deserialisation: points outside the prime-order subgroup are rejected (against maliciously crafted points)."""
    return G1.from_compressed_bytes(b)


def g2_from_bytes(b: bytes) -> G2:
    return G2.from_compressed_bytes(b)

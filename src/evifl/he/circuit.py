"""Homomorphic quality scoring (CKKS, OpenFHE): the quality statistics are computed on ciphertexts and, after
decryption, agree with the plaintext results.

Homomorphic encryption allows additions and multiplications directly on ciphertexts, so the auditor computes the
quality statistics without seeing the images. CKKS works on real numbers with a tiny approximation error (usually far
below 1e-6), so the ciphertext results are checked against the plaintext ones.

Packing: a CKKS ciphertext holds many numbers (slots). With ring dimension N = 32768 there are N/2 = 16384 slots,
exactly one 128x128 channel. A slice (128x128x3, pixels scaled to [0,1]) is encrypted as 3 ciphertexts, one per
channel. The downsampling to 128x128 is done by the hospital before encryption.

Statistics
  brightness: mean of all pixels. One slice: add the 3 channel ciphertexts, EvalSum over the 16384 slots, multiply by
    1/(3*16384). Hospital level: add the ciphertexts of the c_q slices first, then the same sum and scaling.
  contrast: per channel "mean of squares - square of the mean", averaged over the 3 channels (as quality.contrast).
    One slice: for each channel ct, m = EvalSum(ct)/n, m2 = EvalSum(ct*ct)/n, variance = m2 - m*m; channels added x 1/3.
    Hospital level: mean of the per-slice contrasts (m*m must be computed per slice; the slices cannot be summed first).
  sharpness and noise need neighbouring pixels = ciphertext rotations: with row-major flattening the right neighbour
    is a left shift by 1 and the lower neighbour a left shift by 128. 3x3 smoothing = 9 rotations added x 1/9;
    Laplacian = 4*centre - 4 neighbours (4*centre by additions, no multiplicative depth).
    sharpness: smoothing -> Laplacian -> square -> plaintext mask (rows and columns 2..125, the valid region of
               quality.sharpness)
    noise:     image - smoothing -> square -> plaintext mask (rows and columns 1..126, as quality.noise)
    Rotations wrap around at the borders, but all affected positions are excluded by the masks, so the results equal
    the plaintext ones. Hospital level: the masked squares are linear in the slices, so all slices are added first and
    only one EvalSum is needed.
  modality differences: sum over the slices of a patient of (pre - FLAIR)^2 and (post - FLAIR)^2 (the d accumulated by
    patient_completeness). The test "d == 0" is made after decryption with the threshold D_EPS, because a missing
    channel does not decrypt to exactly 0.
"""
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openfhe
from openfhe import (CCParamsCKKSRNS, GenCryptoContext, PKESchemeFeature)

SIZE = 128
SLOTS = SIZE * SIZE          # 16384 slots = one channel
D_EPS = 1e-2                 # threshold (in original units) below which a modality difference counts as 0 (missing); single border slices can be 0 or tiny, which the re-examination of the audit handles
ROTATIONS = [1, -1, SIZE, -SIZE, SIZE - 1, -(SIZE - 1), SIZE + 1, -(SIZE + 1)]   # rotation amounts needed for neighbouring pixels
HE_PARAMS_FILE = Path(__file__).resolve().parents[1] / "config" / "he_params.json"


class _Encryptor:
    """Encryption needs only the public key: shared by the hospital (HEContext) and the auditor (PublicHE, when generating traps)."""

    def encrypt_slice(self, x, pk=None):
        """x: (128,128,3) float array with pixels scaled to [0,1] -> 3 ciphertexts (one per channel)."""
        pk = pk if pk is not None else self.keys.publicKey
        return [self.cc.Encrypt(pk, self.cc.MakeCKKSPackedPlaintext((x[..., ch].ravel() * self.enc_scale).tolist()))
                for ch in range(x.shape[-1])]

    def encrypt_slice_seeded(self, x, seed: bytes):
        """Deterministic encryption with a fixed seed: the same x, public key and seed give 3 byte-identical ciphertexts. See he/seeded.py.

        Encryption always uses the public-key object rebuilt from the serialised public key (canonical_pk): the original
        in-memory object and the deserialised one encrypt to mathematically equivalent but differently serialised
        ciphertexts (416 bytes longer); with the serialised bytes as reference, hospital, auditor and replay node obtain
        byte-identical ciphertexts in any process (tests/test_seeded.py)."""
        from he.seeded import seeded
        pk = self.canonical_pk()
        with seeded(seed):
            return self.encrypt_slice(x, pk)


class HEContext(_Encryptor):
    """CKKS context and keys of a hospital (key ownership: the secret key exists only in this object, held by the hospital).

    The auditor receives public() (same process) or export_public_bundle() (other processes, bytes), which contain only
    the public and evaluation keys.

    Noise-flooding decryption (enabled when flood_noise is not None): CKKS decryption returns "true value + a small
    error" that depends on the secret key; from enough decrypted values an auditor could recover the secret key (Li and
    Micciancio, EUROCRYPT 2021). Countermeasure: a much larger random noise is added at decryption, which floods the
    original error. OpenFHE's NOISE_FLOODING_DECRYPT mode works in two steps:
      1 noise estimation: a context with noise_estimation=True runs the circuit to be decrypted and decrypts the size
        of its output error (log2)
      2 evaluation: this estimate is passed as flood_noise; every Decrypt then adds fresh flooding noise (statistical
        security parameter stat_sec bits)
    To leave precision for the flooding noise, OpenFHE raises the scaling factor to 2^59 (scale_bits is ignored), which
    lowers the numeric limit per level, so one more level of multiplicative depth is needed than without flooding
    (config/he_params.json, tools/flood_calib.py).
    """

    def __init__(self, mult_depth: int = 4, scale_bits: int = 50, enc_scale: float = 1.0,
                 flood_noise: float | None = None, noise_estimation: bool = False, stat_sec: int = 30):
        p = CCParamsCKKSRNS()
        p.SetMultiplicativeDepth(mult_depth)
        p.SetScalingModSize(scale_bits)       # scaling factor 2^50: determines the precision (chosen by OpenFHE in noise-flooding mode)
        p.SetBatchSize(SLOTS)                 # one ciphertext holds 16384 numbers
        p.SetRingDim(2 * SLOTS)               # slots = ring dimension / 2, so the ring dimension is set explicitly to 32768
                                              # (for small depths OpenFHE would pick 16384; a larger ring dimension is only more secure)
        if noise_estimation or flood_noise is not None:
            p.SetDecryptionNoiseMode(openfhe.NOISE_FLOODING_DECRYPT)
            if noise_estimation:
                p.SetExecutionMode(openfhe.EXEC_NOISE_ESTIMATION)
            else:
                p.SetExecutionMode(openfhe.EXEC_EVALUATION)
                p.SetNoiseEstimate(flood_noise)
                p.SetStatisticalSecurity(stat_sec)
        self.cc = GenCryptoContext(p)
        for f in (PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH, PKESchemeFeature.LEVELEDSHE,
                  PKESchemeFeature.ADVANCEDSHE):
            self.cc.Enable(f)
        self.keys = self.cc.KeyGen()
        self.cc.EvalMultKeyGen(self.keys.secretKey)
        self.cc.EvalSumKeyGen(self.keys.secretKey)   # rotation keys needed by EvalSum
        # rotation keys for neighbouring pixels: +-1 horizontally, +-128 vertically, diagonals +-127, +-129
        self.cc.EvalRotateKeyGen(self.keys.secretKey, ROTATIONS)
        self.ring_dim = self.cc.GetRingDimension()
        self.enc_scale = enc_scale   # factor applied to the pixels before encryption (plaintext operation, no depth); results are divided back by the matching power after decryption
        self.flood_noise = flood_noise
        self._public = None

    def _public_bytes(self):
        """Serialised context parameters and public key, generated once: the fingerprint and the export bundle use the same bytes, so they agree."""
        if getattr(self, "_pub_bytes", None) is None:
            B = openfhe.BINARY
            self._pub_bytes = (openfhe.Serialize(self.cc, B), openfhe.Serialize(self.keys.publicKey, B))
        return self._pub_bytes

    def public(self) -> "PublicHE":
        """View given to the auditor: context, public key and evaluation keys only, no secret key."""
        if self._public is None:
            cc_b, pk_b = self._public_bytes()
            self._public = PublicHE(self.cc, self.keys.publicKey, self.enc_scale, hashlib.sha256(cc_b + pk_b).hexdigest(),
                                    canon_pk=self.canonical_pk())
        return self._public

    def export_public_bundle(self) -> dict:
        """Bytes handed to the auditor across processes: context parameters, public key, multiplication keys, rotation keys (only this hospital's, filtered by key tag). No secret key."""
        tag, B = self.keys.publicKey.GetKeyTag(), openfhe.BINARY
        cc_b, pk_b = self._public_bytes()
        return {"cc": cc_b, "pk": pk_b,
                "mult": openfhe.SerializeEvalMultKeyString(B, tag),
                "auto": openfhe.SerializeEvalAutomorphismKeyString(B, tag)}

    def canonical_pk(self):
        if getattr(self, "_canon_pk", None) is None:
            self._canon_pk = openfhe.DeserializePublicKeyString(self._public_bytes()[1], openfhe.BINARY)
        return self._canon_pk

    def decrypt_scalar(self, ct) -> float:
        """Decrypt and return slot 0 (after EvalSum every slot holds the total)."""
        pt = self.cc.Decrypt(ct, self.keys.secretKey)
        pt.SetLength(1)
        return pt.GetRealPackedValue()[0]


def key_fingerprint(cc, pk) -> str:
    """CKKS key fingerprint: SHA-256(context parameters || public key). Signed by the hospital, registered by the auditor and written into the credentials.
    Evaluation keys are not part of the fingerprint: whether they match the public key is verified by the key check at registration (key_check in he/keys.py)."""
    B = openfhe.BINARY
    return hashlib.sha256(openfhe.Serialize(cc, B) + openfhe.Serialize(pk, B)).hexdigest()


class PublicHE(_Encryptor):
    """CKKS view of the auditor (and of the replay node): can encrypt and evaluate, cannot decrypt (there is no secret key here).

    It offers the parts of the HEContext interface used on the auditor side (cc, keys.publicKey, ring_dim, enc_scale,
    encrypt_slice), so the scoring circuit, blinding and trap generation accept it. keys contains only publicKey;
    accessing secretKey raises an error.
    """

    def __init__(self, cc, pk, enc_scale: float, fingerprint: str | None = None, canon_pk=None):
        self.cc, self.keys, self.enc_scale = cc, SimpleNamespace(publicKey=pk), enc_scale
        self.ring_dim = cc.GetRingDimension()
        self.fingerprint = fingerprint or key_fingerprint(cc, pk)
        self._canon_pk = canon_pk if canon_pk is not None else pk   # with from_bundle, pk is already the deserialised key

    def canonical_pk(self):
        return self._canon_pk

    @classmethod
    def from_bundle(cls, bundle: dict, enc_scale: float) -> "PublicHE":
        """Rebuild in another process from the bytes of export_public_bundle() (the evaluation keys are registered in OpenFHE's global key table).

        The fingerprint is computed on the received raw bytes: deserialising and serialising again gives different
        bytes in OpenFHE, and the hospital signed the raw bytes it exported."""
        B = openfhe.BINARY
        cc = openfhe.DeserializeCryptoContextString(bundle["cc"], B)
        pk = openfhe.DeserializePublicKeyString(bundle["pk"], B)
        openfhe.DeserializeEvalMultKeyString(bundle["mult"], B)
        openfhe.DeserializeEvalAutomorphismKeyString(bundle["auto"], B)
        return cls(cc, pk, enc_scale, hashlib.sha256(bundle["cc"] + bundle["pk"]).hexdigest())


def deploy_params(path: Path = HE_PARAMS_FILE) -> dict:
    """CKKS parameters of the experiments (with noise flooding), generated and frozen by tools/flood_calib.py. Returns the keyword arguments of HEContext."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python src/evifl/tools/flood_calib.py first to estimate the noise")
    c = json.loads(path.read_text())
    return dict(mult_depth=c["mult_depth"], scale_bits=c["scale_bits"], enc_scale=c["enc_scale"],
                flood_noise=c["flood_noise_log2"], stat_sec=c["statistical_security"])


def he_brightness_sum(he: HEContext, slices_ct):
    """Mean brightness of several slices (ciphertext): add the ciphertexts of all channels and slices -> slot sum -> x 1/(slices*3*16384)."""
    cts = [ct for s in slices_ct for ct in s]
    acc = cts[0]
    for ct in cts[1:]:
        acc = he.cc.EvalAdd(acc, ct)
    total = he.cc.EvalSum(acc, SLOTS)
    return he.cc.EvalMult(total, 1.0 / (len(cts) * SLOTS))


def timed(fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t


def _channel_var(he: HEContext, ct, scale: float):
    """Variance of one channel x scale (ciphertext): scale*(EvalSum(ct*ct)/n) - scale*(EvalSum(ct)/n)^2.

    Constants are merged into one multiplication where possible to save depth:
      m2 part: EvalSum(ct^2) times scale/n
      m  part: EvalSum(ct) times 1/n gives m, then m*m times scale
    """
    n = SLOTS
    m2 = he.cc.EvalMult(he.cc.EvalSum(he.cc.EvalSquare(ct), n), scale / n)
    m = he.cc.EvalMult(he.cc.EvalSum(ct, n), 1.0 / n)
    return he.cc.EvalSub(m2, he.cc.EvalMult(he.cc.EvalSquare(m), scale))


def he_contrast_mean(he: HEContext, slices_ct):
    """Mean contrast of several slices (ciphertext): sum over slices and channels of the variance x 1/(slices * channels)."""
    k = len(slices_ct) * len(slices_ct[0])
    acc = None
    for s in slices_ct:
        for ct in s:
            v = _channel_var(he, ct, 1.0 / k)
            acc = v if acc is None else he.cc.EvalAdd(acc, v)
    return acc


def _shift(he: HEContext, ct, di: int, dj: int):
    """Position (i, j) receives the value of (i+di, j+dj): left shift of the row-major vector by di*128 + dj."""
    k = di * SIZE + dj
    return ct if k == 0 else he.cc.EvalRotate(ct, k)


def _box3(he: HEContext, ct):
    """3x3 mean filter: 9 neighbouring positions added x 1/9 (one level of multiplicative depth)."""
    acc = None
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            t = _shift(he, ct, di, dj)
            acc = t if acc is None else he.cc.EvalAdd(acc, t)
    return he.cc.EvalMult(acc, 1.0 / 9.0)


def _laplacian(he: HEContext, b):
    """4*centre - up - down - left - right (4*centre by 3 additions, no multiplicative depth)."""
    four = he.cc.EvalAdd(he.cc.EvalAdd(b, b), he.cc.EvalAdd(b, b))
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        four = he.cc.EvalSub(four, _shift(he, b, di, dj))
    return four


def _mask(lo: int, hi: int):
    """Plaintext mask: 1 in rows lo..hi and columns lo..hi, 0 elsewhere (row-major)."""
    m = np.zeros((SIZE, SIZE))
    m[lo:hi + 1, lo:hi + 1] = 1.0
    return m.ravel().tolist()


def _masked_sq_mean(he: HEContext, terms, lo: int, hi: int, n_items: int):
    """sum over terms of mask*term^2, one final EvalSum, divided by (valid pixels * terms): mean of the per-term mean squares."""
    count = (hi - lo + 1) ** 2
    pt = he.cc.MakeCKKSPackedPlaintext([v / (count * n_items) for v in _mask(lo, hi)])
    acc = None
    for t in terms:
        v = he.cc.EvalMult(he.cc.EvalSquare(t), pt)
        acc = v if acc is None else he.cc.EvalAdd(acc, v)
    return he.cc.EvalSum(acc, SLOTS)


def he_sharpness_mean(he: HEContext, slices_ct):
    """Mean sharpness of several slices (ciphertext): squared Laplacian(smooth(x)) of every channel, averaged over rows and columns 2..125, channels and slices."""
    terms = [_laplacian(he, _box3(he, ct)) for s in slices_ct for ct in s]
    return _masked_sq_mean(he, terms, 2, SIZE - 3, len(terms))


def he_noise_mean(he: HEContext, slices_ct):
    """Mean noise of several slices (ciphertext): squared (x - smooth(x)) of every channel, averaged over rows and columns 1..126, channels and slices."""
    terms = [he.cc.EvalSub(ct, _box3(he, ct)) for s in slices_ct for ct in s]
    return _masked_sq_mean(he, terms, 1, SIZE - 2, len(terms))


def he_modality_diffs(he: HEContext, slices_ct):
    """(sum (pre - FLAIR)^2, sum (post - FLAIR)^2) over all slices of a patient, two ciphertexts."""
    acc = {0: None, 2: None}
    for s in slices_ct:
        for ch in (0, 2):
            v = he.cc.EvalSquare(he.cc.EvalSub(s[ch], s[1]))
            acc[ch] = v if acc[ch] is None else he.cc.EvalAdd(acc[ch], v)
    inv = 1.0 / (he.enc_scale ** 2)              # the inputs carry enc_scale, so the sums of squares are divided by its square to return to original units
    return (he.cc.EvalMult(he.cc.EvalSum(acc[0], SLOTS), inv), he.cc.EvalMult(he.cc.EvalSum(acc[2], SLOTS), inv))


def completeness_from_d(d_pre: float, d_post: float, eps: float = D_EPS) -> float:
    """Modality completeness after decryption: (1 + [d_pre > eps] + [d_post > eps]) / 3."""
    return (1 + (d_pre > eps) + (d_post > eps)) / 3.0



# =====================================================================
# optimised version: brightness, contrast, sharpness and noise at hospital level in one pass, sharing intermediate results
# =====================================================================
FAST = dict(mult_depth=2, scale_bits=40, enc_scale=1.0 / SIZE)   # optimised parameters


def _rotations(he: HEContext, ct, ks, hoist: bool):
    """Several rotations of the same ciphertext. hoist=True uses hoisted rotations: one precomputation shared by all rotations."""
    if not hoist:
        return {k: (ct if k == 0 else he.cc.EvalRotate(ct, k)) for k in ks}
    pre = he.cc.EvalFastRotationPrecompute(ct)
    # the Python interface of EvalFastRotation does not accept negative amounts; slots are cyclic, so a left shift by -k equals a left shift by SLOTS - k,
    # and the rotation key generated for -k can be used directly (measured error < 2e-8 at all positions)
    return {k: (ct if k == 0 else he.cc.EvalFastRotation(ct, k % SLOTS, pre)) for k in ks}


def he_client_scores(he: HEContext, slices_ct, hoist: bool = True) -> dict:
    """The 4 hospital-level statistics (ciphertexts): mean brightness, contrast, sharpness and noise of the c_q slices.

    Savings compared with computing each statistic separately:
      the "mean of squares" of the contrast is linear in the slices: all squares are added first and only 1 EvalSum is
        needed at the end (instead of one per slice and channel)
      brightness = sum of the per-slice sums (the "square of the mean" of the contrast needs these sums anyway)
      sharpness and noise share the 3x3 neighbourhood sum B (not divided by 9): sharpness uses Laplacian(B), noise uses
        9*x - B, the constant 1/81 is merged into the mask
      all constants are merged into the final plaintext multiplication, so the multiplicative depth is only 2 (square
        1 level + mask/constant 1 level)
    The inputs are multiplied by enc_scale = s before encryption, so brightness and per-slice sums carry s and squares
    carry s^2; the final constants divide by the matching powers. The auditor decrypts only these 4 hospital-level
    aggregates; per-slice intermediate results stay encrypted.
    """
    cc, n, k = he.cc, SLOTS, len(slices_ct) * len(slices_ct[0])
    s = he.enc_scale
    sum_sq = sum_msq = acc_sh = acc_no = s_total = None
    add = lambda a, b: b if a is None else cc.EvalAdd(a, b)
    nb = [di * SIZE + dj for di in (-1, 0, 1) for dj in (-1, 0, 1)]
    for sl in slices_ct:
        for ct in sl:
            S = cc.EvalSum(ct, n)                          # pixel sum of the channel x s (in every slot)
            s_total = add(s_total, S)
            sum_msq = add(sum_msq, cc.EvalSquare(S))       # (sum)^2 x s^2
            sum_sq = add(sum_sq, cc.EvalSquare(ct))        # per-pixel squares x s^2, accumulated and summed at the end
            r = _rotations(he, ct, nb, hoist)
            B = None
            for kk in nb:
                B = add(B, r[kk])                          # 3x3 neighbourhood sum (not divided by 9)
            rb = _rotations(he, B, [-SIZE, SIZE, -1, 1], hoist)
            L = cc.EvalAdd(cc.EvalAdd(B, B), cc.EvalAdd(B, B))
            for kk in (-SIZE, SIZE, -1, 1):
                L = cc.EvalSub(L, rb[kk])                  # Laplacian(B) = 9 x Laplacian(smooth)
            acc_sh = add(acc_sh, cc.EvalSquare(L))
            x9 = ct
            for _ in range(8):
                x9 = cc.EvalAdd(x9, ct)                    # 9*x (by additions, no depth)
            acc_no = add(acc_no, cc.EvalSquare(cc.EvalSub(x9, B)))   # (9x - B)^2 = 81 x squared noise residual
    def masked(acc, lo, hi):
        cnt = (hi - lo + 1) ** 2
        pt = cc.MakeCKKSPackedPlaintext([v / (81.0 * cnt * k * s * s) for v in _mask(lo, hi)])
        return cc.EvalSum(cc.EvalMult(acc, pt), n)
    bright = cc.EvalMult(s_total, 1.0 / (k * n * s))
    contrast = cc.EvalSub(cc.EvalMult(cc.EvalSum(sum_sq, n), 1.0 / (k * n * s * s)),
                          cc.EvalMult(sum_msq, 1.0 / (k * n * n * s * s)))
    return {"brightness": bright, "contrast": contrast,
            "sharpness": masked(acc_sh, 2, SIZE - 3), "noise": masked(acc_no, 1, SIZE - 2)}


# =====================================================================
# per-block scoring: every slice is scored once and the result is cached as a ciphertext; each round only adds the cached ciphertexts of the drawn blocks
# =====================================================================
BLOCK_STATS = ("brightness", "contrast", "sharpness", "noise", "d_pre", "d_post")


def he_block_stats(he: HEContext, ct3, hoist: bool = True, timing: dict | None = None) -> dict:
    """One slice (3 channel ciphertexts) -> 6 scalar ciphertexts (the value in every slot), normalised per slice:
      brightness / contrast / sharpness / noise: the values of quality.py for this slice
      d_pre / d_post: sum (pre - FLAIR)^2 and sum (post - FLAIR)^2 (original units), added per patient for the modality completeness
    The values are additive over slices: the mean of k slices = sum, decrypt, divide by k, so each round needs only additions.
    Multiplicative depth 2 (square 1 level + constant or mask 1 level). If timing is given, the times of the parts are accumulated (seconds).
    """
    import time as _t
    cc, n, s = he.cc, SLOTS, he.enc_scale
    t = timing if timing is not None else {}
    tick = lambda: _t.perf_counter()
    add = lambda a, b: b if a is None else cc.EvalAdd(a, b)
    nb = [di * SIZE + dj for di in (-1, 0, 1) for dj in (-1, 0, 1)]

    t0 = tick()                                                  # brightness and contrast: per-channel sums
    S = [cc.EvalSum(ct, n) for ct in ct3]
    s_sum = S[0]
    for x in S[1:]:
        s_sum = cc.EvalAdd(s_sum, x)
    msq = None
    for x in S:
        msq = add(msq, cc.EvalSquare(x))
    sq = None
    for ct in ct3:
        sq = add(sq, cc.EvalSquare(ct))
    bright = cc.EvalMult(s_sum, 1.0 / (3 * n * s))
    contrast = cc.EvalSub(cc.EvalMult(cc.EvalSum(sq, n), 1.0 / (3 * n * s * s)),
                          cc.EvalMult(msq, 1.0 / (3 * n * n * s * s)))
    t["brightness+contrast"] = t.get("brightness+contrast", 0) + tick() - t0

    t0 = tick()                                                  # sharpness and noise: neighbourhood rotations
    acc_sh = acc_no = None
    for ct in ct3:
        r = _rotations(he, ct, nb, hoist)
        B = None
        for kk in nb:
            B = add(B, r[kk])
        rb = _rotations(he, B, [-SIZE, SIZE, -1, 1], hoist)
        L = cc.EvalAdd(cc.EvalAdd(B, B), cc.EvalAdd(B, B))
        for kk in (-SIZE, SIZE, -1, 1):
            L = cc.EvalSub(L, rb[kk])
        acc_sh = add(acc_sh, cc.EvalSquare(L))
        x9 = ct
        for _ in range(8):
            x9 = cc.EvalAdd(x9, ct)
        acc_no = add(acc_no, cc.EvalSquare(cc.EvalSub(x9, B)))
    t["rotations(sharp+noise)"] = t.get("rotations(sharp+noise)", 0) + tick() - t0

    t0 = tick()
    def masked(acc, lo, hi):
        cnt = (hi - lo + 1) ** 2
        pt = cc.MakeCKKSPackedPlaintext([v / (81.0 * cnt * 3 * s * s) for v in _mask(lo, hi)])
        return cc.EvalSum(cc.EvalMult(acc, pt), n)
    sharp, noise = masked(acc_sh, 2, SIZE - 3), masked(acc_no, 1, SIZE - 2)
    t["sum(sharp+noise)"] = t.get("sum(sharp+noise)", 0) + tick() - t0

    t0 = tick()                                                  # modality differences
    inv = 1.0 / (s * s)
    d = [cc.EvalMult(cc.EvalSum(cc.EvalSquare(cc.EvalSub(ct3[ch], ct3[1])), n), inv) for ch in (0, 2)]
    t["modality"] = t.get("modality", 0) + tick() - t0
    return {"brightness": bright, "contrast": contrast, "sharpness": sharp, "noise": noise,
            "d_pre": d[0], "d_post": d[1]}


def he_sum_stats(he: HEContext, stats_list, keys=BLOCK_STATS[:4]) -> dict:
    """Add the cached ciphertexts of several blocks per statistic (additions only); returns {statistic: ciphertext}. Divide by the number of blocks after decryption to obtain the mean."""
    out = {}
    for k in keys:
        acc = stats_list[0][k]
        for st in stats_list[1:]:
            acc = he.cc.EvalAdd(acc, st[k])
        out[k] = acc
    return out


PACKED = dict(mult_depth=3, scale_bits=50, enc_scale=1.0 / SIZE)   # parameters of per-block caching: one more level than FAST for the packing; relative noise error 1.9e-4 at 2^40 and 2.6e-7 at 2^50, same time
# note: PACKED has no noise flooding and is only used to reproduce earlier timings.
#       The protocol and all experiments use deploy_params() (depth 4 + noise flooding, config/he_params.json).


# factors applied to the statistics at packing: d (hundreds to thousands per slice) is scaled down by 1e4 so that sums of several blocks x blinding factor a (<= 1000) stay far below
# the numeric limit of the last-level ciphertext (about 2e6; beyond it the ciphertext overflows and all its slots are destroyed). The other statistics are O(1) or smaller.
PACK_SCALE = {"brightness": 1.0, "contrast": 1.0, "sharpness": 1.0, "noise": 1.0, "d_pre": 1e-4, "d_post": 1e-4}


def pack_scale_vector():
    return np.array([PACK_SCALE[k] for k in BLOCK_STATS])


# label sub-score: the hospital encrypts an additional label channel (4th ciphertext, the label downsampled 256 -> 128 by 2x2 means);
# the 4 label sums are packed into slots 6..9 (order of LABEL_STATS), step by step as in src/scoring/label_quality.label_stats:
#   B1 = 3x3 neighbourhood sum (9 rotations added), B2 = 3x3 neighbourhood sum of B1; horizontal difference = rot(+1) - rot(-1), vertical difference = rot(+128) - rot(-128)
#   E_xy,s = sum_mask (grad B_s x . grad B_s y), E_yy,s = sum_mask |grad B_s y|^2, mask = rows and columns 3..124 (all wrapped positions excluded)
# both inputs carry enc_scale = s, the products carry s^2, and the constants are merged into the mask. The raw sums are large (neighbourhood sums not divided by 9, 81), up to 1.5e6 per slice;
# at packing they are divided by 81 and 6561 per scale and multiplied by 1e-2, so that sums of 200 slices x blinding factor a (<= 1000) stay within the ciphertext capacity (about 2e6); both sums of one scale are scaled alike, so the ratio is unchanged.
LABEL_STATS = ("exy1", "eyy1", "exy2", "eyy2")
LABEL_SLOT0 = len(BLOCK_STATS)
LABEL_LO, LABEL_HI = 3, SIZE - 4
LABEL_PACK_SCALE = {"exy1": 1e-2 / 81, "eyy1": 1e-2 / 81, "exy2": 1e-2 / 6561, "eyy2": 1e-2 / 6561}


def he_label_stats(he: HEContext, ct_x, ct_y, hoist: bool = True) -> dict:
    """FLAIR channel ciphertext ct_x and label channel ciphertext ct_y -> 4 scalar ciphertexts (the value in every slot, original units). Multiplicative depth 2."""
    cc, n, s = he.cc, SLOTS, he.enc_scale
    add = lambda a, b: b if a is None else cc.EvalAdd(a, b)
    nb = [di * SIZE + dj for di in (-1, 0, 1) for dj in (-1, 0, 1)]

    def box(ct):
        r = _rotations(he, ct, nb, hoist)
        acc = None
        for k in nb:
            acc = add(acc, r[k])
        return acc

    def grads(ct):
        r = _rotations(he, ct, [1, -1, SIZE, -SIZE], hoist)
        return cc.EvalSub(r[1], r[-1]), cc.EvalSub(r[SIZE], r[-SIZE])

    pt = cc.MakeCKKSPackedPlaintext([v / (s * s) for v in _mask(LABEL_LO, LABEL_HI)])
    out, bx, by = {}, ct_x, ct_y
    for sc in (1, 2):
        bx, by = box(bx), box(by)
        xh, xv = grads(bx)
        yh, yv = grads(by)
        xy = cc.EvalAdd(cc.EvalMult(xh, yh), cc.EvalMult(xv, yv))
        yy = cc.EvalAdd(cc.EvalSquare(yh), cc.EvalSquare(yv))
        out[f"exy{sc}"] = cc.EvalSum(cc.EvalMult(xy, pt), n)
        out[f"eyy{sc}"] = cc.EvalSum(cc.EvalMult(yy, pt), n)
    return out


def he_block_packed(he: HEContext, ct3, hoist: bool = True, timing: dict | None = None):
    """One slice -> one ciphertext: the 6 statistics (each times PACK_SCALE) in slots 0..5 (order of BLOCK_STATS), 0 in the other slots.
    With a 4th input ciphertext (label channel), the 4 label sums (each times LABEL_PACK_SCALE) are also placed in slots 6..9; with 3 ciphertexts the result is byte-identical to the version without labels.

    Every statistic originally has the same value in all slots; multiplying by a plaintext mask that is PACK_SCALE[j] only in slot j and adding packs all of them into one ciphertext
    (the scaling factors are merged into the mask, no extra depth). This costs one more level of multiplicative depth (PACKED parameters). The cache stores only this ciphertext per block (about 1 MB).
    Decrypt with decrypt_packed (divides by PACK_SCALE to return to original units).
    """
    st = he_block_stats(he, ct3[:3], hoist=hoist, timing=timing)
    acc = None
    for j, k in enumerate(BLOCK_STATS):
        e = [0.0] * SLOTS
        e[j] = PACK_SCALE[k]
        v = he.cc.EvalMult(st[k], he.cc.MakeCKKSPackedPlaintext(e))
        acc = v if acc is None else he.cc.EvalAdd(acc, v)
    if len(ct3) > 3:
        import time as _t
        t0 = _t.perf_counter()
        lab = he_label_stats(he, ct3[1], ct3[3], hoist=hoist)
        for j, k in enumerate(LABEL_STATS):
            e = [0.0] * SLOTS
            e[LABEL_SLOT0 + j] = LABEL_PACK_SCALE[k]
            acc = he.cc.EvalAdd(acc, he.cc.EvalMult(lab[k], he.cc.MakeCKKSPackedPlaintext(e)))
        if timing is not None:
            timing["label"] = timing.get("label", 0) + _t.perf_counter() - t0
    return acc


def decrypt_label(he: HEContext, ct) -> dict:
    """Decrypt slots 6..9 of a packed ciphertext and divide by LABEL_PACK_SCALE -> {label sum: value in original units} (tests and checks only; the audit uses blinded replicas)."""
    pt = he.cc.Decrypt(ct, he.keys.secretKey)
    pt.SetLength(LABEL_SLOT0 + len(LABEL_STATS))
    v = pt.GetRealPackedValue()
    return {k: v[LABEL_SLOT0 + j] / LABEL_PACK_SCALE[k] for j, k in enumerate(LABEL_STATS)}


def label_unpack(values) -> dict:
    """Slot vector of an unblinded replica -> label sums (original units)."""
    return {k: float(values[LABEL_SLOT0 + j]) / LABEL_PACK_SCALE[k] for j, k in enumerate(LABEL_STATS)}


def decrypt_packed(he: HEContext, ct) -> dict:
    """Decrypt a packed ciphertext, take slots 0..5 and divide by PACK_SCALE -> {statistic: value in original units}."""
    pt = he.cc.Decrypt(ct, he.keys.secretKey)
    pt.SetLength(len(BLOCK_STATS))
    return {k: v / PACK_SCALE[k] for k, v in zip(BLOCK_STATS, pt.GetRealPackedValue())}


def serialize_ct(ct) -> bytes:
    import openfhe
    return openfhe.Serialize(ct, openfhe.BINARY)


def deserialize_ct(b: bytes):
    import openfhe
    return openfhe.DeserializeCiphertextString(b, openfhe.BINARY)

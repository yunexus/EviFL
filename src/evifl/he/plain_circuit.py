"""Plaintext circuit: NumPy implementation that mirrors the ciphertext scoring circuit (he_block_stats of he/circuit.py) step by step.

Uses
  1 comparison with src/scoring/quality.py: shows that the way the ciphertext circuit computes (row-major flattening,
    cyclic rotations, inner-pixel mask, merged constants) is equivalent to the plaintext formulas (up to rounding);
  2 comparison with the ciphertext circuit: the algorithm is identical and differences come only from the CKKS
    approximation error, so errors can be located step by step.

Steps (one-to-one with the ciphertext circuit)
  each channel flattened row-major into 16384 values; EvalSum <-> v.sum(); EvalRotate(v, k) <-> np.roll(v, -k) (cyclic
  left shift by k); 3x3 neighbourhood sum B (not divided by 9); Laplacian L = 4B - up - down - left - right (4B by
  additions); noise residual 9x - B; sharpness / noise = sum(mask * square) / (81 * inner pixels * 3);
  contrast = sum(squares)/(3n) - sum(sum)^2/(3n^2); modality difference d = sum((channel 0 or 2 - channel 1)^2).
  The scaling enc_scale applied before encryption is not needed in plaintext (it only prevents ciphertext overflow).
"""
import numpy as np

SIZE = 128
N = SIZE * SIZE


def _roll(v, k):
    """Ciphertext EvalRotate(v, k): position i receives v[i + k] (cyclic)."""
    return np.roll(v, -k)


def _mask(lo, hi):
    m = np.zeros((SIZE, SIZE))
    m[lo:hi + 1, lo:hi + 1] = 1.0
    return m.ravel()


def plain_block_stats(x) -> dict:
    """x: (128,128,3) with pixels scaled to [0,1] (as returned by quality.downsample) -> 6 statistics of one slice."""
    ch = [x[..., c].astype(np.float64).ravel() for c in range(3)]
    S = [v.sum() for v in ch]
    bright = sum(S) / (3 * N)
    contrast = sum((v * v).sum() for v in ch) / (3 * N) - sum(s * s for s in S) / (3 * N * N)
    nb = [di * SIZE + dj for di in (-1, 0, 1) for dj in (-1, 0, 1)]
    acc_sh = np.zeros(N)
    acc_no = np.zeros(N)
    for v in ch:
        B = sum(_roll(v, k) for k in nb)
        L = (B + B) + (B + B)
        for k in (-SIZE, SIZE, -1, 1):
            L = L - _roll(B, k)
        acc_sh += L * L
        acc_no += (9 * v - B) ** 2
    m_sh, m_no = _mask(2, SIZE - 3), _mask(1, SIZE - 2)
    sharp = (m_sh * acc_sh).sum() / (81.0 * m_sh.sum() * 3)
    noise = (m_no * acc_no).sum() / (81.0 * m_no.sum() * 3)
    d_pre = ((ch[0] - ch[1]) ** 2).sum()
    d_post = ((ch[2] - ch[1]) ** 2).sum()
    return {"brightness": bright, "contrast": contrast, "sharpness": sharp, "noise": noise,
            "d_pre": d_pre, "d_post": d_post}

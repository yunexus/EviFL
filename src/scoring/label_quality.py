"""Label-consistency statistics (label sub-score of the quality function). Plaintext implementation that mirrors the
homomorphic circuit step by step.

Idea: tumours are bright with distinct edges in FLAIR. A correct label has its boundary on the FLAIR intensity edges;
a label drawn too large or too small is misaligned with them.
Boundary jump jump_s = sum(grad x_s . grad y_s) / sum |grad y_s|^2: the mean FLAIR intensity jump across the label
boundary, with x_s, y_s the FLAIR channel and the label smoothed s times.
  jump_1 alone depends on the FLAIR intensity scale of each scanner: the differences between normal hospitals are as
  large as the drop caused by wrong labels, so a common threshold misjudges normal hospitals.
Alignment ratio ratio = jump_1 / jump_2 (fine scale over coarse scale): the intensity scale cancels in the ratio; when
  the label boundary is aligned with the intensity edges the fine-scale jump is largest, and after a shift of a few
  pixels the fine scale no longer matches while the coarse scale still partly does, so the ratio decreases
  (normal hospitals 0.89-0.98, labels enlarged or shrunk by 4 pixels <= 0.83).
Only additions, multiplications and neighbourhood rotations are used, so it can be computed on ciphertexts; the 4 sums
are additive over slices: they are summed over the drawn slices and divided after decryption.

One slice (same steps as the ciphertext circuit):
  x = FLAIR channel downsampled to 128x128 and scaled to [0,1] (quality.downsample); y = label 256 -> 128 by 2x2 means
      (done by the hospital before encryption)
  B1 = 3x3 neighbourhood sum (not divided by 9; cyclic rotations of the row-major vector, wrapping at the border),
  B2 = 3x3 neighbourhood sum of B1
  horizontal difference g_h(B)[i,j] = B[i,j+1] - B[i,j-1], vertical difference g_v(B)[i,j] = B[i+1,j] - B[i-1,j]
  E_xy,s = sum_mask (g_h(B_s x) g_h(B_s y) + g_v(B_s x) g_v(B_s y)), E_yy,s = sum_mask (g_h(B_s y)^2 + g_v(B_s y)^2), s = 1, 2
  The mask keeps rows and columns 3..124 only: wrapping affects only the outer 3 pixels, so the result equals the
  non-wrapping definition. The sums are not divided by 9: E_xy and E_yy of one scale carry the same factor.
"""
import numpy as np

SIZE = 128
FLAIR = 1
LO, HI = 3, SIZE - 4
KEYS = ("exy1", "eyy1", "exy2", "eyy2")


def pool_mask(mask):
    """(256,256) 0/1 -> (128,128) float: 2x2 means."""
    h, w = mask.shape
    return mask.astype(np.float64).reshape(SIZE, h // SIZE, SIZE, w // SIZE).mean(axis=(1, 3))


def _box_sum(a):
    """3x3 neighbourhood sum (cyclic), i.e. the sum of 9 rotations on the ciphertext. a: (..., 128, 128)."""
    return sum(np.roll(np.roll(a, -di, axis=-2), -dj, axis=-1) for di in (-1, 0, 1) for dj in (-1, 0, 1))


def _grads(b):
    gh = np.roll(b, -1, axis=-1) - np.roll(b, 1, axis=-1)
    gv = np.roll(b, -1, axis=-2) - np.roll(b, 1, axis=-2)
    return gh, gv


def label_stats(x_flair, y):
    """x_flair, y: (..., 128, 128) -> {exy1, eyy1, exy2, eyy2}, each an array of shape (...,)."""
    m = (slice(None),) * (x_flair.ndim - 2) + (slice(LO, HI + 1), slice(LO, HI + 1))
    out, bx, by = {}, x_flair, y
    for s in (1, 2):
        bx, by = _box_sum(bx), _box_sum(by)
        xh, xv = _grads(bx)
        yh, yv = _grads(by)
        out[f"exy{s}"] = (xh * yh + xv * yv)[m].sum(axis=(-2, -1))
        out[f"eyy{s}"] = (yh * yh + yv * yv)[m].sum(axis=(-2, -1))
    return out


def slices_label_stats(images_u8, masks, batch=512):
    """(N,256,256,3) uint8 images and (N,256,256) labels -> {exy1, eyy1, exy2, eyy2}, each of shape (N,)."""
    from quality import downsample
    acc = {k: [] for k in KEYS}
    for s in range(0, len(images_u8), batch):
        x = np.stack([downsample(im, SIZE)[..., FLAIR] for im in images_u8[s:s + batch]])
        y = np.stack([pool_mask(m) for m in masks[s:s + batch]])
        for k, v in label_stats(x, y).items():
            acc[k].append(v)
    return {k: np.concatenate(v) for k, v in acc.items()}


def align_ratio(sums):
    """The 4 sums of the drawn slices -> alignment ratio; None if there is no label boundary (no evidence)."""
    if sums["eyy1"] <= 0 or sums["eyy2"] <= 0 or sums["exy2"] == 0:
        return None
    return float((sums["exy1"] / sums["eyy1"]) / (sums["exy2"] / sums["eyy2"]))


R_VALID = (0.0, 2.0)   # valid range of the ratio: for very large shifts the coarse-scale jump is near 0 or negative and the ratio is meaningless


def ratio_valid(sums):
    r = align_ratio(sums)
    return r is not None and sums["exy2"] > 0 and R_VALID[0] <= r <= R_VALID[1]


def label_tau(cfg, c_q=None):
    """Threshold widened for the number of slices drawn in the round, tau(c_q) = R_lo - K*SE(c_ref)*sqrt(c_ref / c_q)
    (the same widening as tolerant_bounds of the image sub-scores); if c_q is None the configured tau (c_q = c_ref) is used."""
    if c_q is None or "cq_ref" not in cfg:
        return cfg["tau"]
    return cfg["R_lo"] - cfg["k"] * cfg["se"] * (cfg["cq_ref"] / c_q) ** 0.5


def label_score(sums, cfg, c_q=None):
    """Label sub-score q_lab:
      no label boundary in the drawn slices -> 1 (no evidence);
      invalid ratio (coarse-scale jump <= 0 or ratio outside R_VALID) -> the minimum of the curve (as for the largest shift on the reference set);
      ratio >= tau -> 1; below tau -> the "expected label Dice" calibrated on the reference set (at most 1)."""
    r = align_ratio(sums)
    if r is None:
        return 1.0
    if not ratio_valid(sums):
        return float(cfg["curve_y"][0])
    if r >= label_tau(cfg, c_q):
        return 1.0
    return float(min(1.0, np.interp(r, cfg["curve_x"], cfg["curve_y"])))

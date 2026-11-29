"""Unit tests of the label sub-score (scoring/label_quality.py). No homomorphic encryption involved.

  1 the definition by cyclic rotation + mask equals the direct definition "zero padding, no wrap-around" exactly within
    the mask region (the outer 3 pixels are excluded)
  2 the alignment ratio does not depend on the FLAIR intensity scale (x times a constant leaves the ratio unchanged) and
    is additive over slices (summing per block before taking the ratio = computing on the whole)
  3 scoring rule: no label boundary -> 1; alignment ratio >= tau -> 1; below tau -> interpolated curve; invalid ratio ->
    lowest value of the curve
  4 on a synthetic image the alignment ratio is highest when the label is aligned with the edge of the bright region and
    drops after dilation / erosion by a few pixels
Run: python -m pytest tests/test_label_quality.py -v
"""
import os
import sys

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from label_quality import HI, LO, SIZE, align_ratio, label_score, label_stats  # noqa: E402


def _direct(x, y):
    """Direct definition without wrap-around: zero-padded 3x3 neighbourhood sum and central differences."""
    def box(a):
        p = np.pad(a, 1)
        return sum(p[i:i + SIZE, j:j + SIZE] for i in range(3) for j in range(3))

    def grad(b):
        p = np.pad(b, 1)
        return p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1]
    out, bx, by = {}, x, y
    m = (slice(LO, HI + 1), slice(LO, HI + 1))
    for s in (1, 2):
        bx, by = box(bx), box(by)
        xh, xv = grad(bx); yh, yv = grad(by)
        out[f"exy{s}"] = (xh * yh + xv * yv)[m].sum()
        out[f"eyy{s}"] = (yh * yh + yv * yv)[m].sum()
    return out


def _phantom(r=20, shift=0):
    yy, xx = np.mgrid[:SIZE, :SIZE]
    tumor = (yy - 64) ** 2 + (xx - 60) ** 2 <= r * r
    x = 0.3 + 0.5 * tumor + 0.01 * np.random.default_rng(0).standard_normal((SIZE, SIZE))
    lab = (yy - 64) ** 2 + (xx - 60) ** 2 <= (r + shift) ** 2
    return x, lab.astype(float)


def test_wrap_equals_direct():
    rng = np.random.default_rng(1)
    x, y = rng.random((SIZE, SIZE)), (rng.random((SIZE, SIZE)) > 0.7).astype(float)
    a, b = label_stats(x, y), _direct(x, y)
    for k in a:
        assert abs(a[k] - b[k]) <= 1e-9 * max(1.0, abs(b[k])), k


def test_scale_invariance_and_additivity():
    x, y = _phantom()
    s1 = label_stats(x, y)
    s2 = label_stats(3.7 * x, y)
    assert abs(align_ratio(s1) - align_ratio(s2)) < 1e-12
    xs, ys = np.stack([x, _phantom(15)[0]]), np.stack([y, _phantom(15)[1]])
    per = label_stats(xs, ys)
    tot = {k: v.sum() for k, v in per.items()}
    assert abs(align_ratio(tot) - align_ratio({k: s1[k] + label_stats(xs[1], ys[1])[k] for k in s1})) < 1e-12


def test_score_rules():
    cfg = {"tau": 0.9, "curve_x": [0.5, 0.8, 0.95], "curve_y": [0.6, 0.8, 1.0]}
    assert label_score({"exy1": 0.0, "eyy1": 0.0, "exy2": 0.0, "eyy2": 0.0}, cfg) == 1.0        # no evidence
    assert label_score({"exy1": 0.95, "eyy1": 1.0, "exy2": 1.0, "eyy2": 1.0}, cfg) == 1.0       # alignment ratio 0.95 >= tau
    q = label_score({"exy1": 0.65, "eyy1": 1.0, "exy2": 1.0, "eyy2": 1.0}, cfg)                  # alignment ratio 0.65
    assert abs(q - 0.7) < 1e-12
    assert label_score({"exy1": 1.0, "eyy1": 1.0, "exy2": -1.0, "eyy2": 1.0}, cfg) == 0.6       # negative jump at the coarse scale: invalid
    assert label_score({"exy1": 5.0, "eyy1": 1.0, "exy2": 1.0, "eyy2": 1.0}, cfg) == 0.6        # ratio 5 > 2: invalid


def test_misaligned_label_lowers_ratio():
    x, y = _phantom()
    r0 = align_ratio(label_stats(x, y))
    for op in (binary_dilation, binary_erosion):
        for k in (2, 4):                                  # 2 / 4 pixels at resolution 128 (4 / 8 pixels in the original image)
            y2 = op(y > 0, iterations=k).astype(float)
            assert align_ratio(label_stats(x, y2)) < r0 - 0.02, (op.__name__, k)

"""Quality score: combines the quality metrics into a score in [0, 1] (1 = acceptable, lower = worse).

Formula
  Q = modality completeness x min(brightness, contrast, sharpness, noise sub-scores)
Each sub-score = min(1, metric / reference bound) (inverted for noise), i.e. points are deducted only beyond the
reference bound, the more the further:
  brightness   min(1, b / b_lo, b_hi / b)     too dark or too bright
  contrast     min(1, c / c_lo)               washed out
  sharpness    min(1, (s/c) / sc_lo)          edges not sharp relative to the contrast (blur)
  noise        min(1, ns_hi / (n/s))          too many fine fluctuations relative to the structure (noise)
  completeness complete 1, one sequence missing 2/3, only FLAIR 1/3 (institution level: mean over patients)

The minimum ("weakest link") is used instead of the product because noise increases s/c (sharpness score -> 1) and
blur decreases n/s (noise score -> 1); in a product one deduction would be partly cancelled by the other score.
The ratios s/c and n/s are used because raw sharpness and noise scale with the square of the overall brightness;
the ratios cancel it, and n/s separates noise and s/c separates blur much better than the raw metrics.

Reference bounds come from clean data (the acceptance standard fixed by the protocol), not from the assumption that
most clients are good. In the protocol they are calibrated on the reference set (src/evifl/audit/calibration.py).
  institution level: min / max of the means of clean institutions; institution means are stable, so a range suffices
  slice level: brightness and contrast vary strongly between slices, so 5%/95% percentiles are used as loose bounds;
               s/c and n/s are stable ratios and use the median as reference

Homomorphic computation: the institution-level means only need sums, which are computed on ciphertexts; the ratios,
the minimum and the product are computed after decryption.
"""
import numpy as np

EPS = 1e-8   # avoids division by 0 for all-black slices
SUBS = ("brightness", "contrast", "sharpness", "noise")


def ratios(b, c, s, n):
    """The 4 features used for scoring, from the raw metrics: brightness, contrast, s/c, n/s."""
    b, c, s, n = (np.asarray(v, dtype=float) for v in (b, c, s, n))
    return {"b": b, "c": c, "sc": s / (c + EPS), "ns": n / (s + EPS)}


def calibrate_client(features):
    """Institution-level reference bounds: min / max over the clean institutions."""
    return {"b_lo": float(np.min(features["b"])), "b_hi": float(np.max(features["b"])),
            "c_lo": float(np.min(features["c"])), "sc_lo": float(np.min(features["sc"])),
            "ns_hi": float(np.max(features["ns"]))}


def calibrate_slice(features):
    """Slice-level reference bounds: 5%/95% percentiles for brightness and contrast (loose), the median for s/c and n/s."""
    p = lambda v, q: float(np.percentile(v, q))
    return {"b_lo": p(features["b"], 5), "b_hi": p(features["b"], 95), "c_lo": p(features["c"], 5),
            "sc_lo": p(features["sc"], 50), "ns_hi": p(features["ns"], 50)}


def sub_scores(feat, ref):
    """The 4 image sub-scores (each in [0, 1])."""
    b, c, sc, ns = feat["b"], feat["c"], feat["sc"], feat["ns"]
    return {
        "brightness": np.minimum(1, np.minimum(b / ref["b_lo"], ref["b_hi"] / (b + EPS))),
        "contrast": np.minimum(1, c / ref["c_lo"]),
        "sharpness": np.minimum(1, sc / ref["sc_lo"]),
        "noise": np.minimum(1, ref["ns_hi"] / (ns + EPS)),
    }


def quality_score(feat, ref, completeness):
    """Quality score Q = modality completeness x min(4 image sub-scores). Returns (Q, dict of sub-scores)."""
    sub = sub_scores(feat, ref)
    q = np.asarray(completeness, dtype=float) * np.min(np.stack([sub[k] for k in SUBS]), axis=0)
    return q, sub

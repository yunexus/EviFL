"""Per-slice quality metrics: brightness, contrast, sharpness, noise and modality completeness (plaintext version).

Only additions and multiplications are used, so that the same computation can be carried out by the homomorphic
scoring circuit on CKKS ciphertexts. CKKS supports additions, multiplications (also by constants) and slot rotations
(neighbouring pixels), but not comparisons, square roots, absolute values or division by a ciphertext. Therefore:
  downsampling           sum over 4x4 blocks x 1/16 (additions and a constant multiplication)
  brightness             sum x 1/n
  contrast               E[x^2] - (E[x])^2
  sharpness              3x3 smoothing, then the Laplacian (differences of neighbouring pixels), mean of the squares
  noise                  image minus its 3x3 smoothing, mean of the squares
  modality completeness  sum of squared channel differences d; the test "d == 0" is done after decryption (the only
                         step that is not an addition or multiplication)

Sharpness and noise both measure differences between neighbouring pixels; computing the Laplacian on the raw image
would also increase with noise. A 3x3 mean filter suppresses single-pixel noise and keeps extended edges, so
  sharpness = Laplacian energy of the smoothed image (edges; decreases with blur)
  noise     = energy of the residual image - smoothed image (fine fluctuations; increases with noise)

Input: one slice, uint8 array (256, 256, 3), channels pre-contrast / FLAIR / post-contrast (as in the datasets).
The metrics are computed after downsampling and scaling the pixels to [0,1]; brightness, contrast, sharpness and noise
are computed per channel and averaged over the 3 channels.
"""
import numpy as np

SIZE = 64          # side length after downsampling
FLAIR = 1          # channel holding FLAIR
PRE, POST = 0, 2   # pre-contrast and post-contrast channels


def downsample(img, size=SIZE):
    """(256,256,3) uint8 -> (size,size,3) float with pixels scaled to [0,1].

    The image is cut into f x f blocks (f = 256/size) and each block is averaged (sum of its pixels times 1/f^2).
    Downsampling reduces the homomorphic cost, which is proportional to the number of pixels. The paper uses
    128x128: 64x64 removes most mild noise and blur.
    """
    h, w, c = img.shape
    f = h // size
    x = img.astype(np.float64).reshape(size, f, size, f, c).sum(axis=(1, 3)) * (1.0 / (f * f))
    return x * (1.0 / 255.0)


def _box3(x):
    """3x3 mean filter (inner pixels only; the output is 1 pixel smaller on each side): sum of 9 neighbours x 1/9."""
    return (x[:-2, :-2] + x[:-2, 1:-1] + x[:-2, 2:]
            + x[1:-1, :-2] + x[1:-1, 1:-1] + x[1:-1, 2:]
            + x[2:, :-2] + x[2:, 1:-1] + x[2:, 2:]) * (1.0 / 9.0)


def _laplacian(x):
    """Laplacian: 4 x centre - the 4 neighbours (inner pixels only). Zero in flat regions, large in magnitude at edges."""
    return 4 * x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]


def brightness(x):
    """Brightness: mean of all pixels. Low for dark images, high for over-exposed ones."""
    return float(x.mean())


def contrast(x):
    """Contrast: variance E[x^2] - (E[x])^2 of each channel, averaged over the 3 channels. Low for washed-out images."""
    m = x.mean(axis=(0, 1))
    m2 = (x * x).mean(axis=(0, 1))
    return float((m2 - m * m).mean())


def sharpness(x):
    """Sharpness: 3x3 smoothing, then the mean of the squared Laplacian (Laplacian energy). Low for blurred images."""
    lap = _laplacian(_box3(x))
    return float((lap * lap).mean())


def noise(x):
    """Noise: mean of the squared residual between the image and its 3x3 smoothing (high-pass part). High for noisy images."""
    r = x[1:-1, 1:-1] - _box3(x)
    return float((r * r).mean())


def modality_diffs(x):
    """Energy of the difference (sum of squares) between each contrast channel and FLAIR. Zero means the channel is a copy of FLAIR."""
    d_pre = x[..., PRE] - x[..., FLAIR]
    d_post = x[..., POST] - x[..., FLAIR]
    return float((d_pre * d_pre).sum()), float((d_post * d_post).sum())


def completeness(d_pre, d_post):
    """Modality completeness: (1 for FLAIR + number of contrast sequences present) / 3.

    Complete = 1, one missing = 2/3, only FLAIR = 1/3. The comparison d > 0 is made after decrypting d in the
    homomorphic version.
    """
    return (1 + (d_pre > 0) + (d_post > 0)) / 3.0


def quality_metrics(img, size=SIZE):
    """All quality metrics of one slice.

    The completeness of a single slice can be wrong: all-black slices at the border of the scanned range have all
    channels equal to 0 and look like "only FLAIR". Use patient_completeness to decide whether a patient lacks a sequence.
    """
    x = downsample(img, size)
    d_pre, d_post = modality_diffs(x)
    return {
        "brightness": brightness(x),
        "contrast": contrast(x),
        "sharpness": sharpness(x),
        "noise": noise(x),
        "modality": completeness(d_pre, d_post),
        "d_pre": d_pre,
        "d_post": d_post,
    }


def patient_completeness(imgs, size=SIZE):
    """Modality completeness of a patient: the difference energies of all slices are added, and a sequence is missing
    only if the total is 0 (aggregation by additions only).

    imgs: all slices of the patient, (N,256,256,3) uint8.
    """
    d_pre = d_post = 0.0
    for img in imgs:
        a, b = modality_diffs(downsample(img, size))
        d_pre += a
        d_post += b
    return completeness(d_pre, d_post)

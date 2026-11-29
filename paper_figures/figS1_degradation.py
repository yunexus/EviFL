"""Fig. S1: examples of each degradation and the corresponding quality scores (LGG).

One FLAIR slice of the degraded hospital (the training slice with the largest tumour area) under: original,
Rician noise sigma = 0.10 / 0.20, blur sigma = 2, missing modality and label error. The degradation functions and
parameters are those of src/data/degrade.py. The score under each panel is the quality score of the whole
hospital after applying that degradation to all of its training slices: image degradations use the cell means of
results/formal/<dataset>/R-E04_validity.csv (c_q = 50, 200 draws); the label error uses the mean of the scores issued
by the auditor in the label-error scenario (column Q of protocol_log.csv).
Usage: PFL_DATASET=lgg python figS1_degradation.py
"""
import csv
import sys

import numpy as np

from figcommon import F, OUT, ROOT

try:
    from schematic_style import plt                # serif fonts, same as Fig. 1 and Fig. 2
except ImportError:                                # style module of the schematic figures (not part of this repository)
    from figcommon import plt
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix"})

sys.path.insert(0, str(ROOT / "src" / "evifl"))
import paths  # noqa: E402,F401   (adds the other source folders to sys.path)
import degrade as dg  # noqa: E402
from config_paths import DATASET  # noqa: E402
from dataset import load_slices, load_split, select  # noqa: E402

CFG = {
    "lgg": dict(site="HT", lab_exp="L-E20", lab_scenario="SLab"),
    "brats2021": dict(site="UPENN", lab_exp="B-E20", lab_scenario="BSLab"),
}[DATASET]
RES = F / DATASET
C_GT, C_BAD = "#00E5FF", "#FF5A36"                 # label, erroneous label
PRE, FLAIR, POST = 0, 1, 2


def crop_box(img, pad=6):
    """Square bounding box of the brain (pad pixels on each side)."""
    ys, xs = np.nonzero(img.max(-1) > 0)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    n = img.shape[0]
    h = int(min(max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + pad, n // 2))
    y0, x0 = int(np.clip(cy - h, 0, n - 2 * h)), int(np.clip(cx - h, 0, n - 2 * h))
    return slice(y0, y0 + 2 * h), slice(x0, x0 + 2 * h)


def show(ax, gray, box, contours=()):
    ax.imshow(gray[box], cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
    for m, c in contours:
        if m[box].any():
            ax.contour(m[box].astype(float), levels=[0.5], colors=[c], linewidths=0.9)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def site_q():
    """Quality scores of the degraded hospital under each degradation."""
    rows = [r for r in csv.DictReader(open(RES / "R-E04_validity.csv", encoding="utf-8")) if r["site"] == CFG["site"]]
    q = {(r["kind"], float(r["param"])): float(r["Q_mean"]) for r in rows}
    lab = [float(r["Q"]) for f in sorted((RES / CFG["lab_exp"] / CFG["lab_scenario"] / "ours").glob("seed*/protocol_log.csv"))
           for r in csv.DictReader(open(f)) if r["site"] == CFG["site"] and r["Q"] not in ("", "nan")]
    q["label"] = float(np.mean(lab))
    return q


def main():
    split, data = load_split(), load_slices(parts=("train", "test"))
    images, masks, patient = data["images"], data["masks"], data["patient"]
    tr = select(data, split["clients"][CFG["site"]]["train"])
    ia = tr[int(np.argmax(masks[tr].reshape(len(tr), -1).sum(1)))]
    img, msk, pid = images[ia], masks[ia] > 0, patient[ia]
    rng = dg.sub_rng("fig_qualitative", pid)       # same random stream as the original figure
    bad = dg.apply_label(CFG["lab_scenario"], CFG["site"], masks[patient == pid], patient[patient == pid])
    msk_bad = bad[int(np.flatnonzero(np.flatnonzero(patient == pid) == ia)[0])] > 0
    if not msk_bad.any():                           # if this slice happens to be left unlabelled, still show the boundary shift
        from scipy.ndimage import binary_dilation
        yy, xx = np.mgrid[-dg.LABEL_RADIUS:dg.LABEL_RADIUS + 1, -dg.LABEL_RADIUS:dg.LABEL_RADIUS + 1]
        msk_bad = binary_dilation(msk, structure=yy ** 2 + xx ** 2 <= dg.LABEL_RADIUS ** 2)
    q = site_q()
    cells = [("Original", img, [(msk, C_GT)], q[("none", 0.0)], False),
             ("Noise $\\sigma$ = 0.10", dg.add_rician_brain(img, 0.10, rng), [(msk, C_GT)], q[("noise", 0.1)], False),
             ("Noise $\\sigma$ = 0.20", dg.add_rician_brain(img, 0.20, rng), [(msk, C_GT)], q[("noise", 0.2)], False),
             ("Blur $\\sigma$ = 2", dg.add_blur(img, 2.0), [(msk, C_GT)], q[("blur", 2.0)], False),
             ("Missing modality", dg.drop_modality(img, POST), [(msk, C_GT)], q[("drop", 1.0)], True),
             ("Label error", img, [(msk, C_GT), (msk_bad, C_BAD)], q["label"], False)]

    W, n, gap, left, FS = 6.3, 6, 0.045, 0.24, 6.6
    cell = (W - left - (n - 1) * gap) / n
    top, bottom = 0.22, 0.50
    H = top + cell + bottom
    fig = plt.figure(figsize=(W, H))
    colx = lambda c: (left + c * (cell + gap) + cell / 2) / W
    box = crop_box(img)
    for c, (title, im, cons, qv, dropped) in enumerate(cells):
        ax = fig.add_axes([(left + c * (cell + gap)) / W, 1 - (top + cell) / H, cell / W, cell / H])
        show(ax, im[..., POST if dropped else FLAIR], box, cons)
        fig.text(colx(c), 1 - (top - 0.05) / H, title, ha="center", va="bottom", fontsize=FS)
        fig.text(colx(c), 1 - (top + cell + 0.05) / H, f"$q$ = {qv:.2f}", ha="center", va="top", fontsize=FS)
        if dropped:                                 # inset: the post-contrast sequence before it was replaced
            ins = ax.inset_axes([0.60, 0.60, 0.40, 0.40])
            show(ins, img[..., POST], box)
            for s in ins.spines.values():
                s.set_visible(True); s.set_color("white"); s.set_linewidth(0.6)
    yl, x = 0.11 / H, 0.30
    for col, s in ((C_GT, "Label"), (C_BAD, "Erroneous label")):
        fig.add_artist(plt.Line2D([x, x + 0.035], [yl, yl], color=col, lw=1.4, transform=fig.transFigure))
        fig.text(x + 0.042, yl, s, ha="left", va="center", fontsize=FS)
        x += 0.16
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figS1.pdf", dpi=400, facecolor="white")
    fig.savefig(OUT / "figS1.png", dpi=300, facecolor="white")
    print("saved", OUT / "figS1.pdf", {t: round(v, 3) for t, _, _, v, _ in cells})


if __name__ == "__main__":
    main()

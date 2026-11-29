"""Shared settings and helpers for the data figures (Fig. 3-6 and Fig. S1-S3).

All data figures only read experiment outputs; nothing is retrained.
  EVIFL_ROOT     root of the code repository that holds results/, work/splits/ and src/ (default: parent of this folder)
  EVIFL_FIG_DIR  output folder for the PDF/PNG files (default: ../figures next to this folder)
"""
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("EVIFL_ROOT", HERE.parent))
F = ROOT / "results" / "formal"
OUT = Path(os.environ.get("EVIFL_FIG_DIR", ROOT / "figures"))

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "dejavusans", "axes.unicode_minus": False, "font.size": 9,
                     "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

COLORS = {"fedavg": "#7f7f7f", "krum": "#9467bd", "trimmed": "#8c564b", "fltrust": "#1f77b4", "ours": "#d62728"}
NAMES = {"fedavg": "FedAvg", "krum": "Krum", "trimmed": "Trimmed-Mean", "fltrust": "FLTrust", "ours": "EviFL"}
DSNAME = {"lgg": "LGG", "brats2021": "BraTS 2021", "brats_africa": "BraTS 2021 + BraTS-Africa"}
SPLIT = {"lgg": "clients.json", "brats2021": "brats2021.json"}

# Scenario names used in the figures: degradation type x number of degraded hospitals (their share of the training data).
# Keys are the internal scenario identifiers used in the result folders.
FIG_NAMES = {
    ("lgg", "S0"): "No degradation",
    ("lgg", "S1"): "Noise ×1 (25%)",
    ("lgg", "S6b"): "Noise ×2 (42%)",
    ("lgg", "S2"): "Mixed degradation",
    ("lgg", "SB"): "Bias field",
    ("lgg", "SMo"): "Motion artifact",
    ("lgg", "SLab"): "Label error",
    ("brats2021", "S0"): "No degradation",
    ("brats2021", "BS1S"): "Noise ×1 (CPTAC, 3%)",
    ("brats2021", "BR1"): "Noise ×1 (TCGAGBM, 3%)",
    ("brats2021", "BS1L"): "Noise ×1 (UPENN, 49%)",
    ("brats2021", "BR2"): "Noise ×2 (8%)",
    ("brats2021", "BR3"): "Noise ×3 (57%)",
    ("brats2021", "BS2"): "Mixed degradation",
    ("brats2021", "BSB"): "Bias field",
    ("brats2021", "BSLab"): "Label error",
    ("brats_africa", "S0"): "No degradation",
}


def fig_name(dataset, scenario, wrap=False):
    """Scenario name in a figure; wrap=True breaks it into lines for axis tick labels."""
    s = FIG_NAMES.get((dataset, scenario), scenario)
    if not wrap:
        return s
    if " (" in s:
        head, rest = s.split(" (", 1)
        return head + "\n" + rest.rstrip(")").replace(", ", "\n")
    return s.replace(" ", "\n", 1)


def split_of(ds):
    return json.loads((ROOT / "work" / "splits" / SPLIT[ds]).read_text(encoding="utf-8"))


def train_slices(ds):
    sp = split_of(ds)
    return {s: sum(sp["patients"][p]["n_slices"] for p in c["train"]) for s, c in sp["clients"].items()}


def read(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def tag(ax, s):
    ax.text(-0.13, 1.06, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def save_fig(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.pdf")

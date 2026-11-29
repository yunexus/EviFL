"""Paths and dataset selection of the whole project (the only place where they are configured).

  DATA_ROOT  raw datasets, **read-only**: the code only reads from this folder and never writes caches, splits or
             intermediate results into it. Default <repository>/data; can be overridden with PFL_DATA_ROOT.
  WORK       run-time products that can be deleted and rebuilt: split files, slice caches, quality-metric caches,
             temporary ciphertexts, scheduler control files.
  RESULTS    experiment results.
  DATASET    current dataset (environment variable PFL_DATASET, default lgg; also brats2021, africa and brats_africa,
             the combined federation of 6 BraTS 2021 institutions and 3 BraTS-Africa centres).
             Splits of lgg are in work/splits/clients.json; splits of the other datasets in work/splits/<dataset>.json and
             their caches in work/cache/<dataset>/<institution>_<part>.npz (written by src/data/prepare_brats.py).
             The variable is passed to the Ray worker processes, so clients and server read the same dataset.
"""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("PFL_DATA_ROOT", PROJECT / "data"))
LGG_DIR = DATA_ROOT / "mateuszbuda" / "lgg-mri-segmentation" / "kaggle_3m"

WORK = PROJECT / "work"
DATASET = os.environ.get("PFL_DATASET", "lgg")
SPLIT_FILE = WORK / "splits" / ("clients.json" if DATASET == "lgg" else f"{DATASET}.json")
CACHE = WORK / "cache"
TMP = WORK / "tmp"
RESULTS = PROJECT / "results"


def assert_not_in_data(path) -> Path:
    """Call before writing a file: raise if the target path lies inside DATA_ROOT (the data folder is read-only)."""
    p = Path(path).resolve()
    if p == DATA_ROOT.resolve() or DATA_ROOT.resolve() in p.parents:
        raise PermissionError(f"Refusing to write into the data folder: {p}")
    return p

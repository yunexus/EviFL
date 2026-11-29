"""Effect of the African data on the model (Table S11).

The quality score rates the African data only slightly lower. Whether they are "bad data" is measured by their actual
effect on the model: models trained on BraTS 2021 only (centralized / FedAvg / EviFL of B-E12 S0) versus models trained
on BraTS 2021 + BraTS-Africa (FedAvg / EviFL of A-2), each evaluated on the African and on the BraTS 2021 test patients
(per-patient 3D Dice, train_central.evaluate). If adding the African data does not lower (or raises) the Dice of the
African patients and does not clearly lower that of the BraTS patients, the African data are not bad data and the
mild deduction of the quality score is fair; otherwise the quality score misjudges them (reported as a limitation).
Usage: python src/experiments/eval_cross.py --target africa --models results/formal/brats2021/B-E12/S0/*/seed*/model.pt ...
       (--target selects the test patients; the models have the same architecture and can be evaluated across datasets)
Output: results/formal/A-4/eval_<target dataset>.csv (one row per model: mean, means per institution / centre, number of
        patients) and a summary on the terminal
"""
import argparse
import csv
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--target", choices=["africa", "brats2021"], required=True)
ap.add_argument("--models", nargs="+", required=True)
ARGS = ap.parse_args()
os.environ["PFL_DATASET"] = ARGS.target          # must be set before config_paths is imported

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
import numpy as np   # noqa: E402
import torch   # noqa: E402
from dataset import ROOT, load_slices, load_split, select   # noqa: E402
from model import build_unet   # noqa: E402
from train_central import evaluate   # noqa: E402


def main():
    split, data = load_split(), load_slices(parts=("test",))
    site_of = {p: s for s, c in split["clients"].items() for p in c["test"]}
    idx = select(data, list(site_of))
    dev = torch.device("cuda")
    images, masks = torch.from_numpy(data["images"]).to(dev), torch.from_numpy(data["masks"]).to(dev)
    sites = sorted(split["clients"])
    model = build_unet().to(dev)
    out = ROOT / "results" / "formal" / "A-4" / f"eval_{ARGS.target}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in ARGS.models:
        model.load_state_dict(torch.load(m, map_location=dev))
        dice = evaluate(model, images, masks, data["patient"], idx, 32)
        per = {s: float(np.mean([d for p, d in dice.items() if site_of[p] == s])) for s in sites}
        rows.append([m, float(np.mean(list(dice.values())))] + [per[s] for s in sites] + [len(dice)])
        print(f"{m}: mean {rows[-1][1]:.4f}  " + "  ".join(f"{s} {per[s]:.3f}" for s in sites), flush=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "dice_mean"] + [f"dice_{s}" for s in sites] + ["n_patients"])
        w.writerows(rows)
    print(f"→ {out}")


if __name__ == "__main__":
    main()

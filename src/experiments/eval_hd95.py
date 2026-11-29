"""HD95 of every final model (model.pt) of the result folders: per-patient 3D HD95 on the test patients.

Post-hoc evaluation only (training and models unchanged); the Dice is recomputed from the same prediction and checked
against test_dice of the last round in log.csv (must be bitwise identical).
HD95 = max(95th percentile of the distances from the predicted surface to the label surface, 95th percentile of the
distances from the label surface to the predicted surface), the MONAI definition.
Voxel spacing: BraTS 2021 and BraTS-Africa 1 mm in-plane (1 mm isotropic originals, padded but not resampled) and every
4th slice kept, so 4 mm between slices; unit mm. LGG slices come from PNG files with unknown spacing; unit "voxels",
1 between slices (relative values only).
Sensitivity TP/(TP+FN) (patients with non-empty labels) and precision TP/(TP+FP) (patients with non-empty predictions)
are computed from the same prediction at no extra cost.
Empty labels / predictions: both empty -> not included in HD95 (Dice 1); only one empty -> HD95 undefined, counted and
reported separately, no penalty value imputed.
Output: results/formal/<dataset>/hd95_models.csv (one row per model), hd95_summary.md (per experiment, scenario, method)
Usage: PFL_DATASET=brats2021 python src/experiments/eval_hd95.py [--limit 2 --device cpu]
       sharding (BraTS takes about 1.5 minutes per model): --shard k --nshard n evaluates part k only and writes
       hd95_models_shard<k>.csv; after all shards, --merge writes hd95_models.csv and hd95_summary.md
       --new-only: evaluate only models missing from hd95_models.csv and merge
       --patients: also write per-patient results hd95_patients[_shard<k>].csv (exp, scenario, method, seed, patient,
                   site, dice, hd95; hd95 empty if only one side is empty), used by stats_bootstrap.py for the
                   patient-level HD95 bootstrap
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
import ckpt  # noqa: E402
from config_paths import DATASET  # noqa: E402
from dataset import ROOT, load_slices, load_split, select  # noqa: E402
from model import build_unet  # noqa: E402
from train_central import AMP_DTYPE, to_input  # noqa: E402

SPACING = (1.0, 1.0, 1.0) if DATASET == "lgg" else (4.0, 1.0, 1.0)
UNIT = "voxels" if DATASET == "lgg" else "mm"


def surface(v):
    return v & ~binary_erosion(v)


def hd95(pred, gt):
    """Computed only inside the bounding box of pred | gt (with a margin of 1 voxel): all surface points are inside, so the distances equal those on the whole volume, much faster."""
    idx = np.argwhere(pred | gt)
    lo, hi = np.maximum(idx.min(0) - 1, 0), idx.max(0) + 2
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    pred, gt = np.pad(pred[box], 1), np.pad(gt[box], 1)
    sp, sg = surface(pred), surface(gt)
    d_pg = distance_transform_edt(~sg, sampling=SPACING)[sp]
    d_gp = distance_transform_edt(~sp, sampling=SPACING)[sg]
    return float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))


def predict(model, images, idx, device, bs=32):
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=device == "cuda"):
                out.append((model(to_input(images[b]))[:, 0] > 0).cpu())
    return torch.cat(out).numpy()


def typed(r):
    """Convert a row read back from CSV to numeric types (when merging shards or with --new-only)."""
    r["dice_match"] = r["dice_match"] == "True"
    for k in ("dice", "dice_logged", "sensitivity", "precision"):
        r[k] = float(r[k])
    for k in ("n_patients", "n_hd95", "n_one_empty"):
        r[k] = int(r[k])
    for k in ("hd95_mean", "hd95_median"):
        r[k] = float(r[k]) if r[k] != "" else ""
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="trial runs: evaluate only the first N models")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--new-only", action="store_true")
    ap.add_argument("--patients", action="store_true")
    ap.add_argument("--exps", default="", help="evaluate only these experiments (comma separated), e.g. B-E12,B-E04")
    ap.add_argument("--methods", default="", help="evaluate only these methods (comma separated)")
    args = ap.parse_args()
    d = ROOT / "results" / "formal" / DATASET
    if args.merge:
        rows = []
        for f in sorted(d.glob("hd95_models_shard*.csv")):
            rows += list(csv.DictReader(open(f, encoding="utf-8")))
        return write(d, [typed(r) for r in rows], "")
    models = sorted(p for p in d.rglob("model.pt") if (p.parent / "log.csv").exists())
    if args.exps:
        models = [p for p in models if p.relative_to(d).parts[0] in args.exps.split(",")]
    if args.methods:
        models = [p for p in models if len(p.relative_to(d).parts) > 3 and p.relative_to(d).parts[2] in args.methods.split(",")]
    models = models[: args.limit or None][args.shard::args.nshard]
    old_rows = []
    if args.new_only:
        old_rows = list(csv.DictReader(open(d / "hd95_models.csv", encoding="utf-8")))
        have = {(r["exp"], r["scenario"], r["method"], r["seed"]) for r in old_rows}

        def ident(mp):
            rel = mp.parent.relative_to(d).parts
            return (rel[0], rel[1] if len(rel) > 2 else "", rel[2] if len(rel) > 3 else rel[-2], rel[-1])
        models = [mp for mp in models if ident(mp) not in have]
    split = load_split()
    data = load_slices(parts=("test",))
    site_of = {p: s for s, c in split["clients"].items() for p in c["test"]}
    idx = select(data, list(site_of))
    images = torch.from_numpy(data["images"]).to(args.device)
    gt_all, pid = data["masks"][idx].astype(bool), data["patient"][idx]
    model = build_unet().to(args.device).eval()
    rows, prow = [], []
    site_of_p = site_of
    for k, mp in enumerate(models):
        model.load_state_dict(ckpt.load(mp))
        pred = predict(model, images, idx, args.device)
        dice, hd, one_empty, sens, prec = [], [], 0, [], []
        for p in dict.fromkeys(pid):
            m = pid == p
            pv, gv = pred[m], gt_all[m]
            den = pv.sum() + gv.sum()
            tp = np.logical_and(pv, gv).sum()
            dice.append(1.0 if den == 0 else 2.0 * tp / den)
            if gv.any():
                sens.append(tp / gv.sum())
            if pv.any():
                prec.append(tp / pv.sum())
            hp = ""
            if pv.any() and gv.any():
                hd.append(hd95(pv, gv))
                hp = round(float(hd[-1]), 3)
            elif pv.any() != gv.any():
                one_empty += 1
            if args.patients:
                prow.append((p, round(float(dice[-1]), 6), hp))
        logged = float(list(csv.DictReader(open(mp.parent / "log.csv")))[-1]["test_dice"])
        rel = mp.parent.relative_to(d).parts
        rows.append(dict(exp=rel[0], scenario=rel[1] if len(rel) > 2 else "", method=rel[2] if len(rel) > 3 else rel[-2], seed=rel[-1],
                         dice=round(float(np.mean(dice)), 6), dice_logged=round(logged, 6), dice_match=abs(np.mean(dice) - logged) < 1e-6,
                         hd95_mean=round(float(np.mean(hd)), 3) if hd else "", hd95_median=round(float(np.median(hd)), 3) if hd else "",
                         sensitivity=round(float(np.mean(sens)), 6), precision=round(float(np.mean(prec)), 6),
                         n_patients=len(dice), n_hd95=len(hd), n_one_empty=one_empty))
        print(k + 1, len(models), rows[-1], flush=True)
        if args.patients:
            r0 = rows[-1]
            pfile = d / (f"hd95_patients_shard{args.shard}.csv" if args.nshard > 1 else "hd95_patients.csv")
            new_file = not pfile.exists() or k == 0
            with open(pfile, "w" if k == 0 else "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(["exp", "scenario", "method", "seed", "patient", "site", "dice", "hd95"])
                for pp_, dv, hv in prow:
                    w.writerow([r0["exp"], r0["scenario"], r0["method"], r0["seed"], pp_, site_of_p[pp_], dv, hv])
            prow = []
    if not rows:
        return
    if args.nshard > 1:
        with open(d / f"hd95_models_shard{args.shard}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return
    if args.new_only:
        rows = [typed(r) for r in old_rows] + rows
    write(d, rows, "_try" if args.limit else "")


def write(d, rows, tag):
    with open(d / f"hd95_models{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups = {}
    for r in rows:
        groups.setdefault((r["exp"], r["scenario"], r["method"]), []).append(r)
    lines = [f"# HD95 ({DATASET}, unit: {UNIT}; per model the mean over patients, then mean +- s.d. over seeds)", "",
             "Patients with only one side empty are not included in HD95 and are listed separately. The number of models whose Dice differs from log.csv must be 0.", "",
             "| Experiment | Scenario | Method | Models | Dice | HD95 | HD95 median (patients) | Sensitivity | Precision | Patients in HD95 | Only one side empty | Dice mismatch |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (e, sc, m), rs in sorted(groups.items()):
        h = [r["hd95_mean"] for r in rs if r["hd95_mean"] != ""]
        lines.append(f"| {e} | {sc} | {m} | {len(rs)} | {np.mean([r['dice'] for r in rs]):.4f} | "
                     f"{np.mean(h):.2f} ± {np.std(h, ddof=1) if len(h) > 1 else 0:.2f} | {np.mean([r['hd95_median'] for r in rs if r['hd95_median'] != '']):.2f} | "
                     f"{np.mean([r['sensitivity'] for r in rs]):.4f} | {np.mean([r['precision'] for r in rs]):.4f} | "
                     f"{rs[0]['n_hd95']}/{rs[0]['n_patients']} | {np.mean([r['n_one_empty'] for r in rs]):.1f} | {sum(not r['dice_match'] for r in rs)} |")
    (d / f"hd95_summary{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

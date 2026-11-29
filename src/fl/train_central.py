"""Centralized training: the training patients of all institutions are pooled to train one 2D U-Net.

It checks the whole pipeline (data -> model -> loss -> evaluation) without federated learning and gives the
centralized reference in Table S11. Batch size 16, AdamW with cosine learning-rate decay, Dice + BCE loss, random
left-right flips. Evaluation: per-patient Dice = 2|P n G| / (|P| + |G|) on the 3D volume obtained by stacking the
patient's slices, averaged over the test patients (computing it per slice is ill-defined for the many tumour-free
slices). The test Dice is logged after every epoch only to draw the learning curve; the model of the last epoch is
kept (no selection on the test set).

Usage: python src/fl/train_central.py [--epochs 50] [--seed 0]
"""
import argparse   # command-line arguments, e.g. --epochs 50
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch                      # PyTorch
import torch.nn.functional as F   # functional API (BCE loss)
from monai.losses import DiceLoss

# dataset.py / model.py
import ckpt
from dataset import ROOT, load_slices, load_split, select
from model import build_unet

RESULTS_DIR = ROOT / "results" / "step0.1"   # root folder of these results


def run_dir(method, seed):
    """Result folder of a method and training seed, e.g. results/step0.1/central/seed0.

    All methods (central / fedavg / trimmed) use the same structure and file names.
    """
    return RESULTS_DIR / method / f"seed{seed}"


def set_seed(seed):
    """Fix all random sources (Python, NumPy, PyTorch CPU and GPU).

    Initial weights, shuffling and random flips are random; with fixed seeds a rerun gives bitwise-identical results.
    This training seed is separate from the split seed (42).
    cuDNN would by default pick faster algorithms whose results are not bitwise reproducible; the deterministic mode
    is switched on here (no measurable slowdown; repeated runs with the same seed give bitwise-identical losses).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# mixed precision with bfloat16: half precision like float16 (fast, less memory)
# but with the range of float32, so it does not overflow; with float16 one training seed once overflowed in round 5
# (values above 65504 -> inf -> nan, destroying the model), which does not happen with bf16
AMP_DTYPE = torch.bfloat16


def check_finite(loss, where):
    """Stop immediately if the loss becomes nan/inf, so that a broken model and its logs are never saved as normal results."""
    if not torch.isfinite(loss):
        raise RuntimeError(f"{where}: loss is {loss.item()}, numerical failure; stopping")


def to_input(images_u8):
    """(B,H,W,3) uint8 -> (B,3,H,W) float scaled to [0,1] (PyTorch expects the channels in the second dimension)."""
    return images_u8.permute(0, 3, 1, 2).float() / 255.0


def augment(x, y, gen):
    """Data augmentation: each slice is flipped left-right with probability 0.5 (image and mask together).

    The brain is roughly left-right symmetric, so flipped slices remain plausible and act as additional samples.
    """
    flip = torch.rand(x.shape[0], device=x.device, generator=gen) < 0.5   # one random number per slice; flip if < 0.5
    x[flip] = x[flip].flip(-1)   # flip(-1): mirror along the last (width) dimension
    y[flip] = y[flip].flip(-1)
    return x, y


@torch.no_grad()   # no gradients during evaluation (saves memory and time)
def evaluate(model, images, masks, patient, idx, batch_size):
    """Return {patient: 3D Dice}. The slices of a patient are contiguous and ordered in idx.

    All test slices are predicted, grouped by patient, and the predictions and labels of a patient are treated as one
    3D volume to compute one Dice.
    """
    model.eval()   # evaluation mode: BatchNorm uses the statistics collected during training
    preds = []
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        # autocast: half precision (bf16) for speed and memory, negligible effect on the results
        with torch.autocast("cuda", dtype=AMP_DTYPE):
            logits = model(to_input(images[b]))
        # logits > 0 is equivalent to probability > 0.5: tumour. .cpu() copies the result back to host memory
        preds.append((logits[:, 0] > 0).cpu())
    pred = torch.cat(preds).numpy()                    # predictions of all test slices, True = tumour
    gt = masks[idx].cpu().numpy().astype(bool)         # gt = ground truth
    pid = patient[idx]
    dice = {}
    for p in dict.fromkeys(pid):   # every patient in order of appearance (unique)
        m = pid == p               # slices of this patient
        inter = np.logical_and(pred[m], gt[m]).sum()   # voxels that are tumour in both prediction and label (intersection)
        denom = pred[m].sum() + gt[m].sum()            # predicted voxels + label voxels
        # no tumour in both prediction and label counts as fully correct (Dice = 1), avoiding division by 0
        dice[p] = 1.0 if denom == 0 else 2.0 * inter / denom
    return dice


def main():
    # ---------- command-line arguments (all with defaults) ----------
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)        # number of epochs
    ap.add_argument("--batch-size", type=int, default=16)    # slices per batch
    ap.add_argument("--lr", type=float, default=1e-3)        # initial learning rate 0.001
    ap.add_argument("--seed", type=int, default=0, help="training seed (separate from the split seed SPLIT_SEED)")
    ap.add_argument("--max-steps", type=int, default=0, help="maximum number of steps per epoch, 0 = unlimited (for quick self-tests)")
    ap.add_argument("--out-dir", default=None, help="output folder (default results/step0.1/central/seed<k>)")
    args = ap.parse_args()

    # ---------- data ----------
    set_seed(args.seed)
    device = torch.device("cuda")   # compute on the GPU
    split = load_split()
    data = load_slices()

    # centralized training: the training patients of all institutions together; the test patients are evaluated together
    train_pids = [p for c in split["clients"].values() for p in c["train"]]
    test_pids = [p for c in split["clients"].values() for p in c["test"]]
    site_of = {p: s for s, c in split["clients"].items() for part in ("train", "test") for p in c[part]}  # patient -> institution
    train_idx = select(data, train_pids)
    test_idx = select(data, test_pids)
    print(f"training: {len(train_pids)} patients, {len(train_idx)} slices; test: {len(test_pids)} patients, {len(test_idx)} slices")

    # all data on the GPU (uint8, about 1 GB), avoiding DataLoader overhead
    # every step takes its batch directly on the GPU
    images = torch.from_numpy(data["images"]).to(device)
    masks = torch.from_numpy(data["masks"]).to(device)
    patient = data["patient"]
    train_idx_t = torch.from_numpy(train_idx).to(device)

    # ---------- model and training tools ----------
    model = build_unet().to(device)   # U-Net on the GPU with random initial weights
    # optimiser: AdamW
    # weight_decay: mild penalty on large weights against overfitting
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # learning-rate schedule: cosine decay from 0.001 towards 0
    # large steps early, fine adjustments later
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    # Dice loss = 1 - Dice, optimises the overlap directly and suits small tumours
    # sigmoid=True: logits are turned into probabilities first; batch=True: the batch is treated as one volume, so empty slices do not disturb
    dice_loss = DiceLoss(sigmoid=True, batch=True)
    gen = torch.Generator(device=device).manual_seed(args.seed)   # dedicated random generator for shuffling and flips

    # ---------- log files ----------
    out_dir = Path(args.out_dir) if args.out_dir else run_dir("central", args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)   # record all parameters of the run for reproducibility
    sites = sorted(split["clients"])
    log_path = out_dir / "log.csv"
    ckpt_path = out_dir / "ckpt.pt"
    start = 1
    if ckpt_path.exists():
        # resume: restore model, optimiser, scheduler and all random states and continue with the next epoch (bitwise identical to an uninterrupted run)
        ck = ckpt.load(ckpt_path)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"])
        ckpt.set_rng_state(ck["rng"])
        start, dice = ck["epoch"] + 1, ck["dice"]
        ckpt.truncate_csv(log_path, ck["epoch"], col="epoch")
        print(f"[ckpt] resuming from the checkpoint of epoch {ck['epoch']}", flush=True)
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "test_dice"] + [f"dice_{s}" for s in sites] + ["seconds"])

    # ---------- main loop: epochs (outer) and steps (inner) ----------
    for epoch in range(start, args.epochs + 1):
        model.train()   # training mode
        t0 = time.time()
        # shuffle the training slices at the start of every epoch
        perm = train_idx_t[torch.randperm(len(train_idx_t), device=device, generator=gen)]
        n_steps = (len(perm) + args.batch_size - 1) // args.batch_size   # round up: a last incomplete batch also counts
        if args.max_steps:
            n_steps = min(n_steps, args.max_steps)   # self-test mode: only the first few steps
        total = 0.0
        for step in range(n_steps):
            # 1) take the slices and labels of this batch
            b = perm[step * args.batch_size:(step + 1) * args.batch_size]
            x = to_input(images[b])                 # model input (B,3,256,256)
            y = masks[b].unsqueeze(1).float()       # labels (B,1,256,256); unsqueeze adds the channel dimension
            x, y = augment(x, y, gen)
            # 2) forward pass and loss
            #    loss = Dice loss (overall overlap) + BCE loss (per pixel), complementary
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(x)
                loss = dice_loss(logits, y) + F.binary_cross_entropy_with_logits(logits, y)
            check_finite(loss, f"epoch {epoch} step {step}")
            # 3) backward pass and update
            opt.zero_grad(set_to_none=True)   # clear the gradients of the previous step
            loss.backward()                   # backpropagation: gradient of the loss
            opt.step()                        # update the parameters
            total += loss.item()
        sched.step()   # update the learning rate once per epoch

        # ---------- end of epoch: evaluate on the test set and log ----------
        dice = evaluate(model, images, masks, patient, test_idx, args.batch_size * 2)
        mean = float(np.mean(list(dice.values())))   # mean Dice over the test patients
        per_site = [float(np.mean([d for p, d in dice.items() if site_of[p] == s])) for s in sites]   # mean per institution
        secs = time.time() - t0
        print(f"epoch {epoch:3d}  loss {total / n_steps:.4f}  test Dice {mean:.4f}  "
              + "  ".join(f"{s} {v:.3f}" for s, v in zip(sites, per_site)) + f"  ({secs:.0f}s)", flush=True)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, total / n_steps, mean] + per_site + [round(secs, 1)])
        ckpt.save(ckpt_path, {"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                              "sched": sched.state_dict(), "gen": gen.get_state(), "rng": ckpt.rng_state(), "dice": dice})
        if ckpt.stop_requested() and epoch < args.epochs:
            ckpt.exit_for_resume(f"at the end of epoch {epoch}")

    # ---------- end of training: save the model, per-patient Dice and curves ----------
    torch.save(model.state_dict(), out_dir / "model.pt")   # state_dict = all parameters of the model
    with open(out_dir / "patient_dice.json", "w", encoding="utf-8") as f:
        json.dump({p: {"site": site_of[p], "dice": d} for p, d in dice.items()}, f, indent=2)
    plot(log_path, sites, out_dir / "curve.png")
    ckpt_path.unlink()
    print(f"results saved to {out_dir}")


def plot(log_path, sites, out_png):
    """Two plots from the log: training loss (left, should decrease) and test Dice (right, should increase)."""
    import matplotlib
    matplotlib.use("Agg")   # no window, save the image directly
    import matplotlib.pyplot as plt

    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    ep = [int(r["epoch"]) for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, [float(r["train_loss"]) for r in rows])
    a1.set(xlabel="epoch", ylabel="train loss (Dice + BCE)", title="Training loss")
    # thick black line: mean over all test patients; thin lines: per institution
    a2.plot(ep, [float(r["test_dice"]) for r in rows], lw=2.5, color="black", label="all (patient mean)")
    for s in sites:
        a2.plot(ep, [float(r[f"dice_{s}"]) for r in rows], lw=1, label=s)
    a2.set(xlabel="epoch", ylabel="3D Dice", title="Test Dice per patient", ylim=(0, 1))
    a2.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)


if __name__ == "__main__":
    main()

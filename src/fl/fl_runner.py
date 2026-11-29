"""Server-side common part of the federated runs: resumable round loop with checkpoints, server-side evaluator, plots.

Why not strategy.start(): Flower's start() runs all rounds in one go and cannot be checkpointed. run_rounds() does the
same steps (configure_train -> send_and_receive -> aggregate_train -> evaluate_fn) and in addition
  1 saves ckpt.pt after the evaluation of every round: global model, strategy state (strategy.resume_state()), training
    metrics of all rounds and the latest per-patient Dice;
  2 on a restart with a checkpoint, continues with the next round and cuts the log files back to the checkpointed round;
  3 checks for a stop request of the scheduler (scripts/sched.py) after every round; if present, it checkpoints and
    returns, and main() exits with code 75;
  4 sorts the replies by hospital index (site-index in the metrics) before aggregation, so the summation order of the
    weighted mean is fixed and independent of the order of arrival.
The random state of each client in each round depends only on (seed, round, hospital) (local_train.py), so resumed
runs are bitwise identical to uninterrupted ones.
"""
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord, MetricRecord

import ckpt
from dataset import load_slices, load_split, select
from model import build_unet
from train_central import evaluate

SITES = sorted(load_split()["clients"])   # e.g. ["CS", "DU", "FG", "HT"]; client indices 0..3 in this order
STOPPED = {"flag": False}                 # set to True when run_rounds stops early because of a stop request; main() then exits with code 75


def ref_variant(name, data, idx, site_of):
    """Reference-set sensitivity experiments: only the reference set used by contribution detection changes; the quality calibration keeps the frozen configuration.
      small1    one reference patient per hospital
      contam10  strong noise (sigma = 0.20, as in the degradation scenarios) on 10% of the reference slices
      single<X> only the reference patients of hospital X (cross-centre domain shift)"""
    import numpy as np
    pid = data["patient"]
    if name == "small1":
        keep = {}
        for p in dict.fromkeys(pid[idx].tolist()):
            keep.setdefault(site_of[p], p)
        idx = idx[np.isin(pid[idx], list(keep.values()))]
    elif name.startswith("single"):
        idx = idx[np.array([site_of[p] == name[6:] for p in pid[idx]])]
    elif name == "contam10":
        from degrade import add_noise, sub_rng
        rng = sub_rng("ref-contam", "all")
        pick = idx[rng.random(len(idx)) < 0.10]
        data = dict(data, images=data["images"].copy())
        data["images"][pick] = np.stack([add_noise(im, 0.20, rng) for im in data["images"][pick]])
    else:
        raise ValueError(name)
    assert len(idx) > 0
    return idx, data


class ServerEvaluator:
    """After each aggregation, evaluate the global model on the test patients of all institutions and append to log.csv."""

    def __init__(self, out_dir, part="test", log_name="log.csv"):
        self.device = torch.device("cuda")
        split = load_split()
        data = load_slices(parts=(part,))   # LGG always loads everything; BraTS loads only the part to be evaluated
        self.site_of = {p: s for s, c in split["clients"].items() for p in c[part]}
        self.test_idx = select(data, list(self.site_of))
        if part == "clean" and os.environ.get("PFL_REF_VARIANT"):
            self.test_idx, data = ref_variant(os.environ["PFL_REF_VARIANT"], data, self.test_idx, self.site_of)
        self.images = torch.from_numpy(data["images"]).to(self.device)
        self.masks = torch.from_numpy(data["masks"]).to(self.device)
        self.patient = data["patient"]
        self.model = build_unet().to(self.device)
        self.log_path = Path(out_dir) / log_name
        self.last_dice = None
        self.t0 = time.time()

    def start_log(self):
        with open(self.log_path, "w", newline="") as f:
            csv.writer(f).writerow(["round", "test_dice"] + [f"dice_{s}" for s in SITES] + ["elapsed_s"])

    def dice_of(self, state: dict) -> dict:
        self.model.load_state_dict(state)
        return evaluate(self.model, self.images, self.masks, self.patient, self.test_idx, 32)

    def __call__(self, server_round, arrays):
        dice = self.dice_of(arrays.to_torch_state_dict())
        mean = float(np.mean(list(dice.values())))
        per_site = [float(np.mean([d for p, d in dice.items() if self.site_of[p] == s])) for s in SITES]
        elapsed = time.time() - self.t0
        print(f"round {server_round:3d}  test Dice {mean:.4f}  "
              + "  ".join(f"{s} {v:.3f}" for s, v in zip(SITES, per_site)) + f"  ({elapsed:.0f}s)", flush=True)
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([server_round, mean] + per_site + [round(elapsed, 1)])
        self.last_dice = dice
        return MetricRecord({"test_dice": mean})


def _site_order(m):
    return (m.has_error(), 0 if m.has_error() else int(m.content["metrics"]["site-index"]))


def run_rounds(strategy, grid, init_state: dict, num_rounds: int, train_config, evaluator: ServerEvaluator,
               out_dir: Path, logs=("client_log.csv",)):
    """Return (final global state_dict, {round: training-metrics dict}); STOPPED["flag"] = True if stopped early by a stop request.

    logs: other logs under out_dir appended by round (cut back together on resume; their headers are written by the caller on the first run).
    """
    out_dir = Path(out_dir)
    ck_path = out_dir / "ckpt.pt"
    if ck_path.exists():
        ck = ckpt.load(ck_path)
        start, state, train_metrics = ck["round"] + 1, ck["state"], ck["train_metrics"]
        strategy.load_resume_state(ck["strategy"])
        evaluator.last_dice = ck["last_dice"]
        for name in ("log.csv",) + tuple(logs):
            ckpt.truncate_csv(out_dir / name, ck["round"])
        print(f"[ckpt] resuming from the checkpoint of round {ck['round']}", flush=True)
    else:
        start, state, train_metrics = 1, init_state, {}
        evaluator.start_log()
        evaluator(0, ArrayRecord(state))
    arrays = ArrayRecord(state)
    for rnd in range(start, num_rounds + 1):
        replies = sorted(grid.send_and_receive(messages=strategy.configure_train(rnd, arrays, train_config, grid),
                                               timeout=3600), key=_site_order)
        agg, metrics = strategy.aggregate_train(rnd, replies)
        if agg is not None:
            arrays = agg
        if metrics is not None:
            train_metrics[rnd] = dict(metrics)
        evaluator(rnd, arrays)
        state = arrays.to_torch_state_dict()
        ckpt.save(ck_path, {"round": rnd, "state": state, "strategy": strategy.resume_state(),
                            "train_metrics": train_metrics, "last_dice": evaluator.last_dice})
        if ckpt.stop_requested() and rnd < num_rounds:
            STOPPED["flag"] = True
            print(f"[ckpt] checkpoint saved at the end of round {rnd}; stopping as requested by the scheduler", flush=True)
            return state, train_metrics
    return state, train_metrics


class Resumable:
    """Strategy mixin: the state a resumed run needs. Stateless by default; stateful strategies (e.g. smoothed quality scores) override both methods."""

    def resume_state(self) -> dict:
        return {}

    def load_resume_state(self, s: dict):
        pass


def finish(out_dir: Path, state: dict, train_metrics: dict, evaluator: ServerEvaluator, args, extra_config=None):
    """End of training: save the final model, per-patient test Dice, training loss and configuration, plot, and delete the checkpoint."""
    out_dir = Path(out_dir)
    torch.save(state, out_dir / "model.pt")
    with open(out_dir / "patient_dice.json", "w", encoding="utf-8") as f:
        json.dump({p: {"site": evaluator.site_of[p], "dice": d} for p, d in evaluator.last_dice.items()}, f, indent=2)
    with open(out_dir / "train_loss.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "train_loss_weighted"])
        for r, m in sorted(train_metrics.items()):
            w.writerow([r, m["train_loss"]])
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args) | (extra_config or {}), f, indent=2)
    plot(out_dir, args.strategy)
    (out_dir / "ckpt.pt").unlink(missing_ok=True)
    print(f"results saved to {out_dir}", flush=True)


def plot(out_dir, title):
    """Left: training loss per round (mean over clients weighted by slices); right: test Dice of the global model (overall and per institution)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(out_dir / "log.csv") as f:
        rows = list(csv.DictReader(f))
    with open(out_dir / "train_loss.csv") as f:
        loss = list(csv.DictReader(f))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot([int(r["round"]) for r in loss], [float(r["train_loss_weighted"]) for r in loss])
    a1.set(xlabel="round", ylabel="train loss (Dice + BCE)", title=f"{title}: client training loss")
    rd = [int(r["round"]) for r in rows]
    a2.plot(rd, [float(r["test_dice"]) for r in rows], lw=2.5, color="black", label="all (patient mean)")
    for s in SITES:
        a2.plot(rd, [float(r[f"dice_{s}"]) for r in rows], lw=1, label=s)
    a2.set(xlabel="round", ylabel="3D Dice", title=f"{title}: global model test Dice", ylim=(0, 1))
    a2.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "curve.png", dpi=150)
    plt.close(fig)


def exit_if_stopped():
    if STOPPED["flag"]:
        ckpt.exit_for_resume("at the end of this round")

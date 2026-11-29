"""Training checkpoints and checkpoint-and-exit (used by scripts/sched.py to pause runs and move them between GPUs).

  save(path, obj)        atomic write (temporary file, then rename), so a killed process never leaves half a checkpoint
  stop_requested()       whether the scheduler asked this run to stop (the file named by PFL_STOP_FILE exists)
  exit_for_resume()      exit with code 75: the scheduler puts the run back into the queue and it resumes from the checkpoint
  truncate_csv(...)      before resuming, cut the logs back to the round of the checkpoint (drop the half-written interrupted round)
  rng_state() / set_rng_state(...)  save / restore the global random states of Python, NumPy and PyTorch (CPU and GPU)

A resumed run is bitwise identical to an uninterrupted one because the checkpoint contains all state that determines
the rest of the computation (model, optimiser, learning-rate schedule, random states and, in federated runs, the state
of the server strategy), and the random state of each hospital in each round depends only on (training seed, round,
hospital).
"""
import csv
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

EXIT_RESUME = 75


def save(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def stop_requested() -> bool:
    f = os.environ.get("PFL_STOP_FILE")
    return bool(f) and Path(f).exists()


def exit_for_resume(where: str):
    print(f"[ckpt] checkpoint saved at {where}; exiting as requested by the scheduler (exit code {EXIT_RESUME}); the next start resumes from it", flush=True)
    sys.stdout.flush()
    os._exit(EXIT_RESUME)


def truncate_csv(path, last: int, col: str = "round"):
    """Keep only the header and the rows with col <= last."""
    path = Path(path)
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    k = rows[0].index(col)
    keep = [rows[0]] + [r for r in rows[1:] if r and int(r[k]) <= last]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(keep)


def rng_state() -> dict:
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def set_rng_state(s: dict):
    random.setstate(s["py"])
    np.random.set_state(s["np"])
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])

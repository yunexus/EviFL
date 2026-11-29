"""The two data placements of local_train are bitwise identical (BraTS does not fit on the GPU as a whole, so the data are kept in host memory and sent to the GPU batch by batch).

Using the global models and training logs saved by stage-1 FedAvg (seed 0, with --keep-globals): with the data in host
memory and device="cuda", several (hospital, round) pairs are retrained, and the update hashes must equal those recorded
in the original training log (data entirely on the GPU); they are also compared with data placed on the GPU in this process.
Needs a GPU; skipped without one.
Run: CUDA_VISIBLE_DEVICES=0 python -m pytest tests/test_local_train_device.py -v (about 1 minute)
"""
import csv
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
import ckpt  # noqa: E402
from dataset import ROOT, load_site_slices  # noqa: E402
from fl_runner import SITES  # noqa: E402
from local_train import local_train, state_hash  # noqa: E402

RUN = ROOT / "results" / "step0.1" / "fedavg" / "seed0"
CFG = dict(num_rounds=50, lr=1e-3, local_epochs=1, batch_size=16)
CASES = [("CS", 1), ("FG", 25), ("HT", 50)]

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
              pytest.mark.skipif(not (RUN / "train_log.csv").exists(),
                                 reason="needs the run of: python src/fl/fl_sim.py --strategy fedavg --seed 0 --keep-globals")]


def logged():
    with open(RUN / "train_log.csv") as f:
        return {(int(r["round"]), r["site"]): r for r in csv.DictReader(f)}


@pytest.mark.parametrize("site,rnd", CASES)
def test_cpu_resident_matches_log(site, rnd):
    entry = logged()[(rnd, site)]
    glob = ckpt.load(RUN / "globals" / f"round{rnd:03d}.pt")
    assert state_hash(glob) == entry["global_hash"]
    imgs, masks = load_site_slices(site, "train")
    x, y = torch.from_numpy(imgs), torch.from_numpy(masks)
    kw = dict(seed=0, server_round=rnd, site_index=SITES.index(site), **CFG)
    cpu_state, _ = local_train(glob, x, y, device="cuda", **kw)
    gpu_state, _ = local_train(glob, x.cuda(), y.cuda(), **kw)
    assert state_hash(cpu_state) == state_hash(gpu_state) == entry["update_hash"]

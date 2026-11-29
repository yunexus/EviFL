"""Flower federated simulation: every institution is a client; joint training of the 2D U-Net (FedAvg or Trimmed-Mean).

One round:
  1. the server sends the current global model to the clients (one per institution);
  2. each client trains for local_epochs epochs on its own training data only;
  3. the clients send the trained parameters back (the data never leave the institution);
  4. the server aggregates them into the new global model:
       FedAvg       mean weighted by the number of training slices of each client
       Trimmed-Mean per parameter, the largest and smallest values are removed and the rest averaged
  5. the server evaluates the new global model on the test patients of all institutions (per-patient 3D Dice).

Same as centralized training (train_central.py): model, loss (Dice + BCE), batch size, data augmentation, bf16 mixed
precision, cosine learning-rate decay (per round) and evaluation (per-patient 3D Dice). Difference: every client
creates a new optimiser in every round (the AdamW state is not kept across rounds), as is common in federated learning.

Reproducible and resumable: local training is in local_train.py; the random state of each hospital in each round
depends only on (training seed, round, hospital), so it can be re-run on its own (forensic replay). The server-side
round loop in fl_runner.py checkpoints every round, so the scheduler can pause runs and move them to another GPU and
resumed runs are bitwise identical.

Trimmed-Mean beta: Flower trims int(beta x number of clients) values on each side. With 4 clients the Flower default
beta = 0.2 gives int(0.8) = 0, i.e. a plain mean; here the default is beta = 0.25, which trims 1 value on each side.

Usage:
  python src/fl/fl_sim.py --strategy fedavg  [--rounds 50] [--local-epochs 1] [--seed 0]
  python src/fl/fl_sim.py --strategy trimmed [--beta 0.25]
Outputs in results/step0.1/<strategy>/seed<seed>/:
  log.csv          test Dice of the global model in every round (overall and per institution)
  client_log.csv   institution, slices, steps, training loss, learning rate and time of every client in every round
  train_loss.csv   mean client training loss of every round
  train_log.csv    training log of every hospital and round (hash of the received global model, round seed, hash of the
                   update), used by the replay
  curve.png, patient_dice.json, model.pt (final global model), config.json
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedTrimmedAvg
from flwr.simulation import run_simulation

# Ray runs the clients in separate worker processes; src/evifl/paths.py exports the source folders in PYTHONPATH so that they can import dataset, model, ...
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "evifl"))
import paths  # noqa: E402,F401  (also exports PYTHONPATH for the Ray worker processes)

import ckpt   # noqa: E402
import envfp   # noqa: E402
from dataset import load_site_slices   # noqa: E402
from fl_runner import SITES, STOPPED, Resumable, ServerEvaluator, exit_if_stopped, finish, run_rounds   # noqa: E402
from local_train import local_train, state_hash   # noqa: E402
from model import build_unet   # noqa: E402
from train_central import run_dir, set_seed   # noqa: E402

CLIENT_LOG_HEADER = ["round", "site", "n_slices", "n_steps", "train_loss", "lr", "seconds"]
TRAIN_LOG_HEADER = ["round", "site", "round_seed", "global_hash", "update_hash", "env_fp"]


# =====================================================================
# client (ClientApp): runs in a Ray worker process and trains the local model of one institution per call
# =====================================================================

def client_data(site, device):
    """Training slices of an institution, moved to the GPU.

    The cache lives in a module variable of dataset.py: Ray copies the functions and globals of this file into the
    worker processes, so a cache defined here would be empty at every call; dataset is imported by module name, so its
    cache persists inside a worker.
    """
    images, masks = load_site_slices(site, "train")
    return torch.from_numpy(images).to(device), torch.from_numpy(masks).to(device)


def train_and_log(msg: Message, site: str, images, masks, extra_metrics=None, poison=None):
    """Common client part: one round of local training -> write client_log / train_log -> reply (with site-index, used by the server to sort)."""
    cfg = msg.content["config"]
    server_round = int(cfg["server-round"])
    t0 = time.time()
    global_state = msg.content["arrays"].to_torch_state_dict()
    state, info = local_train(global_state, images, masks, seed=int(cfg["seed"]), server_round=server_round,
                              site_index=SITES.index(site), num_rounds=int(cfg["num-rounds"]), lr=float(cfg["lr"]),
                              local_epochs=int(cfg["local-epochs"]), batch_size=int(cfg["batch-size"]),
                              where=f"client {site} round {server_round}", device="cuda")   # the data may be in host memory or on the GPU; the results are bitwise identical
    if poison is not None:                     # malicious update: the parameters are rewritten after training (the update hash in the log changes accordingly and the replay finds an inconsistency)
        state = poison(global_state, state)
    out = Path(str(cfg["out-dir"]))
    # one log line per client and round (with num_gpus=1.0 the clients run one after another and never write at the same time)
    with open(out / "client_log.csv", "a", newline="") as f:
        csv.writer(f).writerow([server_round, site, len(images), info["n_steps"], info["train_loss"], info["lr"],
                                round(time.time() - t0, 1)])
    log_row = [server_round, site, info["round_seed"], state_hash(global_state), state_hash(state), envfp.fingerprint()]
    with open(out / "train_log.csv", "a", newline="") as f:
        csv.writer(f).writerow(log_row)
    if int(cfg.get("keep-globals", 0)):          # replay experiments: save the global model received in this round (identical for all hospitals, stored once)
        g = out / "globals" / f"round{server_round:03d}.pt"
        if not g.exists():
            g.parent.mkdir(exist_ok=True)
            ckpt.save(g, global_state)
    # num-examples: FedAvg weights by it (number of training slices of the institution)
    metrics = MetricRecord({"train_loss": info["train_loss"], "num-examples": len(images), "lr": info["lr"],
                            "site-index": SITES.index(site), **(extra_metrics or {})})
    # the training-log line is submitted together with the update: the federated server checks that its update hash equals the received model (strategies.FullProtocol);
    # otherwise a hospital could submit model A to the server but write the hash of B in the log and escape by being replayed against B. Only a few strings more; training results are unaffected.
    log = ConfigRecord({"round": str(server_round), "round-seed": str(info["round_seed"]), "global-hash": log_row[3],
                        "update-hash": log_row[4], "env-fp": log_row[5]})
    return Message(content=RecordDict({"arrays": ArrayRecord(state), "metrics": metrics, "log": log}), reply_to=msg)


client_app = ClientApp()


@client_app.train()
def client_train(msg: Message, context: Context):
    """Receive the global model from the server -> train local_epochs epochs on the institution's data -> return the new parameters and training information."""
    # in simulation mode Flower gives each client a partition-id (0..3), mapped to an institution
    site = SITES[int(context.node_config["partition-id"])]
    images, masks = client_data(site, torch.device("cuda"))
    return train_and_log(msg, site, images, masks)


# =====================================================================
# server (ServerApp): runs in the main process, aggregates and evaluates the global model on the test set
# =====================================================================

ARGS = None   # command-line arguments, filled in by main() and used on the server side


class RequireAllClients:
    """Mixin: every round must receive valid replies from all hospitals, otherwise stop with an error.

    By default Flower continues the aggregation with the remaining clients when one fails, silently; this once happened
    when a worker process ran out of memory, and the run deviated without notice.
    """

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        n_ok = sum(1 for m in replies if not m.has_error())
        if n_ok != len(SITES):
            raise RuntimeError(f"round {server_round}: only {n_ok}/{len(SITES)} hospitals returned valid results; stopping")
        return super().aggregate_train(server_round, replies)


class StrictFedAvg(RequireAllClients, Resumable, FedAvg):
    pass


class StrictTrimmed(RequireAllClients, Resumable, FedTrimmedAvg):
    pass


def start_logs(out_dir: Path, resuming: bool):
    """Write the header of the client log on the first run (on resume run_rounds cuts it back to the checkpointed round)."""
    if not resuming:
        for name, header in (("client_log.csv", CLIENT_LOG_HEADER), ("train_log.csv", TRAIN_LOG_HEADER)):
            with open(out_dir / name, "w", newline="") as f:
                csv.writer(f).writerow(header)


def train_config(args, out_dir, **extra):
    return ConfigRecord({"lr": args.lr, "local-epochs": args.local_epochs, "num-rounds": args.rounds,
                         "batch-size": args.batch_size, "seed": args.seed, "out-dir": str(out_dir),
                         "keep-globals": int(args.keep_globals), **extra})


server_app = ServerApp()


@server_app.main()
def server_main(grid: Grid, context: Context):
    args = ARGS
    out_dir = Path(args.out_dir) if args.out_dir else run_dir(args.strategy, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(SITES)
    common = dict(fraction_train=1.0, fraction_evaluate=0.0,   # all clients train in every round; evaluation is done on the server
                  min_train_nodes=n, min_available_nodes=n)
    if args.strategy == "fedavg":
        strategy = StrictFedAvg(**common)
    else:
        cut = int(args.beta * n)   # same computation of lowercut as trim_mean in the Flower source
        if cut == 0:
            raise ValueError("beta is too small: no client would be trimmed, i.e. a plain mean; increase --beta")
        strategy = StrictTrimmed(beta=args.beta, **common)
        print(f"Trimmed-Mean: beta={args.beta}, {n} clients, {cut} trimmed on each side, mean of the middle {n - 2 * cut}", flush=True)

    set_seed(args.seed)
    init_state = build_unet().state_dict()   # initial global model: random parameters determined by the training seed
    evaluator = ServerEvaluator(out_dir)
    start_logs(out_dir, (out_dir / "ckpt.pt").exists())
    state, metrics = run_rounds(strategy, grid, init_state, args.rounds, train_config(args, out_dir), evaluator,
                                out_dir, logs=("client_log.csv", "train_log.csv"))
    if not STOPPED["flag"]:
        finish(out_dir, state, metrics, evaluator, args)


def add_common_args(ap):
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=0.25, help="Trimmed-Mean: fraction trimmed on each side")
    ap.add_argument("--seed", type=int, default=0, help="training seed (separate from the split seed SPLIT_SEED)")
    ap.add_argument("--keep-globals", action="store_true", help="save the global model of every round (for the replay experiments)")
    ap.add_argument("--out-dir", default=None, help="output folder (default: results/ named by method and seed)")


def simulate(server_app, client_app):
    # clients use the whole GPU in turn (num_gpus=1.0 -> one client trains at a time), avoiding GPU and host memory shortage
    run_simulation(server_app=server_app, client_app=client_app, num_supernodes=len(SITES),
                   # Ray uses the loopback address: by default it would pick the address of the wireless interface, and a disconnection of more than 60 s makes Ray drop the node and fail the tasks;
                   # all clients run on this machine and need no network interface
                   backend_config={"client_resources": {"num_cpus": 2, "num_gpus": 1.0},
                                   "init_args": {"_node_ip_address": "127.0.0.1"}})
    exit_if_stopped()


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["fedavg", "trimmed"], default="fedavg")
    add_common_args(ap)
    ARGS = ap.parse_args()
    simulate(server_app, client_app)


if __name__ == "__main__":
    main()

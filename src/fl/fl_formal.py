"""Entry point of the federated runs of the paper: one run = (dataset, experiment, scenario, method, seed).

Dataset: environment variable PFL_DATASET: lgg (default, 4 hospitals), brats2021 (6 institutions), africa (3 centres)
  or brats_africa (combined federation, 9 clients). Institution list, slice caches, quality calibration and rule
  thresholds are read per dataset (config_paths.py, dataset.py, audit/calibration.py, audit/aggregation_rules.py).
Methods (--method):
  baselines and EviFL: fedavg, krum, trimmed, fltrust, ours (= EviFL, the full protocol in strategies.py); the f of Krum
    depends on the number of clients
  ablations: ours_integrity (integrity audit only, no quality weighting), ours_combo (combined variant), ours_nocons
    (no consistency check), ours_nofloor (no floor rule), ours_fixed (fixed audit intensity),
    ours_drop_<sub-score> (brightness / contrast / sharpness / noise / completeness)
  misreporting: selfreport (self-reported quality weighting, not verified) and ours, both with --liar hospital:value
  label sub-score: ours includes it; ours_nolabel and ours_combo_nolabel are the variants without it
  check_v2: EviFL without adaptive auditing and consistency check; must be bitwise identical to quality_v2 of
    fl_e00.py (self-check of the integration; also used for the attack-free calibration runs)
  The centralized reference is trained with src/fl/train_central.py --out-dir results/formal/<dataset>/<exp>/central/seed<k>.
Scenarios (--scenario, SCENARIOS of src/data/degrade.py; only institutions of the dataset):
  LGG: S0, S1, S2, S6b, SB, SMo, SLab; BraTS 2021: S0, BS1S, BR1, BS1L, BR2, BR3, BS2, BSB, BSLab
  (paper names in src/data/scenario_names.py)
Data-substitution attacks: --attack hospital:start round:payload (client attacks of fl_e00.py); EviFL then gives the
  verdicts of the simulated forensic replay.
The client is the client_app of src/fl/fl_e00.py (scenario data, attacks, reported metrics); the training data stay in
host memory and are moved to the GPU batch by batch (bitwise identical to keeping them on the GPU,
tests/test_local_train_device.py).

Usage: python src/fl/fl_formal.py --exp L-E03 --scenario S1 --method ours --seed 0
       PFL_DATASET=brats2021 python src/fl/fl_formal.py --exp B-E12 --scenario BS1L --method ours --seed 0
Output: results/formal/<dataset>/<exp>/<scenario>[_attack_<hospital>_<round>_<payload>]/<method>/seed<k>/ (log.csv,
        client_log.csv, train_log.csv, method logs, model.pt, patient_dice.json, config.json, curve.png); EviFL also
        writes protocol_log.csv (per round and hospital: admitted, c_q, Q, smoothed score, similarity, penalty,
        weight, contribution, flag, forensics, floor rule)
"""
import argparse
import csv
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401  (puts all source folders on sys.path)
import fl_e00   # noqa: E402  (sets the module search path and PYTHONPATH, and provides the client_app)

sys.path.insert(0, str(HERE))
from flwr.app import Context   # noqa: E402
from flwr.serverapp import Grid, ServerApp   # noqa: E402

from config_paths import DATASET   # noqa: E402
from dataset import ROOT, load_slices, load_split, select   # noqa: E402
from degrade import SCENARIOS   # noqa: E402
from fl_runner import SITES, STOPPED, ServerEvaluator, finish, run_rounds   # noqa: E402
from fl_sim import add_common_args, simulate, start_logs, train_config   # noqa: E402
from model import build_unet   # noqa: E402
from strategies import PROTO_HEADER, FLTrust, FullProtocol, StrictKrum, krum_f   # noqa: E402
from train_central import set_seed   # noqa: E402
import torch   # noqa: E402

DROPS = ("brightness", "contrast", "sharpness", "noise", "completeness")
OURS = {"ours": {}, "ours_integrity": {"quality": False}, "ours_combo": {"combo": True}, "ours_nocons": {"consistency": False},
        "ours_nofloor": {"floor": False}, "ours_fixed": {"adaptive": False}, "selfreport": {"self_report": True},
        "ours_nodetect": {"detect": "none"}, "ours_spotonly": {"detect": "spot"}, "ours_floorfix": {"floorfix": True},   # 2026-11-17 E2/E3
        "ours_nolabel": {"label": False}, "ours_combo_nolabel": {"combo": True, "label": False},
        **{f"ours_drop_{d}": {"drop": d} for d in DROPS}, "check_v2": {"adaptive": False, "consistency": False, "label": False}}
METHODS = ("fedavg", "krum", "trimmed", "fltrust") + tuple(OURS)
SCENARIO_CHOICES = tuple(k for k, v in SCENARIOS.items() if set(v) <= set(SITES))   # scenarios involving only institutions of this dataset


class StrictProtocol(fl_e00.RequireAllClients, FullProtocol):
    pass


class StrictFLTrust(fl_e00.RequireAllClients, FLTrust):
    pass


class StrictKrumAll(fl_e00.RequireAllClients, StrictKrum):
    pass


def run_dir(exp, scenario, method, seed, attack=""):
    """The folder of an attack run includes the payload; otherwise different attacks with the same seed would overwrite each other."""
    tag = scenario + ("_attack_" + attack.replace(":", "_") if attack else "")
    return ROOT / "results" / "formal" / DATASET / exp / tag / method / f"seed{seed}"


ARGS = None
server_app = ServerApp()


@server_app.main()
def server_main(grid: Grid, context: Context):
    args = ARGS
    out_dir = Path(args.out_dir) if args.out_dir else run_dir(args.exp, args.scenario, args.method, args.seed, args.attack)
    out_dir.mkdir(parents=True, exist_ok=True)
    resuming = (out_dir / "ckpt.pt").exists()
    n = len(SITES)
    common = dict(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=n, min_available_nodes=n)
    logs = ["client_log.csv", "train_log.csv"]

    def method_log(name, header):
        logs.append(name)
        if not resuming:
            with open(out_dir / name, "w", newline="") as f:
                csv.writer(f).writerow(header)
        return out_dir / name

    m = args.method
    if m == "fedavg":
        strategy = fl_e00.StrictFedAvg(**common)
    elif m == "trimmed":
        strategy = fl_e00.StrictTrimmed(beta=args.beta, **common)
    elif m == "krum":
        strategy = StrictKrumAll(num_malicious_nodes=krum_f(n), sites=SITES, log_path=method_log("krum_log.csv", ["round", "site"]), **common)
        print(f"Krum: f = {krum_f(n)} (n = {n})", flush=True)
    elif m == "fltrust":
        split, data = load_split(), load_slices(parts=("clean",))
        idx = select(data, [p for c in split["clients"].values() for p in c["clean"]])
        strategy = StrictFLTrust(sites=SITES, param_keys=fl_e00.PARAM_KEYS, seed=args.seed,
                                 root_images=torch.from_numpy(data["images"][idx]), root_masks=torch.from_numpy(data["masks"][idx]),
                                 train_kw=dict(num_rounds=args.rounds, lr=args.lr, local_epochs=args.local_epochs,
                                               batch_size=args.batch_size),
                                 log_path=method_log("fltrust_log.csv", ["round", "site", "trust", "trust_share"]), **common)
        print(f"FLTrust: root dataset = reference set, {len(idx)} slices", flush=True)
    else:
        liar = None
        if args.liar:
            site, v = args.liar.split(":")
            liar = (site, float(v))
        attack = args.attack or None          # attack specification (attack_spec.py)
        strategy = StrictProtocol(scenario=args.scenario, seed=args.seed, sites=SITES, param_keys=fl_e00.PARAM_KEYS,
                                  clean_eval=ServerEvaluator(out_dir, part="clean", log_name="-"),
                                  log_path=method_log("protocol_log.csv", PROTO_HEADER), liar=liar, attack=attack,
                                  beta=args.beta, **OURS[m], **common)
        print(f"{m}: {OURS[m] or 'full protocol'}" + (f"; misreporting {liar}" if liar else "") + (f"; data-substitution attack {args.attack}" if attack else ""),
              flush=True)

    set_seed(args.seed)
    init_state = build_unet().state_dict()
    evaluator = ServerEvaluator(out_dir)
    start_logs(out_dir, resuming)
    state, metrics = run_rounds(strategy, grid, init_state, args.rounds,
                                train_config(args, out_dir, scenario=args.scenario, attack=args.attack), evaluator, out_dir,
                                logs=tuple(logs))
    if not STOPPED["flag"]:
        finish(out_dir, state, metrics, evaluator, args, {"dataset": DATASET, "spot_p": os.environ.get("PFL_SPOT_P", "0.10"),
                                                              "ref_variant": os.environ.get("PFL_REF_VARIANT", "")})


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="experiment id (name of the result folder), e.g. L-E03")
    ap.add_argument("--scenario", choices=SCENARIO_CHOICES, required=True)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--attack", default="", help="data-substitution attack: hospital:start round:payload (e.g. HT:10:noise)")
    ap.add_argument("--liar", default="", help="misreporting experiment: hospital:self-reported value (e.g. HT:0.95)")
    add_common_args(ap)
    args = ap.parse_args()
    args.strategy = args.method          # used in the plot title by finish()
    ARGS = args
    simulate(server_app, fl_e00.client_app)


if __name__ == "__main__":
    main()

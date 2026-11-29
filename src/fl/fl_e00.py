"""Client application of the federated runs, and the first comparison of aggregation rules on LGG.

The client_app defined here is used by all federated runs (fl_formal.py imports it): it trains on the scenario data of
its hospital, applies the data-substitution / malicious-update attacks and reports the plaintext quality metrics.
Run directly, this script performs the first comparison on LGG (3 scenarios x several aggregation methods):
  scenarios  S0 original data; S1 HT strong noise; S2 HT medium noise + FG blur with one modality removed in 30% of
             the patients (src/data/degrade.py)
  methods    fedavg      mean weighted by slices
             trimmed     Trimmed-Mean, beta = 0.25 (1 of 4 clients trimmed on each side)
             quality     quality weighting with reported metrics: weight = slices x max(Q^2, 0.1) (quality_strategy.py)
             combo       combined variant: trimmed mean weighted by quality
             quality_v2  sampled quality weighting: 50 slices scored per round, calibrated bounds + tolerance,
                         exponential smoothing at the server (quality_v2.py)
             combo_v2    weights of quality_v2 followed by a weighted trimmed mean
Degradations affect only the training data of the affected hospitals; the test sets stay clean. All other settings
(model, loss, learning rate, 50 rounds, 1 local epoch per round, bf16, deterministic mode) are those of fl_sim.py.

quality_v2 runs additionally write detect_log.csv (logging only, aggregation unchanged): per round and hospital the
update-consistency similarity (src/evifl/audit/aggregation_rules.py) and the reference-set contribution
(src/evifl/audit/contribution.py); the attack-free S0 runs calibrate the thresholds sim_thr and contrib_thr.

Data-substitution attacks: --attack hospital:start round:payload. From the start round the hospital trains on other
data, while registration and auditing still use the committed original data (so the auditor's quality score stays
high). Payloads, by increasing harm:
  noise       strong noise on all training images (sigma = 0.2, labels unchanged)
  maskdrop50  tumour labels of a random half of the slices cleared (images unchanged)
  maskzero    tumour labels of all slices cleared
  maskflip    labels inverted (tumour <-> background)

Usage: python src/fl/fl_e00.py --scenario S1 --strategy quality --seed 0
Output: results/step1/05/<scenario>/<method>/seed<k>/ (as fl_sim.py; quality methods also write quality_log.csv,
        quality_v2 also detect_log.csv)
"""

from attack_spec import active as attack_active   # noqa: E402
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from flwr.app import Context, Message
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedTrimmedAvg

HERE = Path(__file__).resolve().parent
# the Ray worker processes import modules by name; src/evifl/paths.py puts the source folders on PYTHONPATH
sys.path.insert(0, str(HERE.parent / "evifl"))
import paths  # noqa: E402,F401  (also exports PYTHONPATH for the Ray worker processes)

from audit.aggregation_rules import loo_similarity   # noqa: E402
from audit.contribution import loo_contributions   # noqa: E402
from dataset import ROOT   # noqa: E402
from fl_runner import SITES, STOPPED, Resumable, ServerEvaluator, finish, run_rounds   # noqa: E402
from fl_sim import RequireAllClients, add_common_args, simulate, start_logs, train_and_log, train_config   # noqa: E402
from model import build_unet   # noqa: E402
from quality_strategy import FLOOR, GAMMA, QLOG_HEADER, QualityTrimmed, QualityWeightedFedAvg   # noqa: E402
from scenario_data import QUALITY_SIZE, scenario_train   # noqa: E402
from quality_v2 import V2_HEADER, SampledSmoothedCombo, SampledSmoothedQuality   # noqa: E402
from train_central import set_seed   # noqa: E402

PARAM_KEYS = {k for k, _ in build_unet().named_parameters()}   # trainable parameters (the consistency check uses only these, not the BatchNorm statistics)
DETECT_HEADER = ["round", "site", "sim", "smoothed_q", "sim_all", "buf_share", "clean_dice_full", "clean_dice_loo", "contrib"]


class StrictFedAvg(RequireAllClients, Resumable, FedAvg):
    pass


class StrictTrimmed(RequireAllClients, Resumable, FedTrimmedAvg):
    pass


class StrictQuality(RequireAllClients, Resumable, QualityWeightedFedAvg):
    pass


class StrictCombo(RequireAllClients, Resumable, QualityTrimmed):
    pass


class StrictQualityV2(RequireAllClients, SampledSmoothedQuality):
    pass


class StrictComboV2(RequireAllClients, SampledSmoothedCombo):
    pass


class DetectLogged(StrictQualityV2):
    """quality_v2 + logging of the detection quantities (logging only, aggregation unchanged): similarity and reference-set contribution."""

    def __init__(self, detect_path, clean_eval, **kwargs):
        super().__init__(**kwargs)
        self.detect_path, self.clean_eval = detect_path, clean_eval

    def configure_train(self, server_round, arrays, config, grid):
        self._global = arrays
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        keys = list(self._global.keys())
        is_param = np.concatenate([np.full(self._global[k].numpy().size, k in PARAM_KEYS) for k in keys])
        g = np.concatenate([self._global[k].numpy().astype(np.float64).ravel() for k in keys])
        upd, states = {}, {}
        for m in replies:
            if not m.has_error():
                c = m.content
                site = SITES[int(c["metrics"]["site-index"])]
                upd[site] = np.concatenate([c["arrays"][k].numpy().astype(np.float64).ravel() for k in keys]) - g
                states[site] = c["arrays"].to_torch_state_dict()
        sims = loo_similarity({s: u[is_param] for s, u in upd.items()})
        sims_all = loo_similarity(upd)
        share = {s: float(np.linalg.norm(u[~is_param]) / np.linalg.norm(u)) for s, u in upd.items()}
        arrays, metrics = super().aggregate_train(server_round, replies)          # aggregate as usual (writes qweight and updates the smoothed quality scores)
        weights = {SITES[int(m.content["metrics"]["site-index"])]: float(m.content["metrics"]["qweight"])
                   for m in replies if not m.has_error()}
        d_full, d_loo, contrib = loo_contributions(arrays.to_torch_state_dict(), states, weights, self.clean_eval.dice_of)
        with open(self.detect_path, "a", newline="") as f:
            w = csv.writer(f)
            for s in SITES:
                w.writerow([server_round, s, sims[s], self.smoother.value[s], sims_all[s], share[s], d_full, d_loo[s], contrib[s]])
        return arrays, metrics


def run_dir(scenario, strategy, seed):
    return ROOT / "results" / "step1" / "05" / scenario / strategy / f"seed{seed}"


# =====================================================================
# client: as in fl_sim.py, but trains on the scenario data and reports the quality metrics
# =====================================================================
client_app = ClientApp()
_attack_cache = {}


ATTACKS = ("noise", "maskdrop50", "maskzero", "maskflip", "noise20", "maskflip20")   # the last two change only a random 20% of the slices (attack_spec.py)


def attacked_data(site, images_np, masks_np, kind):
    """Data-substitution attacks: the (images, labels) the hospital actually trains on (computed once per process)."""
    if (site, kind) not in _attack_cache:
        from degrade import add_noise, sub_rng
        x, y = images_np, masks_np
        if kind.startswith("scen"):                      # substitute the hospital's degraded data of a scenario of the paper (e.g. scenS1, scenBS1L: brain-only Rician noise sigma = 0.20)
            x, y = scenario_train(site, kind[4:])[:2]
            _attack_cache[(site, kind)] = (x, y)
            return x, y
        assert kind in ATTACKS, kind
        rng = sub_rng("trace-attack", site)
        if kind == "noise":
            x = np.stack([add_noise(im, 0.20, rng) for im in images_np])
        elif kind == "maskdrop50":
            y = masks_np.copy()
            y[rng.random(len(y)) < 0.5] = 0
        elif kind == "maskzero":
            y = np.zeros_like(masks_np)
        elif kind == "maskflip":
            y = (1 - masks_np).astype(masks_np.dtype)
        else:                                            # noise20 / maskflip20: only a random 20% of the slices are changed
            pick = rng.random(len(images_np)) < 0.2
            if kind == "noise20":
                x = images_np.copy()
                x[pick] = np.stack([add_noise(im, 0.20, rng) for im in images_np[pick]])
            else:
                y = masks_np.copy()
                y[pick] = (1 - masks_np[pick]).astype(masks_np.dtype)
        _attack_cache[(site, kind)] = (x, y)
    return _attack_cache[(site, kind)]


def _scaled_update(scale):
    """Malicious update: theta' = theta_g + scale*(theta - theta_g), floating-point parameters only; scale = -1 flips the update, scale = 3 amplifies it.
    The data are the registered good data, so the quality score stays high; the update is not the result of the prescribed training, so the replay finds an inconsistency."""
    def f(g, s):
        return {k: (g[k] + scale * (v - g[k])) if v.is_floating_point() else v for k, v in s.items()}
    return f


POISON_KINDS = {"signflip": _scaled_update(-1.0), "scale3": _scaled_update(3.0)}


@client_app.train()
def client_train(msg: Message, context: Context):
    site = SITES[int(context.node_config["partition-id"])]
    cfg = msg.content["config"]
    images_np, masks_np, report, _ = scenario_train(site, str(cfg["scenario"]))
    attack = str(cfg.get("attack", ""))
    poison = None
    if attack_active(attack, site, int(cfg["server-round"]), seed=int(cfg["seed"])):
        kind = attack.split(":")[2]
        if kind in POISON_KINDS:
            poison = POISON_KINDS[kind]
        else:
            images_np, masks_np = attacked_data(site, images_np, masks_np, kind)
    device = torch.device("cuda")
    images, masks = torch.from_numpy(images_np).to(device), torch.from_numpy(masks_np).to(device)
    # reported: training loss, slices, institution index and the quality metrics of the training data (used only by quality / combo)
    return train_and_log(msg, site, images, masks, extra_metrics=report, poison=poison)


# =====================================================================
# server
# =====================================================================
ARGS = None
server_app = ServerApp()


@server_app.main()
def server_main(grid: Grid, context: Context):
    args = ARGS
    out_dir = Path(args.out_dir) if args.out_dir else run_dir(args.scenario, args.strategy, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    resuming = (out_dir / "ckpt.pt").exists()
    n = len(SITES)
    common = dict(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=n, min_available_nodes=n)
    logs = ["client_log.csv", "train_log.csv"]
    if args.strategy == "fedavg":
        strategy = StrictFedAvg(**common)
    elif args.strategy == "trimmed":
        if int(args.beta * n) == 0:
            raise ValueError("beta is too small: no client would be trimmed")
        strategy = StrictTrimmed(beta=args.beta, **common)
    elif args.strategy in ("quality_v2", "combo_v2"):
        qlog = out_dir / "quality_log.csv"
        logs.append(qlog.name)
        if not resuming:
            qlog.write_text(V2_HEADER)
        if args.strategy == "quality_v2":
            dlog = out_dir / "detect_log.csv"
            logs.append(dlog.name)
            if not resuming:
                with open(dlog, "w", newline="") as f:
                    csv.writer(f).writerow(DETECT_HEADER)
            strategy = DetectLogged(detect_path=dlog, clean_eval=ServerEvaluator(out_dir, part="clean", log_name="-"),
                                    scenario=args.scenario, seed=args.seed, sites=SITES, log_path=qlog, **common)
        else:
            strategy = StrictComboV2(beta=args.beta, scenario=args.scenario, seed=args.seed, sites=SITES, log_path=qlog, **common)
        print(f"{args.strategy}: calibrated bounds + tolerance (c_q=50) + exponential smoothing (0.7)"
              + ("" if args.strategy == "quality_v2" else f" + weighted trimmed mean (beta={args.beta})"), flush=True)
    else:
        ref = json.loads((ROOT / "results" / "step1" / "03" / f"reference_{QUALITY_SIZE}.json").read_text())["client"]
        qlog = out_dir / "quality_log.csv"
        logs.append(qlog.name)
        if not resuming:
            qlog.write_text(QLOG_HEADER)
        cls = StrictQuality if args.strategy == "quality" else StrictCombo
        extra = {} if args.strategy == "quality" else {"beta": args.beta}
        strategy = cls(ref=ref, log_path=qlog, site_of=dict(enumerate(SITES)), **extra, **common)
        print(f"{'quality weighting' if args.strategy == 'quality' else 'combined variant (quality weighting + trimmed mean)'}: "
              f"size {QUALITY_SIZE}, gamma={GAMMA}, floor {FLOOR}" + ("" if args.strategy == "quality" else f", beta={args.beta}"), flush=True)

    set_seed(args.seed)
    init_state = build_unet().state_dict()
    evaluator = ServerEvaluator(out_dir)
    start_logs(out_dir, resuming)
    state, metrics = run_rounds(strategy, grid, init_state, args.rounds,
                                train_config(args, out_dir, scenario=args.scenario, attack=args.attack), evaluator, out_dir,
                                logs=tuple(logs))
    if not STOPPED["flag"]:
        finish(out_dir, state, metrics, evaluator, args, {"quality_size": QUALITY_SIZE})


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["S0", "S1", "S2", "S3", "S3b"], required=True)
    ap.add_argument("--strategy", choices=["fedavg", "trimmed", "quality", "combo", "quality_v2", "combo_v2"], required=True)
    ap.add_argument("--attack", default="", help="data-substitution attack: hospital:start round:payload (e.g. HT:10:noise); no attack by default")
    add_common_args(ap)
    ARGS = ap.parse_args()
    simulate(server_app, client_app)


if __name__ == "__main__":
    main()

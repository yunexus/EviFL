"""Real replays with the simulated replay node (audit/tee_sim.py) for the data-substitution runs (L-E14, B-E14): every
spot-checked or flagged round of the protocol logs is actually replayed and the verdict checked.

The verdicts in the training runs are derived from the true attack state (strategies.py), so they are checked here
independently: after the attack starts the attacker must be "inconsistent", everything else "consistent". The
hospitals are registered again with their seeds (same data, new keys): the verdict depends on the update hashes and the
data commitments, not on the keys used during training. --max-honest limits the honest rounds replayed per run (BraTS
replays are slow); all rounds of the attacker are replayed.
Output: results/formal/<dataset>/<exp>_replay_<payload>.md and .csv
Usage: PFL_DATASET=lgg python src/experiments/replay_formal.py --gpu 1 --exp L-E14 --attack noise
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "20")

import argparse   # noqa: E402
import csv   # noqa: E402
import json   # noqa: E402
import sys   # noqa: E402
import time   # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np   # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
import ckpt   # noqa: E402
from audit import tee_sim   # noqa: E402
from audit.full_audit import SLICE_BYTES, HospitalNode   # noqa: E402
from audit.parallel_hospital import HospitalPool   # noqa: E402
from audit.replay import DisputeData, PublicContext, load_train_log, simulated_scored   # noqa: E402
from config_paths import DATASET   # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey   # noqa: E402
from crypto import commit, pdp   # noqa: E402
from dataset import ROOT, load_site_slices, load_split   # noqa: E402
from he.seeded import slice_seed   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--exp", default="L-E14")
    ap.add_argument("--attack", required=True)
    ap.add_argument("--max-honest", type=int, default=0, help="maximum number of honest rounds replayed per run (0 = all)")
    ap.add_argument("--run-dir", default="", help="trial runs: replay only this run folder")
    ap.add_argument("--out-tag", default="")
    args = ap.parse_args()
    d = ROOT / "results" / "formal" / DATASET
    runs = [Path(args.run_dir)] if args.run_dir else sorted(p for p in (d / args.exp).glob(f"S0_attack_*_{args.attack}/ours/seed*"))
    split = load_split()
    sites = sorted(split["clients"])
    disputes = []
    for run in runs:
        assert (run / "model.pt").exists(), f"{run} has not finished yet"
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        atk_site, atk_from, _ = cfg["attack"].split(":")
        honest = 0
        for r in csv.DictReader(open(run / "protocol_log.csv", newline="")):
            if not r["tee"]:
                continue
            rnd = int(r["round"])
            is_atk = r["site"] == atk_site and rnd >= int(atk_from)
            if not is_atk:
                honest += 1
                if args.max_honest and honest > args.max_honest:
                    continue
            disputes.append((run, cfg, r["site"], rnd, r["tee"], not is_atk))
    pp = pdp.setup(SLICE_BYTES)
    hosp, data, tags = {}, {}, {}
    pool = HospitalPool()                  # parallel registration per slice; byte-identical to one-by-one registration
    for s in sorted({x[2] for x in disputes}):
        x, y = load_site_slices(s, "train")
        train = sorted(split["clients"][s]["train"])
        pid = np.repeat(train, [split["patients"][p]["n_slices"] for p in train])
        hosp[s], data[s] = HospitalNode(s, x, pid, masks=y, pool=pool), (x, y)
        tags[s] = {i: t.to_compressed_bytes() for i, t in hosp[s].enroll(pp).tags.items()}
        hosp[s].pool = None
        print(f"registered {s}: {len(x)} slices", flush=True)
    pool.close()                           # the trusted-environment process has its own process pool
    vendor = Ed25519PrivateKey.generate()
    tee = tee_sim.SimulatedTEE(vendor, gpu=args.gpu)
    q = tee.quote
    assert tee_sim.verify_quote(q, vendor.public_key().public_bytes(*tee_sim.RAW), tee_sim.code_hash())
    rows = []
    for run, cfg, s, r, recorded, expect in disputes:
        h = hosp[s]
        x, y = data[s]
        dd = DisputeData(s, r, list(range(len(x))), x, y, {i: slice_seed(h.seed_key, s, i) for i in range(len(x))})
        ctx = PublicContext(entry=load_train_log(run / "train_log.csv")[(r, s)], global_state=ckpt.load(run / "globals" / f"round{r:03d}.pt"),
                            block_bytes=SLICE_BYTES, pdp_pk=h.pdp_kp.pk.to_compressed_bytes(), tags=tags[s],
                            dataset_root=h.dataset.root, hashes=dict(h.hashes), paths={i: commit.dataset_proof(h.dataset, i) for i in h.hashes},
                            he_pub={"cc": h.he._public_bytes()[0], "pk": h.he._public_bytes()[1]}, enc_scale=h.he.enc_scale,
                            label_channel=h.masks is not None,
                            train_cfg=dict(num_rounds=cfg["rounds"], lr=cfg["lr"], local_epochs=cfg["local_epochs"], batch_size=cfg["batch_size"],
                                           site_index=sites.index(s), seed=cfg["seed"]),
                            scored=simulated_scored(cfg["seed"], s, len(x), r))
        t0 = time.perf_counter()
        js, sig = tee.forward(tee_sim.seal_for_tee(q, dd), ctx)
        wall = time.perf_counter() - t0
        v = json.loads(js)
        ok = v["consistent"] is expect and tee_sim.verify_verdict(q, js, sig)
        rows.append(dict(run=run.parents[1].name, seed=cfg["seed"], site=s, round=r, recorded=recorded, expect=expect, consistent=v["consistent"],
                         reason=v["reason"], ok=ok, wall_s=round(wall, 1)))
        print(rows[-1], flush=True)
    tee.close()
    out = d / f"{args.exp}_replay_{args.attack}{args.out_tag}"
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["run"])
        w.writeheader()
        w.writerows(rows)
    atk, hon = [x for x in rows if not x["expect"]], [x for x in rows if x["expect"]]
    wall = [x["wall_s"] for x in rows] or [0]
    (out.with_suffix(".md")).write_text(
        f"# {args.exp} replays with the simulated replay node ({args.attack}, {DATASET})\n\n"
        f"attacker after the attack start: {sum(x['ok'] for x in atk)}/{len(atk)} judged inconsistent; others: {sum(x['ok'] for x in hon)}/{len(hon)} judged consistent; "
        f"median wall-clock time per replay {np.median(wall):.1f} s, maximum {max(wall):.1f} s.\n", encoding="utf-8")
    print(out.with_suffix(".md").read_text(encoding="utf-8"))
    sys.exit(0 if all(x["ok"] for x in rows) else 1)


if __name__ == "__main__":
    main()

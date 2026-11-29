"""Fig. 5: forensics of data-substitution training.

(a) leave-one-out contributions of each hospital and the moment of detection in one attack (LGG, HT, noise, seed 1);
(b) cumulative fraction of runs detected after the attack starts; (c) false flags of contribution detection on honest
hospitals; (d) wall-clock time of a single forensic replay.
The "contribution detection only" curves in (b) come from a rerun of experiment L-E14 with the random spot check
disabled (experiment L-E14N).
Usage: python fig5_forensics.py
"""
import json

import numpy as np

from figcommon import COLORS, F, ROOT, plt, read, save_fig, tag, train_slices

# Values of the "tee" column in protocol_log.csv (written by the experiment code):
#   starts with "spot-" -> the hospital was drawn by the random spot check in that round;
#   ends with "inconsistent" -> the forensic replay returned the verdict "inconsistent".
SPOT_PREFIX, INCONSISTENT = "spot-", "inconsistent"
ATTACK_NAMES = {"noise": "noise", "maskdrop50": "50% labels dropped"}


def first_found(rows, site, start):
    t = [int(r["round"]) for r in rows if r["site"] == site and int(r["round"]) >= start and r["tee"].endswith(INCONSISTENT)]
    return t[0] - start if t else None


def main():
    fig, axs = plt.subplots(2, 2, figsize=(10, 8.2))
    # (a) one attack
    ax = axs[0, 0]
    run = F / "lgg" / "L-E14" / "S0_attack_HT_10_noise" / "ours" / "seed1"
    rows = read(run / "protocol_log.csv")
    thr = json.loads((ROOT / "src/evifl/config/aggregation_rules.json").read_text(encoding="utf-8"))["contrib_thr"]
    for s in ("CS", "DU", "FG", "HT"):
        pts = [(int(r["round"]), float(r["contrib"])) for r in rows if r["site"] == s and r["contrib"] != ""]
        ax.plot(*zip(*pts), lw=2 if s == "HT" else 0.9, color=COLORS["ours"] if s == "HT" else None, alpha=1 if s == "HT" else 0.6,
                label="HT (attacker)" if s == "HT" else s)
    ax.axhline(thr, color="k", ls=":", lw=1, label=f"Threshold $\\tau_c$ = {thr}")
    ax.axvline(10, color="0.5", ls="--", lw=1)
    ax.text(10.5, ax.get_ylim()[1] * 0.92, "data substitution from round 10", fontsize=8, color="0.3")
    spot = [int(r["round"]) for r in rows if r["tee"].startswith(SPOT_PREFIX)]
    found = [int(r["round"]) for r in rows if r["tee"].endswith(INCONSISTENT)]
    ax.scatter(spot, [ax.get_ylim()[0] * 0.9] * len(spot), marker="|", s=60, color="k", label="Random spot-check replay")
    if found:
        ax.scatter(found, [float(next(r["contrib"] for r in rows if int(r["round"]) == found[0] and r["site"] == "HT"))],
                   marker="*", s=150, color="gold", edgecolor="k", zorder=5, label=f"Replay verdict inconsistent (round {found[0]})")
    ax.set(xlabel="Round", ylabel="Leave-one-out contribution $\\Delta$ on the reference set",
           title="One data-substitution attack (LGG, noise, seed 1)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    tag(ax, "a")

    # (b) cumulative detection
    ax = axs[0, 1]
    T = np.arange(0, 41)
    for label, root, style in (("contribution detection only", F / "lgg" / "L-E14N", dict(color="0.4", ls="--")),
                               ("contribution detection + 10% spot checks", F / "lgg" / "L-E14", dict(color=COLORS["ours"]))):
        for atk, mk in (("noise", "o"), ("maskdrop50", "s")):
            runs = sorted((root / f"S0_attack_HT_10_{atk}" / "ours").glob("seed*"))
            if label.endswith("only"):          # in the runs without spot checks, detection = first round in which HT is flagged
                d = []
                for sd in runs:
                    rr = read(sd / "protocol_log.csv")
                    t = [int(r["round"]) for r in rr if r["site"] == "HT" and int(r["round"]) >= 10 and r["flag"] == "True"]
                    d.append(t[0] - 10 if t else None)
            else:
                d = [first_found(read(sd / "protocol_log.csv"), "HT", 10) for sd in runs]
            frac = [np.mean([x is not None and x <= t for x in d]) for t in T]
            ax.step(T, frac, where="post", marker=mk, markevery=5, ms=4, lw=1.4, **style, label=f"LGG, {label}: {ATTACK_NAMES[atk]}")
    d = [first_found(read(sd / "protocol_log.csv"), sd.parents[1].name.split("_")[2], 10)
         for sd in sorted((F / "brats2021" / "B-E14").glob("S0_attack_*/ours/seed*"))]
    if d:
        frac = [np.mean([x is not None and x <= t for x in d]) for t in T]
        ax.step(T, frac, where="post", color="#ff7f0e", lw=1.8,
                label=f"BraTS 2021, contribution detection + 10% spot checks ({len(d)} attacks)")
    ax.plot(T, 1 - 0.9 ** (T + 1), color="k", lw=0.8, ls=":", label="Spot checks only, theory $1-0.9^{t+1}$")
    ax.set(xlabel="Rounds since the attack started, $t$", ylabel="Fraction of runs detected", ylim=(-0.03, 1.05),
           title="Cumulative detection of data-substitution attacks")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
    tag(ax, "b")

    # (c) false flags on honest hospitals
    ax = axs[1, 0]
    for exp_dir, ds, name, c in ((F / "lgg" / "L-E14", "lgg", "LGG (attacker HT)", "#2ca02c"),
                                 (F / "brats2021" / "B-E14", "brats2021", "BraTS 2021 (attacker UPENN or CPTAC)", "#ff7f0e")):
        cnt, runs = np.zeros(51), 0
        for sd in sorted(exp_dir.glob("S0_attack_*/ours/seed*")):
            att = sd.parents[1].name.split("_")[2]
            runs += 1
            for r in read(sd / "protocol_log.csv"):
                t = int(r["round"])
                if r["flag"] == "True" and (r["site"] != att or t < 10):
                    cnt[t] += 1
        ax.bar(np.arange(51) + (-0.2 if ds == "lgg" else 0.2), cnt / runs, width=0.4, color=c, alpha=0.8, label=f"{name}, {runs} runs")
    ax.set(xlabel="Round", ylabel="Honest hospitals falsely flagged per run", title="False flags of contribution detection")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    tag(ax, "c")

    # (d) time of a single replay
    ax = axs[1, 1]
    for ds, glob_, name, c, mk in (("lgg", "L-E14_replay_*.csv", "LGG", "#2ca02c", "o"),
                                   ("brats2021", "B-E14_replay_*.csv", "BraTS 2021", "#ff7f0e", "s")):
        n = train_slices(ds)
        xs, ys = [], []
        for f in sorted((F / ds).glob(glob_)):
            for r in read(f):
                xs.append(n[r["site"]])
                ys.append(float(r["wall_s"]))
        ax.scatter(xs, ys, s=10, alpha=0.45, color=c, marker=mk, label=f"{name} ({len(ys)} replays)")
    ax.set(xscale="log", xlabel="Training slices of the disputed hospital (log scale)", ylabel="Wall-clock time per replay (s)",
           title="Time of a single forensic replay")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    tag(ax, "d")
    fig.tight_layout()
    save_fig(fig, "fig5")


if __name__ == "__main__":
    main()

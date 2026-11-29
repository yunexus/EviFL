"""Fig. 4: aggregation decisions of EviFL and the evidence behind them.

Top row LGG, bottom row BraTS 2021 (scenario Noise x1 with the degraded hospital HT / UPENN):
(a)/(d) aggregation share of the degraded hospital under EviFL, FLTrust and Krum (dashed: its data share, i.e. FedAvg);
(b)/(e) quality scores issued by the auditor (EviFL, seed 0); (c)/(f) distribution of test-patient Dice in every scenario.
Usage: python fig4_decision.py
"""
import json

import numpy as np

from figcommon import COLORS, DSNAME, F, ROOT, fig_name, plt, read, save_fig, tag, train_slices

CFGS = [dict(ds="lgg", exp="L-E03", sc="S1", bad="HT", krum="L-E08K", rules="aggregation_rules.json", npat=22,
             scen=[("L-E03", "S0"), ("L-E03", "S1"), ("L-E04", "S6b"), ("L-E03", "S2"), ("L-E20", "SB"), ("L-E20", "SMo"),
                   ("L-E20", "SLab")]),
        dict(ds="brats2021", exp="B-E12", sc="BS1L", bad="UPENN", krum="B-E08K", rules="aggregation_rules_brats2021.json",
             npat=208,
             scen=[("B-E12", "S0"), ("B-E12", "BS1S"), ("B-E04", "BR1"), ("B-E12", "BS1L"), ("B-E04", "BR2"),
                   ("B-E04", "BR3"), ("B-E12", "BS2"), ("B-E20", "BSB"), ("B-E20", "BSLab")])]


def main():
    fig, AX = plt.subplots(2, 3, figsize=(15.5, 8.6), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    for row, (cf, axs) in enumerate(zip(CFGS, AX)):
        ds, sc, bad = cf["ds"], cf["sc"], cf["bad"]
        dn = DSNAME[ds]
        base = F / ds / cf["exp"] / sc
        n = train_slices(ds)
        share = n[bad] / sum(n.values())
        tags = "abc" if row == 0 else "def"
        # aggregation share of the degraded hospital
        ax = axs[0]
        ours = np.array([[float(r["weight_share"]) for r in read(sd / "protocol_log.csv") if r["site"] == bad]
                         for sd in sorted((base / "ours").glob("seed*"))])
        flt = np.array([[float(r["trust_share"]) for r in read(sd / "fltrust_log.csv") if r["site"] == bad]
                        for sd in sorted((base / "fltrust").glob("seed*"))])
        krum = [r["site"] == bad for r in read(F / ds / cf["krum"] / sc / "krum" / "seed0" / "krum_log.csv")]
        x = np.arange(1, ours.shape[1] + 1)
        ax.axhline(share, color=COLORS["fedavg"], ls="--", lw=1.2, label=f"Data share {share:.1%} (FedAvg)")
        ax.plot(x, ours.mean(0), color=COLORS["ours"], lw=2, label="EviFL")
        ax.plot(x, flt.mean(0), color=COLORS["fltrust"], lw=1.3, label="FLTrust")
        ax.scatter(np.arange(1, len(krum) + 1), np.array(krum, float), s=8, color=COLORS["krum"],
                   label="Krum (seed 0, selected = 1)", zorder=3)
        ax.set(xlabel="Round", ylabel=f"Aggregation share of {bad}", ylim=(-0.03, 1.05),
               title=f"{dn}, {fig_name(ds, sc)}: share of {bad}")
        ax.title.set_fontsize(9)
        ax.legend(frameon=False, fontsize=7, loc="upper right"); tag(ax, tags[0])
        # quality scores issued by the auditor
        ax = axs[1]
        rows = read(base / "ours" / "seed0" / "protocol_log.csv")
        other = iter(["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#17becf", "#bcbd22"])   # red is reserved for the degraded hospital
        for s_ in sorted(n):
            pts = [(int(r["round"]), float(r["Q"])) for r in rows if r["site"] == s_ and r["Q"]]
            if pts:
                ax.plot(*zip(*pts), marker="o", ms=2.5, lw=2 if s_ == bad else 1,
                        color=COLORS["ours"] if s_ == bad else next(other), label=s_ + (" (degraded)" if s_ == bad else ""))
        q_floor = json.loads((ROOT / "src/evifl/config" / cf["rules"]).read_text(encoding="utf-8"))["q_floor"]
        ax.axhline(q_floor, color="k", ls=":", lw=1, label=f"$q_{{\\mathrm{{floor}}}}$ = {q_floor:.3f}")
        ax.set(xlabel="Round", ylabel="Quality score $q$", ylim=(0, 1.05),
               title=f"{dn}: quality scores issued by the auditor (EviFL, seed 0)")
        ax.title.set_fontsize(9)
        ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower right"); tag(ax, tags[1])
        # distribution of test-patient Dice
        ax = axs[2]
        pos, data, cols = [], [], []
        for k, (e, s_) in enumerate(cf["scen"]):
            for j, m in enumerate(("fedavg", "ours")):
                pd = [json.loads((sd / "patient_dice.json").read_text(encoding="utf-8"))
                      for sd in sorted((F / ds / e / s_ / m).glob("seed*"))]
                data.append([np.mean([d[p_]["dice"] for d in pd]) for p_ in pd[0]])
                pos.append(k * 3 + j); cols.append(COLORS[m])
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, flierprops=dict(marker=".", ms=3, alpha=0.5),
                        medianprops=dict(color="k", lw=1))
        for b, c in zip(bp["boxes"], cols):
            b.set(facecolor=c, alpha=0.55, edgecolor=c)
        ax.set_xticks([k * 3 + 0.5 for k in range(len(cf["scen"]))])
        ax.set_xticklabels([fig_name(ds, s_, wrap=True) for _, s_ in cf["scen"]], fontsize=6.5, linespacing=1.1)
        ax.set(ylabel="Patient Dice (mean over 5 seeds)", ylim=(0, 1.13),
               title=f"{dn}: distribution of test-patient Dice ({cf['npat']} patients)")
        ax.title.set_fontsize(9)
        ax.plot([], [], color=COLORS["fedavg"], lw=6, alpha=0.55, label="FedAvg")
        ax.plot([], [], color=COLORS["ours"], lw=6, alpha=0.55, label="EviFL")
        ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2); tag(ax, tags[2])
    fig.tight_layout()
    save_fig(fig, "fig4")


if __name__ == "__main__":
    main()

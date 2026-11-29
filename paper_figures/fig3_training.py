"""Fig. 3: training curves of all scenarios on the three datasets (test Dice, mean +/- s.d. over 5 seeds).

(a)-(g) LGG; (h)-(p) BraTS 2021; (q) BraTS 2021 + BraTS-Africa combined dataset; the last cell holds the legend.
Reads results/formal/<dataset>/<experiment>/<scenario>/<method>/seed*/log.csv.
Usage: python fig3_training.py
"""
import numpy as np

from figcommon import COLORS, DSNAME, F, NAMES, fig_name, plt, read, save_fig, tag

PANELS = [("lgg", e, s) for e, s in (("L-E03", "S0"), ("L-E03", "S1"), ("L-E04", "S6b"), ("L-E03", "S2"),
                                     ("L-E20", "SB"), ("L-E20", "SMo"), ("L-E20", "SLab"))]
PANELS += [("brats2021", e, s) for e, s in (("B-E12", "S0"), ("B-E12", "BS1S"), ("B-E04", "BR1"), ("B-E12", "BS1L"),
                                            ("B-E04", "BR2"), ("B-E04", "BR3"), ("B-E12", "BS2"), ("B-E20", "BSB"),
                                            ("B-E20", "BSLab"))]
PANELS += [("brats_africa", "A-2", "S0")]
YLIM = {"lgg": (0, 0.7), "brats2021": (0.6, 0.93), "brats_africa": (0.6, 0.93)}


def main():
    fig, axs = plt.subplots(3, 6, figsize=(17, 8.6))
    for k, (ax, (ds, e, sc)) in enumerate(zip(axs.ravel(), PANELS)):
        for m in ("fedavg", "krum", "trimmed", "fltrust", "ours"):
            runs = sorted((F / ds / e / sc / m).glob("seed*/log.csv"))
            c = np.array([[float(r["test_dice"]) for r in read(f)] for f in runs])
            x = np.arange(c.shape[1])
            ax.plot(x, c.mean(0), color=COLORS[m], lw=1.8 if m == "ours" else 1.0, label=NAMES[m])
            ax.fill_between(x, c.mean(0) - c.std(0), c.mean(0) + c.std(0), color=COLORS[m], alpha=0.12)
        if ds == "brats_africa":
            title = f"{DSNAME[ds]}:\n{fig_name(ds, sc)} (9 hospitals)"
        else:
            title = f"{DSNAME[ds]}: {fig_name(ds, sc)}"
        ax.set_title(title, fontsize=8.5)
        ax.set_ylim(*YLIM[ds]); ax.tick_params(labelsize=7)
        if k % 6 == 0 or k in (7, 12):
            ax.set_ylabel("Test Dice", fontsize=8)
        if k >= 12:
            ax.set_xlabel("Round", fontsize=8)
        tag(ax, chr(ord("a") + k))
    leg = axs.ravel()[-1]
    leg.axis("off")
    h, l = axs.ravel()[0].get_legend_handles_labels()
    leg.legend(h, l, loc="center", frameon=False, fontsize=10, title="Mean ± s.d. over 5 seeds", title_fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig3")


if __name__ == "__main__":
    main()

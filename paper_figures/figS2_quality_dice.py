"""Fig. S2: correspondence between the quality score and segmentation performance.

Each point is one strength level of one degradation: x is the mean quality score of data at that level, y is the
relative Dice of the reviewer model on test data at that level (degraded / clean, averaged over hospitals).
Reads results/feasibility/<dataset>/dice_link.csv (written by src/experiments/feas_dice.py).
Usage: python figS2_quality_dice.py
"""
import numpy as np

from figcommon import ROOT, plt, read, save_fig

RES = ROOT / "results" / "feasibility"
KINDS = [("noise", "Noise", "#d62728", "o"), ("blur", "Blur", "#1f77b4", "s"), ("drop", "Missing modality", "#2ca02c", "^"),
         ("bias", "Bias field", "#7f7f7f", "D"), ("motion", "Motion artifact", "#9467bd", "v")]
DS = [("lgg", "LGG"), ("brats2021", "BraTS 2021")]


def main():
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)
    for ax, (ds, name), tg in zip(axs, DS, "ab"):
        T = [r for r in read(RES / ds / "dice_link.csv") if r["part"] == "test"]
        for k, nm, col, mk in KINDS:
            xs, ys = [], []
            for lv in ("1", "2", "3"):
                c = [r for r in T if r["kind"] == k and r["level"] == lv]
                if c:
                    xs.append(np.mean([float(r["Q"]) for r in c])); ys.append(np.mean([float(r["rel"]) for r in c]))
            if xs:
                ax.plot(xs, ys, color=col, lw=1.0, alpha=0.6, zorder=2)
                ax.scatter(xs, ys, s=[26, 46, 70][:len(xs)], color=col, marker=mk, edgecolor="white", linewidth=0.6, label=nm, zorder=3)
        ax.axhline(1.0, color="#bbbbbb", lw=0.8, ls=":", zorder=1)
        ax.set(xlim=(0.15, 1.03), ylim=(-0.05, 1.08), xlabel="Quality score $q$ (mean over the level)", title=name)
        ax.text(-0.1, 1.06, tg, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
    axs[0].set_ylabel("Relative Dice (degraded / clean)")
    axs[1].legend(frameon=False, fontsize=8, loc="lower right", title="Degradation (larger marker = stronger)", title_fontsize=8)
    fig.tight_layout()
    save_fig(fig, "figS2")


if __name__ == "__main__":
    main()

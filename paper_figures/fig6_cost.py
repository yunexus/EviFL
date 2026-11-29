"""Fig. 6: cost of the per-round audit (measured on the prototype, whole machine, no-degradation scenario, 50 rounds).

(a) audit time per round; (b) newly scored slices per round (the rest hit the score cache);
(c) per-hospital mean integrity spot-check size c (line) and number of scored slices c_q (markers, scoring rounds only);
(d) one-off registration time vs. training slices (filled: hospital side; open: auditor side);
(e) homomorphic scoring time vs. c_q; (f) mean audit time vs. mean local-training time in rounds 2-50.
Usage: python fig6_cost.py
"""
import re
from collections import defaultdict

from figcommon import COLORS, F, plt, read, save_fig, tag

TAGS = {"lgg": "_whole", "brats2021": "_whole" if (F / "brats2021" / "C14_cache_whole.md").exists() else "_numa1"}
DS = (("LGG (4 hospitals)", "#1f77b4", "lgg"), ("BraTS 2021 (6 hospitals)", "#e6550d", "brats2021"))   # blue / orange pass a CVD check


def rounds(ds):
    sec, new = defaultdict(float), defaultdict(int)
    for r in read(F / ds / f"C14_rounds{TAGS[ds]}.csv"):
        t = int(r["round"]); sec[t] += float(r["seconds"]); new[t] += int(r["scored_new"] or 0)
    return sec, new


def main():
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.2))
    axs = axs.ravel()
    # (a) audit time per round; (b) newly scored slices per round
    ax, axb = axs[0], axs[1]
    for k, (nm, c_, d_) in enumerate(DS):
        sec, new = rounds(d_)
        t = sorted(sec)
        ax.plot(t, [sec[x] for x in t], color=c_, lw=1.8, marker="o", ms=2.5, label=nm)
        axb.bar([x + (-0.2 if k == 0 else 0.2) for x in t], [new[x] for x in t], width=0.4, color=c_, label=nm)
    ax.set(xlabel="Round", ylabel="Audit time per round (all hospitals, s)", title="Audit time per round")
    ax.legend(frameon=False, fontsize=8, loc="upper right"); tag(ax, "a")
    axb.set(xlabel="Round", ylabel="Newly scored slices (all hospitals)", title="Score cache: newly scored slices per round")
    axb.legend(frameon=False, fontsize=8, loc="upper right"); tag(axb, "b")

    # (c) audit intensity: mean spot-check size c (line) and mean number of scored slices c_q (markers)
    ax = axs[2]
    for nm, c_, d_ in DS:
        cc, cq = defaultdict(list), defaultdict(list)
        for r in read(F / d_ / f"C14_rounds{TAGS[d_]}.csv"):
            cc[int(r["round"])].append(int(r["c"]))
            if int(r["c_q"] or 0) > 0:
                cq[int(r["round"])].append(int(r["c_q"]))
        t = sorted(cc)
        ax.plot(t, [sum(cc[x]) / len(cc[x]) for x in t], color=c_, lw=1.8, label=nm)
        tq = sorted(cq)
        ax.scatter(tq, [sum(cq[x]) / len(cq[x]) for x in tq], color=c_, s=14, marker="D", zorder=3)
    ax.text(50, 300, "Integrity spot-check size $c$", fontsize=8, ha="right", color="#333333")
    ax.text(50, 70, "Scored slices $c_q$ (scoring rounds only)", fontsize=8, ha="right", color="#333333")
    ax.set_ylim(0, 500)
    ax.set(xlabel="Round", ylabel="Slices per hospital per round (mean)", title="Audit intensity decreases adaptively")
    ax.legend(frameon=False, fontsize=8, loc="upper right"); tag(ax, "c")

    # (d) one-off registration time of each hospital vs. its training slices
    ax = axs[3]
    HOS, AUD = "#333333", "#7f7f7f"
    rg = []
    for nm, c_, d_ in DS:
        mk = "o" if d_ == "lgg" else "s"
        text = (F / d_ / f"C7_registration{TAGS[d_]}.md").read_text(encoding="utf-8")
        for m_ in re.finditer(r"\| (\w+) \| (\d+) \| [^|]+ \| [^|]+ \| (\d+) s \| (\d+) s \|", text):
            rg.append((int(m_.group(2)), int(m_.group(3)), int(m_.group(4)), mk))
    rg.sort()
    ax.plot([p[0] for p in rg], [p[1] for p in rg], color=HOS, lw=1.2, zorder=2)
    ax.plot([p[0] for p in rg], [p[2] for p in rg], color=AUD, lw=1.2, ls="--", zorder=2)
    for n_, h_, a_, mk in rg:
        ax.scatter([n_], [h_], marker=mk, s=34, color=HOS, edgecolor="white", linewidth=0.8, zorder=3)
        ax.scatter([n_], [a_], marker=mk, s=34, facecolor="white", edgecolor=AUD, linewidth=1.2, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.text(rg[-1][0] * 1.15, rg[-1][1], "Hospital", color=HOS, fontsize=8, va="center")
    ax.text(rg[-1][0] * 1.15, rg[-1][2], "Auditor", color="#555555", fontsize=8, va="center")
    ax.set_xlim(150, rg[-1][0] * 3.6)
    ax.scatter([], [], marker="o", color="#555555", s=25, label="LGG hospitals")
    ax.scatter([], [], marker="s", color="#555555", s=25, label="BraTS 2021 hospitals")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set(xlabel="Training slices of the hospital (log scale)", ylabel="Registration time (s, log scale)",
           title="Registration: one-off cost, linear in data size")
    tag(ax, "d")

    # (e) homomorphic scoring time vs. c_q
    ax = axs[4]
    c8 = (F / "lgg" / "C8_score.md").read_text(encoding="utf-8")
    pts = [(int(a), float(b)) for a, b in re.findall(r"\| (\d+) \| ([\d.]+) s \|", c8)]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=COLORS["ours"])
    ax.set(xlabel="Scored slices per round $c_q$", ylabel="Scoring time (s)",
           title="HE scoring time grows linearly with $c_q$ (image + label)")
    tag(ax, "e")

    # (f) mean audit time and mean local-training time per round (rounds 2-50) vs. training slices
    ax = axs[5]
    pts = []
    for ds, exp, mk in (("lgg", "L-E03", "o"), ("brats2021", "B-E12", "s")):
        aud, trn, nsl = defaultdict(list), defaultdict(list), {}
        for r in read(F / ds / f"C14_rounds{TAGS[ds]}.csv"):
            if int(r["round"]) >= 2:
                aud[r["site"]].append(float(r["seconds"]))
        for sd in sorted((F / ds / exp / "S0" / "fedavg").glob("seed*")):
            for r in read(sd / "client_log.csv"):
                if int(r["round"]) >= 2:
                    trn[r["site"]].append(float(r["seconds"])); nsl[r["site"]] = int(r["n_slices"])
        for k in aud:
            pts.append((nsl[k], sum(aud[k]) / len(aud[k]), sum(trn[k]) / len(trn[k]), mk))
    pts.sort()
    AUDC, TRN = COLORS["ours"], "#7f7f7f"
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=AUDC, lw=1.2, zorder=2)
    ax.plot([p[0] for p in pts], [p[2] for p in pts], color=TRN, lw=1.2, ls="--", zorder=2)
    for n_, a_, t_, mk in pts:
        ax.scatter([n_], [a_], marker=mk, s=34, color=AUDC, edgecolor="white", linewidth=0.8, zorder=3)
        ax.scatter([n_], [t_], marker=mk, s=34, facecolor="white", edgecolor=TRN, linewidth=1.2, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.text(pts[-1][0] * 1.15, pts[-1][1], "Audit", color=AUDC, fontsize=8, va="center")
    ax.text(pts[-1][0] * 1.15, pts[-1][2], "Local training", color="#555555", fontsize=8, va="center")
    ax.set_xlim(150, pts[-1][0] * 5.0)
    ax.scatter([], [], marker="o", color="#555555", s=25, label="LGG hospitals")
    ax.scatter([], [], marker="s", color="#555555", s=25, label="BraTS 2021 hospitals")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set(xlabel="Training slices of the hospital (log scale)", ylabel="Mean time per round (s, log scale)",
           title="Audit time does not grow with data size")
    tag(ax, "f")
    for a_ in axs:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_fig(fig, "fig6")


if __name__ == "__main__":
    main()

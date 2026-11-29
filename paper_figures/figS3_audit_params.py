"""Fig. S3: basis for choosing the audit parameters c and c_q.

(a) single-round detection probability of integrity verification vs. the number of spot-checked blocks c
    (LGG hospital DU, 1306 slices; lines: sampling without replacement; points: measured, 200 trials each);
(b) effect of the number of scored slices per round c_q on the false-positive rate for normal hospitals and on the
    detection rate of a 4-pixel label shift (200 draws per value);
(c) time to generate and verify an integrity proof vs. c. Shaded bands: ranges used by EviFL.
Usage: python figS3_audit_params.py
"""
import re
from math import comb

import numpy as np

from figcommon import F, ROOT, plt, read, save_fig, tag

BLUE, ORANGE, RED = "#1f77b4", "#e6550d", "#d62728"
RAMP = ("#5aa5e6", "#2a78d6", "#1d559c")


def main():
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.6))
    # (a) detection probability: n = 1306 blocks at DU, K tampered, c drawn without replacement
    ax = axs[0]; n = 1306
    cs = np.arange(1, 601)
    for (K, lab), col, ls in zip(((7, "0.5%"), (13, "1%"), (26, "2%")), RAMP, (":", "--", "-")):
        pr = [1 - comb(n - K, c) / comb(n, c) for c in cs]
        ax.plot(cs, pr, color=col, ls=ls, lw=2)
        x0 = 75
        ax.text(x0 + 8, pr[x0 - 1], f"{lab} tampered", color="#333333", fontsize=8, ha="left", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
    meas = [(460, 189, 200), (460, 199, 200)]       # (c, detected, trials) for 0.5% and 1% tampering
    for (c, x, m), col in zip(meas, RAMP[:2]):
        ph = x / m; z = 1.96                        # Wilson 95% interval
        den = 1 + z * z / m; ctr = (ph + z * z / (2 * m)) / den; hw = z * np.sqrt(ph * (1 - ph) / m + z * z / (4 * m * m)) / den
        ax.errorbar([c], [ph], yerr=[[ph - (ctr - hw)], [(ctr + hw) - ph]], fmt="o", ms=6, color=col, mec="white", mew=1.2,
                    capsize=3, zorder=5)
    ax.axvspan(230, 460, color="#cccccc", alpha=0.35, lw=0)
    ax.set(xlabel="Blocks spot-checked per round $c$", ylabel="Detection probability per round", ylim=(0, 1.02), xlim=(0, 600),
           title="Integrity verification: detection vs. $c$")
    ax.plot([], [], "o", color="#555555", label="Measured (200 trials, 95% CI)")
    ax.plot([], [], "-", color="#555555", label="Theory (without replacement)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 0.12))
    tag(ax, "a")
    # (b) scan of the number of scored slices
    ax = axs[1]
    for ds, nm, col in (("lgg", "LGG", BLUE), ("brats2021", "BraTS 2021", ORANGE)):
        R = read(ROOT / "results" / "scan" / ds / "sample_size.csv")
        img = {r["N"]: r for r in R if r["part"] == "image" and r["N"] != "all"}
        lab = {r["N"]: r for r in R if r["part"] == "label" and r["N"] != "all"}
        Ns = sorted(int(k) for k in img)
        ax.plot(Ns, [100 * float(lab[str(k)]["det_mix_r4"]) for k in Ns], color=col, lw=2, marker="o", ms=4,
                label=f"{nm}: detection of 4-pixel label shift")
        ax.plot(Ns, [100 * float(img[str(k)]["fp"]) for k in Ns], color=col, lw=1.5, ls="--", marker="s", ms=3.5,
                label=f"{nm}: false positives on normal hospitals")
    ax.axvspan(20, 50, color="#cccccc", alpha=0.35, lw=0)
    ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 50, 100, 300]); ax.set_xticklabels(["5", "10", "20", "50", "100", "300"])
    ax.set(xlabel="Scored slices per round $c_q$", ylabel="Rate (%)", ylim=(-3, 103),
           title="Quality assessment: detection and false positives vs. $c_q$")
    ax.title.set_fontsize(9.5)
    ax.legend(frameon=False, fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.3))
    tag(ax, "b")
    # (c) proof generation and verification time
    ax = axs[2]
    t = (F / "lgg" / "C8_pdp.md").read_text(encoding="utf-8")
    pts = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"\| (\d+) \| ([\d.]+) s \| ([\d.]+) s \|", t)]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=RED, lw=2, marker="o", ms=5, label="Hospital: proof generation")
    ax.plot([p[0] for p in pts], [p[2] for p in pts], color=BLUE, lw=2, marker="s", ms=5, label="Auditor: verification")
    ax.axvspan(230, 460, color="#cccccc", alpha=0.35, lw=0)
    ax.set(xlabel="Blocks spot-checked per round $c$", ylabel="Time (s)", ylim=(0, None),
           title="Integrity verification: cost linear in $c$")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    tag(ax, "c")
    for a in axs:
        a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e6e6e6", lw=0.6); a.set_axisbelow(True)
    fig.tight_layout()
    save_fig(fig, "figS3")


if __name__ == "__main__":
    main()

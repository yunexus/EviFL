"""Non-inferiority and equivalence tests (Table S5): "no significant difference" does not mean "no performance loss".
Reuses the paired hierarchical bootstrap of stats_bootstrap (same random seed and resamples) on the Dice difference EviFL - FedAvg:
  non-inferiority: one-sided 95% lower bound (5th percentile) > -Delta; equivalence (TOST, alpha = 0.05): 90% interval within (-Delta, Delta). Delta = 0.01 Dice (fixed in advance).
Usage: PFL_DATASET=<lgg|brats2021|brats_africa> python src/analysis/stats_tost.py -> results/formal/<dataset>/S-E1_tost.md"""
import zlib
import numpy as np
import stats_bootstrap as sb
from scenario_names import display

DELTA = 0.01


def main():
    d = sb.ROOT / "results" / "formal" / sb.DATASET
    split = sb.load_split()
    site_of = {p: h for h, c in split["clients"].items() for p in c["test"]}
    lines = [f"# Equivalence and non-inferiority ({sb.DATASET}, Dice of EviFL - FedAvg, Delta = {DELTA})", "",
             "| Scenario | Point estimate | 90% interval | One-sided 95% lower bound | Non-inferior (lower bound > -Delta) | Equivalent (90% interval within (-Delta, Delta)) |", "|---|---|---|---|---|---|"]
    for exp, sc in sb.EXPS[sb.DATASET]:
        if not (d / exp / sc).is_dir():
            continue
        res, miss = sb.load_scenario(d, exp, sc)
        if res is None:
            continue
        D, pats, err, ndrop, sites = res
        hosp = np.array([site_of.get(p, sites.get(p)) for p in pats])
        rng = np.random.default_rng(zlib.crc32(f"S-E1/{sb.DATASET}/{exp}/{sc}".encode()))   # as in stats_bootstrap
        B, P = sb.B, len(pats)
        S = rng.integers(0, 5, size=(B, 5))
        C = np.zeros((B, 5, P), dtype=np.float32)
        for h in sorted(set(hosp)):
            idx = np.where(hosp == h)[0]
            C[:, :, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=(B, 5))
        bd = {m: np.einsum("bjp,bjp->b", D[i].astype(np.float32)[S], C, dtype=np.float64) / (5 * P) for i, m in enumerate(sb.METHODS)}
        x = bd["ours"] - bd["fedavg"]
        pt = float(D[sb.METHODS.index("ours")].mean() - D[sb.METHODS.index("fedavg")].mean())
        lo90, hi90 = np.percentile(x, 5), np.percentile(x, 95)
        lines.append(f"| {display(sb.DATASET, sc)} | {pt:+.4f} | [{lo90:+.4f}, {hi90:+.4f}] | {lo90:+.4f} | {'yes' if lo90 > -DELTA else 'no'} | "
                     f"{'yes' if (lo90 > -DELTA and hi90 < DELTA) else 'no'} |")
    lines += ["", "The one-sided 95% lower bound is the lower end of the 90% interval. Equivalence also requires the difference not to exceed +Delta, so scenarios in which EviFL is significantly better than FedAvg by more than Delta are judged not equivalent (better rather than comparable)."]
    (d / "S-E1_tost.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

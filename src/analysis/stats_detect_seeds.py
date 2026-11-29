"""Detection experiment with the training seed and the spot-check seed separated: the first detection round is recomputed offline for 1000 spot-check seeds.

-- Purpose --
  In L-E14 and B-E14 the random spot check is determined by the training seed (strategies.spot_drawn(seed, round, hospital)),
  so under one training seed the 4 attacks are drawn in the same rounds, and "20/20, 40/40 detected" are in fact only
  5 independent spot-check samples. Here the training trajectory is kept and, for every training seed, the first
  detection round is recomputed for 1000 independent spot-check seeds.

-- Argument (checked against strategies.FullProtocol.aggregate_train) --
  1 The spot check is performed only when attack is not None, and only for hospitals admitted in this round (kept) for
    which the floor rule was not triggered (skip empty); whether a hospital is drawn does not depend on the random state
    of training.
  2 After a forensic replay (contribution flag or draw), the verdict is "inconsistent" (and the hospital is excluded from
    the next round on) only if the attack is in progress (attack_spec.active: round >= start round); honest hospitals,
    and the attacker before the start round, are judged "consistent", which changes no state (smoothed values, audit,
    consistency and contribution history are unaffected).
  3 Hence, before the attacker is first judged "inconsistent", the trajectories of the run with the spot check and of
    the run without it (PFL_SPOT_P=0) are bitwise identical (this script checks every column except tee row by row).
  4 The flag column is the decision that triggers the replay: ContributionTracker.update already includes "contribution
    < contrib_thr in 2 of the last 3 rounds and smoothed quality score >= q_floor", so flag=True means a replay, and the
    2-of-3 rule must not be applied again here. The contribution history is updated only in kept, non-skip rounds and
    does not depend on the spot check.
  5 If a hospital is both flagged and drawn in the same round, the detection round is the same (recorded as
    "inconsistent" rather than "spot-inconsistent"), so the first detection round is unaffected.
  Therefore, for any spot-check seed u: first detection round = min(C, first round r in [start, C) in which the attacker
    is eligible and drawn by u), where C = first round after the start in which the attacker has flag=True in the run
    without spot check (infinity if none within 50 rounds), and "eligible" = admitted=True and skip empty in that round.
  Addendum: where no run without spot check exists (BraTS maskflip, maskzero), if in the formal run contribution
    detection found the attacker first, in round R, then its records up to round R are the trajectory without spot check
    (argument 3), C = R, and the recomputation is equally exact; if the spot check found it first, only C > R is known,
    and the result is unknown for spot-check seeds that do not draw the attacker in [start, R]. Such cases are marked
    "not recomputed" and only the lower bound "detected within round R" is reported.

-- Definitions --
  Derived value of spot-check seed u: the string "S-E3|<dataset>|<attacker>|<attack>|<training seed>|<u>", u = 0..999;
    drawn under the same hash-threshold rule as spot_drawn:
    first 8 bytes of SHA-256("SPOT|<derived value>|<round>|<hospital>") / 2^64 < 0.1. Spot-check seeds of different
    training seeds and attacks are independent.
  Detected: found within 50 rounds; delay = first detection round - start round (10).
  Clopper-Pearson 95% interval of the detection rate over "training seed x spot-check seed" cells (5000 per entry; cells
    of one training seed are not independent, so the interval is too narrow and given for comparison only);
  bootstrap 95% interval clustered by training seed: the 5 training seeds are resampled 2000 times; 2.5% and 97.5%
    percentiles of the mean per-seed detection rate.
  Theoretical detection rate of the spot check alone: 1 - 0.9^41 (rounds 10-50, 41 rounds, eligible in every round).
  False-flag rate of honest hospitals = contribution-flagged hospital-rounds / hospital-rounds with contribution
    detection (contrib not empty); in attack runs only non-attackers are counted, over all rounds of the formal run with
    spot check.
Check: with the spot-check seed equal to the original training seed, the recomputed first detection round must equal the
actual one of the formal run with spot check; the records with and without spot check must be bitwise identical before
detection.
Output: results/formal/<dataset>/S-E3_detection.md, S-E3_detection.csv (new files only, nothing else is modified)
Usage: python src/analysis/stats_detect_seeds.py [--dataset lgg brats2021] [--n_spot 1000] [--n_boot 2000]
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
SPOT_P = 0.10                      # same as the default of strategies.SPOT_P (the default is used in L-E14 and B-E14)
CFG = {"lgg": dict(spot=ROOT / "results/formal/lgg/L-E14", nospot=ROOT / "results/formal/lgg/L-E14N",
                   honest=ROOT / "results/formal/lgg/L-E03/S0", name="LGG"),
       "brats2021": dict(spot=ROOT / "results/formal/brats2021/B-E14", nospot=ROOT / "results/formal/brats2021/B-E14N",
                         honest=ROOT / "results/formal/brats2021/B-E12/S0", name="BraTS 2021")}
ATTACKS = ["noise", "maskflip", "maskzero", "maskdrop50"]
INF = 10 ** 9


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def drawn(seed, rnd, site, p=SPOT_P):
    """Same hash threshold as strategies.spot_drawn; seed is a training seed (integer) or a derived string."""
    h = hashlib.sha256(f"SPOT|{seed}|{rnd}|{site}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64 < p


def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def boot_mean(vals, n_boot, rng):
    """Clustered by training seed: resample the seeds and take the 95% percentile interval of the mean."""
    v = np.asarray(vals, float)
    m = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def boot_ratio(num, den, n_boot, rng):
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    r = num[idx].sum(1) / den[idx].sum(1)
    return np.percentile(r, 2.5), np.percentile(r, 97.5)


def eligible(r):
    """Whether the hospital can be spot-checked in this round: admitted and floor rule not triggered (strategies: only kept, non-skip hospitals are drawn)."""
    return r["admitted"] == "True" and r["skip"] == ""


def site_rows(rows, site):
    return {int(r["round"]): r for r in rows if r["site"] == site}


def actual_detect(rows, site):
    """Actual first detection in the formal run with spot check: (round or None, route)."""
    for r in sorted((r for r in rows if r["site"] == site), key=lambda r: int(r["round"])):
        if r["tee"].endswith("inconsistent"):
            return int(r["round"]), ("spot check" if r["tee"].startswith("spot-") else "contribution")
    return None, "—"


def trajectory(rows, site, start, last):
    """-> (C, rounds eligible for the spot check). C = first round after the start with flag=True for the attacker (INF if none); eligible rounds are taken from [start, min(C, last)] only."""
    a = site_rows(rows, site)
    C = next((t for t in range(start, last + 1) if t in a and a[t]["flag"] == "True"), INF)
    for t in range(start, last + 1):         # self-check: rounds with flag=True are always kept and not skipped (contribution detection runs only in such rounds)
        if t in a and a[t]["flag"] == "True":
            assert eligible(a[t]), (site, t)
    elig = [t for t in range(start, min(C, last) + 1) if t in a and eligible(a[t])]
    return C, elig


def recompute(C, elig, seed_key, site):
    """First detection round under one spot-check seed (INF = not detected within 50 rounds)."""
    first = next((t for t in elig if t < C and drawn(seed_key, t, site)), INF)
    return min(C, first)


def prefix_same(rows_a, rows_b, upto):
    """Whether the two records are bitwise identical up to round upto (inclusive), except for the tee column."""
    key = lambda rows: [{k: v for k, v in r.items() if k != "tee"} for r in rows if int(r["round"]) <= upto]
    return key(rows_a) == key(rows_b)


def seeds_of(d):
    return sorted((d / "ours").glob("seed*"), key=lambda p: int(p.name[4:]))


def run_dataset(ds, n_spot, n_boot):
    c = CFG[ds]
    rng = np.random.default_rng(20261104)
    out_dir = ROOT / "results/formal" / ds
    det_rows, seed_rows, verify, notes = [], [], [], []
    atk_runs = sorted(c["spot"].glob("S0_attack_*"))
    for run in atk_runs:
        _, _, site, start, how = run.name.split("_", 4)
        start = int(start)
        nos = c["nospot"] / run.name
        per_seed = []                       # (training seed, detection rate, delays, status, C, eligible rounds, actual)
        status_run = set()
        for sd in seeds_of(run):
            seed = int(sd.name[4:])
            rows = read(sd / "protocol_log.csv")
            last = max(int(r["round"]) for r in rows)
            R, via = actual_detect(rows, site)
            src = None
            nf = nos / "ours" / sd.name / "protocol_log.csv"
            if nf.exists() and (nf.parent / "log.csv").exists():
                nrows = read(nf)
                assert not any(r["tee"].startswith("spot-") for r in nrows), nf          # make sure this is a run without spot check
                C, elig = trajectory(nrows, site, start, last)
                src = "spot-check-off run"
                # check 1: with the spot-check seed equal to the training seed, recomputed = actual
                rec = recompute(C, elig, seed, site)
                same_traj = prefix_same(rows, nrows, R if R else last)
                ok = (rec == (R if R else INF))
                verify.append((how, seed, R, via, rec if rec < INF else None, ok, same_traj, "spot-check-off run"))
                # cross-check: for formal runs in which contribution detection was first, the recomputation from their own records must match the spot-check-off run for every spot-check seed (compared below)
                if via == "contribution":
                    C2, elig2 = trajectory(rows, site, start, last)
                    assert (C2, elig2) == (C, elig), (run.name, seed)
            elif R is not None and via == "contribution":
                C, elig = trajectory(rows, site, start, last)
                assert C == R, (run.name, seed, C, R)
                src = "formal run (contribution first; the records up to the detection round are the trajectory without spot check)"
                rec = recompute(C, elig, seed, site)
                verify.append((how, seed, R, via, rec if rec < INF else None, rec == R, True, "formal run itself"))
            if src is None:
                # spot check first and no spot-check-off run: only known that contribution did not flag within [start, R]
                a = site_rows(rows, site)
                elig = [t for t in range(start, (R or last) + 1) if t in a and eligible(a[t])]
                lb = np.mean([any(drawn(f"S-E3|{ds}|{site}|{how}|{seed}|{u}", t, site) for t in elig) for u in range(n_spot)]) if R else 0.0
                per_seed.append(dict(seed=seed, rate=None, delays=[], src="not recomputed: spot check first and no spot-check-off run", C=None,
                                     n_elig=len(elig), R=R, via=via, lb=lb))
                status_run.add("not recomputed")
                continue
            dets = np.array([recompute(C, elig, f"S-E3|{ds}|{site}|{how}|{seed}|{u}", site) for u in range(n_spot)])
            hit = dets < INF
            per_seed.append(dict(seed=seed, rate=hit.mean(), delays=(dets[hit] - start).tolist(), src=src,
                                 C=C if C < INF else None, n_elig=len(elig), R=R, via=via, lb=None,
                                 spot_only=np.mean([any(drawn(f"S-E3|{ds}|{site}|{how}|{seed}|{u}", t, site)
                                                        for t in range(start, last + 1)) for u in range(n_spot)])))
            status_run.add("recomputed")
        for p in per_seed:
            seed_rows.append(dict(table="per training seed", attacker=site, attack=how, train_seed=p["seed"], trajectory_source=p["src"],
                                  contrib_detect_round=p["C"] if p["C"] else ("" if p["src"].startswith("not recomputed") else "none within 50 rounds"),
                                  n_spot_eligible=p["n_elig"], orig_detect_round=p["R"] or "not detected", orig_detect_route=p["via"],
                                  detect_rate="" if p["rate"] is None else f"{p['rate']:.4f}",
                                  delay_median="" if not p["delays"] else f"{np.median(p['delays']):.1f}",
                                  lb_within_R="" if p["lb"] is None else f"{p['lb']:.4f}"))
        done = [p for p in per_seed if p["rate"] is not None]
        miss = [p for p in per_seed if p["rate"] is None]
        # with seeds not recomputed: lower bound of the detection rate over all seeds = mean of the rates of the recomputed seeds and the probabilities of the others being drawn within round R
        lb_all = np.mean([p["rate"] if p["rate"] is not None else p["lb"] for p in per_seed]) if miss else None
        lb_txt = "" if lb_all is None else f"; lower bound of the detection rate over all {len(per_seed)} training seeds {lb_all * 100:.1f}%"
        if not done:
            det_rows.append(dict(attacker=site, attack=how, status="not recomputed", n_recomputed=0, note=f"all {len(miss)} training seeds detected by the spot check first, no spot-check-off run" + lb_txt, lb_all_seeds=lb_all,
                                 orig_detected=f"{sum(p['R'] is not None for p in per_seed)}/{len(per_seed)}"))
            continue
        n = len(done) * n_spot
        k = int(round(sum(p["rate"] * n_spot for p in done)))
        lo, hi = cp(k, n)
        blo, bhi = boot_mean([p["rate"] for p in done], n_boot, rng)
        dl = np.concatenate([p["delays"] for p in done]) if any(p["delays"] for p in done) else np.array([])
        q1, med, q3 = (np.percentile(dl, [25, 50, 75]) if len(dl) else (np.nan,) * 3)
        det_rows.append(dict(attacker=site, attack=how, status="recomputed" if not miss else "partly recomputed", n_recomputed=len(done),
                             note="" if not miss else f"seeds {','.join(str(p['seed']) for p in miss)} not recomputed (spot check first); the detection rate and delay in the table include only seeds with contribution first and are optimistic" + lb_txt,
                             lb_all_seeds=lb_all,
                             orig_detected=f"{sum(p['R'] is not None for p in per_seed)}/{len(per_seed)}",
                             n=n, k=k, detect_rate=k / n, cp_lo=lo, cp_hi=hi, clu_lo=blo, clu_hi=bhi, delay_median=med, delay_q1=q1, delay_q3=q3,
                             contrib_alone=f"{sum(p['C'] is not None for p in done)}/{len(done)}",
                             spot_only_sim=np.mean([p["spot_only"] for p in done]),
                             sources="; ".join(sorted({p["src"] for p in done}))))
    # cross-check: where both a spot-check-off run and a formal run with contribution first exist, the two trajectory sources were asserted identical in trajectory()
    # ---- false flags of honest hospitals ----
    mis = []

    def flag_counts(rows, skip_site=None):
        r2 = [r for r in rows if r["site"] != skip_site and r["contrib"] != ""]
        return sum(r["flag"] == "True" for r in r2), len(r2)

    hon = [flag_counts(read(sd / "protocol_log.csv")) for sd in seeds_of(c["honest"])]
    sites_h = sorted({r["site"] for r in read(seeds_of(c["honest"])[0] / "protocol_log.csv")})
    by_seed = {}
    for run in atk_runs:
        site = run.name.split("_")[2]
        for sd in seeds_of(run):
            f, nn = flag_counts(read(sd / "protocol_log.csv"), site)
            a = by_seed.setdefault(int(sd.name[4:]), [0, 0])
            a[0] += f
            a[1] += nn
    pre = {}                                # the attacker flagged before the start round (false flags in its honest phase), per attacker
    for run in atk_runs:
        site, start = run.name.split("_")[2], int(run.name.split("_")[3])
        for sd in seeds_of(run):
            rr = [r for r in read(sd / "protocol_log.csv") if r["site"] == site and int(r["round"]) < start and r["contrib"] != ""]
            a = pre.setdefault(site, [0, 0])
            a[0] += sum(r["flag"] == "True" for r in rr)
            a[1] += len(rr)
    for name, pairs in [("honest runs (no attack, all hospitals)", hon), ("attack runs (non-attackers, all rounds of the formal runs with spot check)", list(by_seed.values()))]:
        k, n = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
        lo, hi = cp(k, n)
        blo, bhi = boot_ratio([p[0] for p in pairs], [p[1] for p in pairs], n_boot, rng)
        mis.append(dict(table="false flags", scope=name, flags=k, site_rounds=n, false_flag_rate=k / n, cp_lo=lo, cp_hi=hi, clu_lo=blo, clu_hi=bhi))
    # honest runs per hospital
    per_site = []
    for s in sites_h:
        ks = [flag_counts([r for r in read(sd / "protocol_log.csv") if r["site"] == s]) for sd in seeds_of(c["honest"])]
        k, n = sum(p[0] for p in ks), sum(p[1] for p in ks)
        per_site.append((s, k, n, *cp(k, n)))
    write(ds, c, det_rows, seed_rows, verify, mis, per_site, pre, n_spot, n_boot, out_dir)


def fmt_iv(lo, hi):
    return f"[{lo * 100:.1f}, {hi * 100:.1f}]"


def write(ds, c, det_rows, seed_rows, verify, mis, per_site, pre, n_spot, n_boot, out_dir):
    theory = 1 - (1 - SPOT_P) ** 41
    L = [f"# S-E3 detection experiment: training seed and spot-check seed separated ({c['name']})", "",
         f"Generated by `src/analysis/stats_detect_seeds.py`. For every training seed the first detection round is recomputed offline with {n_spot} independent spot-check seeds (argument in the script header); "
         f"the clustered bootstrap resamples the training seeds {n_boot} times. Detected = found within 50 rounds; delay = first detection round - 10.", "",
         "## 1 Check: with the spot-check seed equal to the training seed, recomputed = actual result of the formal run", ""]
    nv = len(verify)
    L.append(f"{nv} runs checked: first detection round equal in {sum(v[5] for v in verify)}/{nv}; records with and without spot check bitwise identical up to the detection round (inclusive) except for the tee column in "
             f"{sum(v[6] for v in verify if v[7] == 'spot-check-off run')}/{sum(v[7] == 'spot-check-off run' for v in verify)} (counted only where a spot-check-off run exists).")
    bad = [v for v in verify if not (v[5] and v[6])]
    if bad:
        L += ["", "| Attack | Seed | Actual | Route | Recomputed | Equal | Same trajectory |", "|---|---|---|---|---|---|---|"]
        L += [f"| {v[0]} | {v[1]} | {v[2]} | {v[3]} | {v[4]} | {v[5]} | {v[6]} |" for v in bad]
    L += ["", "## 2 Detection rate and delay", "",
          f"Theoretical detection rate of the spot check alone (eligible in all 41 rounds): 1 - 0.9^41 = {theory * 100:.1f}%.",
          "", "| Attacker | Attack | Status | Detected in original runs | Training seeds x spot-check seeds | Detection rate | Clopper-Pearson 95% | Clustered by training seed 95% | Median delay (IQR) | Detected by contribution alone (seeds) | Spot check alone (simulated, all 41 rounds eligible) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in det_rows:
        if d["status"] == "not recomputed":
            L.append(f"| {d['attacker']} | {d['attack']} | not recomputed | {d['orig_detected']} | - | - | - | - | - | - | - |")
            continue
        L.append(f"| {d['attacker']} | {d['attack']} | {d['status']} | {d['orig_detected']} | {d['n_recomputed']} x {n_spot} | {d['detect_rate'] * 100:.1f}% | "
                 f"{fmt_iv(d['cp_lo'], d['cp_hi'])} | {fmt_iv(d['clu_lo'], d['clu_hi'])} | {d['delay_median']:.0f} ({d['delay_q1']:.0f}-{d['delay_q3']:.0f}) | "
                 f"{d['contrib_alone']} | {d['spot_only_sim'] * 100:.1f}% |")
    notes = [d for d in det_rows if d.get("note")]
    if notes:
        L += [""] + [f"- {d['attacker']} {d['attack']}: {d['note']}" for d in notes]
    L += ["", "Note: the Clopper-Pearson interval treats the 5 x 1000 cells as independent samples although cells of one training seed share the training trajectory, so it is too narrow; "
          "the clustered interval rests on only 5 training seeds and its percentiles are coarse. When every seed has a detection rate of 100%, the clustered interval degenerates to [100, 100].", "",
          "### Per training seed", "", "| Attacker | Attack | Training seed | Trajectory source | Contribution detection round | Rounds eligible for the spot check | Detection round in the original run (route) | Detection rate | Median delay | Not recomputed: probability of being drawn within round R (lower bound of the detection rate) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['attacker']} | {r['attack']} | {r['train_seed']} | {r['trajectory_source']} | {r['contrib_detect_round']} | {r['n_spot_eligible']} | {r['orig_detect_round']} ({r['orig_detect_route']}) | "
          f"{r['detect_rate']} | {r['delay_median']} | {r['lb_within_R']} |" for r in seed_rows]
    L += ["", "## 3 False flags of honest hospitals (contribution detection)", "", "| Scope | Flags / hospital-rounds | False-flag rate | Clopper-Pearson 95% | Clustered by training seed 95% |", "|---|---|---|---|---|"]
    L += [f"| {m['scope']} | {m['flags']} / {m['site_rounds']} | {m['false_flag_rate'] * 100:.2f}% | {fmt_iv(m['cp_lo'], m['cp_hi'])} | {fmt_iv(m['clu_lo'], m['clu_hi'])} |" for m in mis]
    L += ["", "Honest runs per hospital: " + "; ".join(f"{s} {k}/{n} ({k / n * 100:.1f}%, CP {fmt_iv(lo, hi)})" for s, k, n, lo, hi in per_site),
          "", "Attacker flagged by contribution detection before the attack (rounds 1-9, honest phase; the replay returns \"consistent\" and this does not count as detection): "
          + "; ".join(f"{s} {k}/{n} ({k / max(n, 1) * 100:.1f}%)" for s, (k, n) in sorted(pre.items()))
          + ". The contribution flag uses the 2-of-the-last-3-rounds rule, so low contributions before the attack enter the windows of rounds 10 and 11; "
            "part of the contribution detections in rounds 10-11 therefore stems from contributions that were already low in the honest phase, not only from the attack."]
    L += ["", "## 4 Conclusions", ""] + conclusions(det_rows, mis, theory)
    (out_dir / "S-E3_detection.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    cols = ["table", "attacker", "attack", "train_seed", "status", "note", "trajectory_source", "orig_detected", "orig_detect_round", "orig_detect_route", "contrib_detect_round", "n_spot_eligible",
            "n", "k", "detect_rate", "cp_lo", "cp_hi", "clu_lo", "clu_hi", "delay_median", "delay_q1", "delay_q3", "contrib_alone", "spot_only_sim", "spot_only_theory",
            "lb_within_R", "lb_all_seeds", "scope", "flags", "site_rounds", "false_flag_rate"]
    with open(out_dir / "S-E3_detection.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for d in det_rows:
            w.writerow({**{k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in d.items()}, "table": "detection summary",
                        "train_seed": "all", "spot_only_theory": f"{theory:.6f}"})
        for r in seed_rows:
            w.writerow(r)
        for m in mis:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in m.items()})
    print("\n".join(L))


def conclusions(det_rows, mis, theory):
    out = []
    done = [d for d in det_rows if d["status"] != "not recomputed"]
    if done:
        lo = min(done, key=lambda d: d["detect_rate"])
        out.append(f"- With independent spot-check seeds, the lowest detection rate among the recomputed attacks is {lo['attacker']} {lo['attack']} {lo['detect_rate'] * 100:.1f}%"
                   f" (clustered interval {fmt_iv(lo['clu_lo'], lo['clu_hi'])}); the theoretical value of the spot check alone is {theory * 100:.1f}%.")
        slow = [d for d in done if d["contrib_alone"].split("/")[0] != d["contrib_alone"].split("/")[1]]
        if slow:
            out.append("- Attacks that contribution detection alone does not find within 50 rounds for every training seed: " + ", ".join(f"{d['attacker']} {d['attack']} ({d['contrib_alone']})" for d in slow)
                       + "; their detection relies on the spot check and the delay distribution is wider.")
    nd = [d for d in det_rows if d["status"] != "recomputed"]
    if nd:
        out.append("- Not (fully) recomputed: " + ", ".join(f"{d['attacker']} {d['attack']}" for d in nd) + " (spot check first and no spot-check-off run; the contribution trajectory after the detection round is unknown).")
    for m in mis:
        out.append(f"- {m['scope']}: false-flag rate {m['false_flag_rate'] * 100:.2f}% (clustered interval {fmt_iv(m['clu_lo'], m['clu_hi'])}); a false flag only triggers a replay (verdict \"consistent\") and does not exclude the honest hospital.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["lgg", "brats2021"])
    ap.add_argument("--n_spot", type=int, default=1000)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()
    for ds in args.dataset:
        run_dataset(ds, args.n_spot, args.n_boot)


if __name__ == "__main__":
    main()

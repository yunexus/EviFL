"""Determine and freeze the parameters of the aggregation rules (written to config/aggregation_rules*.json).

  --part floor    quality floor q_floor: on attack-free data (S0), N_DRAW sampled scorings of every hospital with
                  c_q = 20 (the smallest sample size of adaptive auditing; calibrated bounds + tolerance, scored as in
                  quality_v2 / full_audit); the minimum over all hospitals and draws. The minimum for c_q = 50 is
                  reported for reference.
  --part sim      similarity threshold sim_thr: the cosine similarities between each hospital's update (trainable
                  parameters only) and the mean update of the others, logged in attack-free runs (LGG:
                  results/step1/05/S0/quality_v2/seed*/detect_log.csv of fl_e00.py, seeds 0-4, 50 rounds x 4 hospitals);
                  the 5th percentile is the threshold. The rule "below the threshold in 2 of the last 3 rounds and
                  smoothed score >= q_floor" is then replayed to report the false-flag rate without attacks.
  --part contrib  contribution threshold contrib_thr: 5th percentile of the reference-set contributions
                  (D_full - D_{-i}) of the same attack-free runs; the flagging rule is replayed to report the false-flag
                  rate, and the flags per hospital in S1 / S2 (with degraded hospitals) are reported for reference
                  (degraded hospitals are already down-weighted).
  --part fallback number of rounds in attack-free runs in which the floor rule would fire, comparing the plain and the
                  weight-weighted mean of the smoothed scores with q_floor (quality logs
                  results/step1/05/S*/quality_v2/seed*/quality_log.csv); configuration unchanged, explains why the
                  weighted mean is used.
No test Dice is used.
Other datasets (PFL_DATASET): written to aggregation_rules_<dataset>.json, reports in results/formal/<dataset>/rules/;
  sim and contrib read the protocol_log.csv of the dataset's attack-free calibration runs
  (src/fl/fl_formal.py --exp calib --scenario S0 --method check_v2, seeds 0-4; EviFL without adaptive auditing and
  consistency check, with the quality_v2 weighting; similarity and contribution are logged).

Usage: python src/evifl/tools/calibrate_rules.py --part floor | sim | contrib | fallback
"""
import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402,F401  (sets the module search path, see src/evifl/paths.py)
from audit.aggregation_rules import MIN_ADMITTED, NEED, RULES_FILE, WINDOW, ConsistencyTracker   # noqa: E402
from audit.calibration import load_config, tolerant_bounds   # noqa: E402
from config_paths import DATASET   # noqa: E402
from dataset import ROOT, load_split   # noqa: E402
from quality_v2 import qcache, sampled_quality   # noqa: E402

SITES = sorted(load_split()["clients"])   # LGG: ["CS", "DU", "FG", "HT"]
N_DRAW = 1000
OUT = ROOT / "results" / ("step2/rules" if DATASET == "lgg" else f"formal/{DATASET}/rules")


def load():
    return json.loads(RULES_FILE.read_text(encoding="utf-8")) if RULES_FILE.exists() else {}


def save(rules):
    rules["updated_on"] = str(date.today())
    RULES_FILE.write_text(json.dumps(rules, indent=2, ensure_ascii=False), encoding="utf-8")


def part_floor():
    cfg, rng = load_config(), np.random.default_rng(2026)
    lines, mins = [], {}
    for cq in (20, 50):
        ref = tolerant_bounds(cfg, cq)
        for s in SITES:
            d = qcache("S0", s)
            n = len(d["pid"])
            q = np.array([sampled_quality(d, rng.choice(n, cq, replace=False), ref) for _ in range(N_DRAW)])
            mins[(cq, s)] = q.min()
            lines.append(f"| {cq} | {s} | {q.mean():.4f} | {q.min():.4f} | {np.percentile(q, 1):.4f} |")
    floor = float(min(mins[(20, s)] for s in SITES))
    rules = load()
    rules.update({"min_admitted": MIN_ADMITTED, "q_floor": round(floor, 4),
                  "q_floor_source": f"S0 data, c_q=20, minimum score over {N_DRAW} sampled scorings per hospital (minimum over {len(SITES)} hospitals)"})
    save(rules)
    txt = ["== Quality floor q_floor (S0 without attacks, simulated sampled scoring) ==", "",
           "| c_q | Hospital | Mean | Minimum | 1st percentile |", "|---|---|---|---|---|"] + lines + \
          ["", f"q_floor = minimum over the {len(SITES)} hospitals at c_q = 20 = {floor:.4f}; minimum number of admitted hospitals = {MIN_ADMITTED} (protocol)"]
    print("\n".join(txt))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "floor.md").write_text("\n".join(txt) + "\n", encoding="utf-8")


E00 = ROOT / "results" / "step1" / "05"


def detect_rows(sc="S0"):
    rows = []
    if DATASET != "lgg":
        for f in sorted((ROOT / "results" / "formal" / DATASET / "calib" / sc / "check_v2").glob("seed*/protocol_log.csv")):
            rows += [dict(r, file=f.parent.name, smoothed_q=r["smoothed"]) for r in csv.DictReader(open(f))
                     if r["sim"] != "" and r["contrib"] != ""]
        return rows
    for f in sorted((E00 / sc / "quality_v2").glob("seed*/detect_log.csv")):
        rows += [dict(r, file=f.parent.name) for r in csv.DictReader(open(f))]
    return rows


def part_sim():
    rules = load()
    rows = detect_rows()
    sims = np.array([float(r["sim"]) for r in rows])
    thr = float(np.percentile(sims, 5))
    # replay the rule (each seed from the start) and count the penalties without attacks
    trig = total = 0
    for f in sorted({r["file"] for r in rows}):
        tk = ConsistencyTracker(thr, rules["q_floor"])
        rs = [r for r in rows if r["file"] == f]
        for t in sorted({int(r["round"]) for r in rs}):
            cur = [r for r in rs if int(r["round"]) == t]
            pen = tk.update({r["site"]: float(r["sim"]) for r in cur}, {r["site"]: float(r["smoothed_q"]) for r in cur})
            trig += sum(v > 0 for v in pen.values())
            total += len(cur)
    rules.update({"sim_thr": round(thr, 4), "sim_window": WINDOW, "sim_need": NEED,
                  "sim_source": ("E00 S0 quality_v2" if DATASET == "lgg" else f"{DATASET} calibration runs S0 check_v2") + " seeds " + "/".join(sorted(f.removeprefix("seed") for f in {r["file"] for r in rows}))
                                + f": 5th percentile of {len(sims)} (hospital x round) similarities",
                  "sim_false_penalty_rate": round(trig / total, 4)})
    save(rules)
    per_site = {s: np.percentile([float(r["sim"]) for r in rows if r["site"] == s], [5, 50]) for s in SITES}
    src = "attack-free runs" if DATASET == "lgg" else f"{DATASET} attack-free calibration runs"
    txt = [f"== Consistency threshold sim_thr ({src}) ==", "",
           f"samples: {len(sims)} ({len({r['file'] for r in rows})} seeds x rounds x {len(SITES)} hospitals); 5th percentile of the similarity = {thr:.4f}, median = {np.median(sims):.4f}",
           "5% / 50% percentiles per hospital: " + ", ".join(f"{s} {v[0]:.3f} / {v[1]:.3f}" for s, v in per_site.items()),
           *([f"for comparison (whole state_dict with BatchNorm statistics): 5th percentile = {np.percentile([float(r['sim_all']) for r in rows], 5):.4f}, "
              f"median = {np.median([float(r['sim_all']) for r in rows]):.4f}; lowest share of the update norm due to BatchNorm statistics "
              f"{min(float(r['buf_share']) for r in rows):.6f} (hence trainable parameters only)"] if DATASET == "lgg" else []),
           f"check: all similarities finite and within [-1, 1]: {bool(np.all(np.isfinite(sims)) and np.all(np.abs(sims) <= 1 + 1e-9))}; "
           f"samples = seeds x 50 rounds x {len(SITES)} hospitals: {len(sims) == len({r['file'] for r in rows}) * 50 * len(SITES)}",
           f"replay of the rule (in the last {WINDOW} rounds at least {NEED} below the threshold and smoothed score >= q_floor): {trig} penalties / {total} (hospital x round), false-flag rate {trig / total:.2%}"]
    print("\n".join(txt))
    (OUT / "sim.md").write_text("\n".join(txt) + "\n", encoding="utf-8")


def part_contrib():
    from audit.contribution import ContributionTracker
    rules = load()
    rows = detect_rows()
    c = np.array([float(r["contrib"]) for r in rows])
    thr = float(np.percentile(c, 5))

    def replay(rs, thr):
        """Replay the flagging rule run by run (per seed) from the start -> (flagged hospital x rounds, total, {hospital: flags})."""
        flags = {s: 0 for s in SITES}
        n = 0
        for f in sorted({r["file"] for r in rs}):
            fr = [r for r in rs if r["file"] == f]
            tr = ContributionTracker(thr, rules["q_floor"])
            for t in sorted({int(r["round"]) for r in fr}):
                cur = [r for r in fr if int(r["round"]) == t]
                out = tr.update({r["site"]: float(r["contrib"]) for r in cur}, {r["site"]: float(r["smoothed_q"]) for r in cur})
                for s, v in out.items():
                    flags[s] += v
                n += len(cur)
        return sum(flags.values()), n, flags

    k, n, flags0 = replay(rows, thr)
    rules.update({"contrib_thr": round(thr, 5), "contrib_window": WINDOW, "contrib_need": NEED,
                  "contrib_source": f"{'attack-free runs S0 quality_v2' if DATASET == 'lgg' else DATASET + ' calibration runs S0 check_v2'}, seeds 0-4: 5th percentile of {len(c)} (hospital x round) reference-set contributions",
                  "contrib_false_flag_rate": round(k / n, 4)})
    save(rules)
    txt = [f"== Contribution threshold contrib_thr ({'attack-free runs' if DATASET == 'lgg' else DATASET + ' attack-free calibration runs'}, leave-one-out Dice difference on the reference set) ==", "",
           f"samples: {len(c)}; 5th percentile = {thr:.5f}, median = {np.median(c):.5f}, minimum = {c.min():.5f}, maximum = {c.max():.5f}",
           "5% / 50% percentiles per hospital: " + ", ".join(
               f"{s} {np.percentile([float(r['contrib']) for r in rows if r['site'] == s], 5):.4f} / "
               f"{np.median([float(r['contrib']) for r in rows if r['site'] == s]):.4f}" for s in SITES),
           f"check: all contributions finite: {bool(np.all(np.isfinite(c)))}; samples = seeds x 50 rounds x {len(SITES)} hospitals: {len(c) == len({r['file'] for r in rows}) * 50 * len(SITES)}",
           f"replay of the rule (in the last {WINDOW} rounds at least {NEED} below the threshold and smoothed score >= q_floor = {rules['q_floor']}): {k} flags / {n} (hospital x round), "
           f"false-flag rate {k / max(n, 1):.2%}; flags per hospital {flags0}", ""]
    for sc in ("S1", "S2"):
        rs = detect_rows(sc)
        if rs:
            k2, n2, fl = replay(rs, thr)
            txt.append(f"{sc} (with degraded hospitals): {k2} flags / {n2}; per hospital {fl}")
    txt.append("Note: degraded hospitals usually score below q_floor and are not flagged by the rule (they are already down-weighted); contribution detection targets "
               "\"high quality score but low contribution\", i.e. clean data for the audit and other data for training; see the attack experiments.")
    print("\n".join(txt))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "contrib.md").write_text("\n".join(txt) + "\n", encoding="utf-8")


def part_fallback():
    from collections import defaultdict
    from audit.aggregation_rules import weighted_quality
    floor = load()["q_floor"]
    txt = ["== Firings of the floor rule in attack-free runs (q_floor = %.4f) ==" % floor, "",
           "| Scenario | Logs | Rounds | plain mean < q_floor | lowest plain mean | weighted mean < q_floor | lowest weighted mean |", "|---|---|---|---|---|---|---|"]
    for sc in ["S0", "S1", "S2", "S3", "S3b"]:
        files = sorted((E00 / sc / "quality_v2").glob("seed*/quality_log.csv"))
        if not files:
            txt.append(f"| {sc} | no quality_v2 quality log | - | - | - | - | - |")
            continue
        nu = nw = tot = 0
        mu = mw = float("inf")
        for f in files:
            R = defaultdict(dict)
            for r in csv.DictReader(open(f)):
                R[int(r["round"])][r["site"]] = (float(r["smoothed"]), float(r["weight"]))
            for t, v in R.items():
                q = {s: x[0] for s, x in v.items()}
                w = {s: x[1] for s, x in v.items()}
                assert len(v) == 4 and all(np.isfinite(x) and 0 <= x <= 1 for x in q.values()), (f, t)   # check: 4 hospitals, scores in [0, 1]
                u, wq = float(np.mean(list(q.values()))), weighted_quality(q, w)
                nu += u < floor; nw += wq < floor; tot += 1
                mu, mw = min(mu, u), min(mw, wq)
        txt.append(f"| {sc} | {', '.join(f.parent.name for f in files)} | {tot} | {nu} | {mu:.3f} | {nw} | {mw:.3f} |")
    print("\n".join(txt))
    (OUT / "fallback.md").write_text("\n".join(txt) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["floor", "sim", "contrib", "fallback"], required=True)
    {"floor": part_floor, "sim": part_sim, "contrib": part_contrib, "fallback": part_fallback}[ap.parse_args().part]()

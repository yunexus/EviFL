"""Measured registration cost, communication cost and savings of the score cache (Fig. 6, Table S31). All costs are measured, none extrapolated.

  registration (C7): all training slices of every institution are processed for real: seeded encryption and hashing
       (ciphertexts discarded), PDP tagging, dataset commitment; key registration at the auditor (signature + key check)
       and trap templates. Time per institution and storage at the auditor (PDP tags, commitment roots) are recorded.
  rounds (C14): the real cryptographic audit (audit/full_audit.py with the experiment parameters: adaptive auditing,
       c_q at most 50, parallel scoring, exclusion on detected cheating) audits every institution for 50 consecutive
       rounds (no training; the batch committed in every round = all training slices of the institution, as with one
       local epoch per round). Per round and institution: PDP sample size c, scoring sample c_q, newly scored slices,
       cache hits, ciphertext bytes sent by the hospital, time of every step; finally the size of the score cache.
  communication (C6): bytes of every message of every round in the same audit (MeteredHospital). CKKS ciphertexts,
       public keys, Merkle paths, signatures and tags use their actual serialised lengths; other fields the raw lengths
       of the protocol fields; no transport-layer framing (TLS etc.).
  data: S0 (original data, no degradation); all counts and byte numbers are exact.
  timing: whole machine by default (two CPUs), scoring parallel per slice with 20 processes x 2 threads (best on the
       whole machine); --numa1 uses CPU 1 only. Timings depend on the load of the machine, which is recorded.
  Hospital side one slice at a time by default (registration encryption, tagging, on-demand re-encryption);
  --parallel-hospital parallelises the hospital side per slice as well (audit/parallel_hospital.py, byte-identical
  results). The auditor's homomorphic scoring is parallel in both cases.
Output: results/formal/<dataset>/C7_registration.md, C14_rounds.csv, C14_cache.md, C6_messages.csv, C6_comm.md (suffix --out-tag)
Usage: PFL_DATASET=brats2021 python src/experiments/bench_brats_audit.py [--rounds 50] (PFL_DATASET lgg or brats2021)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "20")

import argparse   # noqa: E402
from concurrent.futures import ThreadPoolExecutor   # noqa: E402
import csv   # noqa: E402
import sys   # noqa: E402
import time   # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np   # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "evifl"))
import paths  # noqa: E402,F401
from audit.full_audit import SLICE_BYTES, AuditService, HospitalNode   # noqa: E402
from config_paths import DATASET   # noqa: E402
from crypto import pdp   # noqa: E402
from dataset import ROOT, load_site_slices, load_split   # noqa: E402
from he.circuit import serialize_ct   # noqa: E402

NUMA1 = list(range(20, 40)) + list(range(60, 80))
OUT = ROOT / "results" / "formal" / DATASET
GT_BYTES, SCALAR_BYTES, G1_BYTES, G2_BYTES = 576, 32, 48, 96      # serialised sizes of BLS12-381 elements
MESSAGES = [("commitment", "hospital -> auditor", "batch commitment: root + index and h_i of every slice"),
            ("pdp_challenge", "auditor -> hospital", "PDP challenge: c (index, coefficient) pairs"),
            ("pdp_proof", "hospital -> auditor", "PDP proof: sigma + s mu + R"),
            ("ct_request", "auditor -> hospital", "indices of the slices requested on demand"),
            ("ct_reply", "hospital -> auditor", "ciphertexts sent on demand + membership paths + label hashes"),
            ("quality_request", "auditor -> hospital", "quality aggregate: blinded ciphertexts + traps"),
            ("quality_response", "hospital -> auditor", "decrypted values of the quality aggregate"),
            ("modality_request", "auditor -> hospital", "modality count: blinded ciphertexts + traps"),
            ("modality_response", "hospital -> auditor", "decrypted values of the modality count"),
            ("credential", "auditor -> hospital, server", "signed credential")]


class MeteredHospital(HospitalNode):
    """Behaves like HospitalNode and additionally records the bytes of every message passing through the hospital."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.sent = {}

    def _log(self, msg, n):
        self.sent[(self.round, msg)] = self.sent.get((self.round, msg), 0) + n

    def commit(self, round_id, slice_ids):
        self.round = round_id
        cm = super().commit(round_id, slice_ids)
        self._log("commitment", len(self.name.encode()) + 4 + len(cm.root) + (4 + 32) * len(cm.indices))
        return cm

    def prove(self, pp, chal):
        self._log("pdp_challenge", 4 + len(self.name.encode()) + len(chal.commit_root) + len(chal.nonce) + (4 + 16) * len(chal.items))
        self._log("pdp_proof", G1_BYTES + SCALAR_BYTES * pp.s + GT_BYTES)
        return super().prove(pp, chal)

    def send_ciphertexts(self, ids):
        reps = super().send_ciphertexts(ids)
        self._log("ct_request", 4 * len(reps))
        self._log("ct_reply", sum(4 + len(r.ct) + (32 + 1) * len(r.path) + len(r.mask_h) for r in reps))
        return reps

    def decrypt(self, req):
        resp = super().decrypt(req)
        if req.purpose in ("quality", "modality"):
            self._log(f"{req.purpose}_request", sum(len(serialize_ct(c)) for c in req.ciphertexts))
            self._log(f"{req.purpose}_response", sum(8 * len(v) for v in resp.values))
        return resp


def registration_bytes(h, enr):
    """Bytes of every field of the registration package."""
    bundle = h.he.export_public_bundle()
    return [("CKKS context parameters", len(bundle["cc"])), ("CKKS public key", len(bundle["pk"])), ("multiplication keys", len(bundle["mult"])),
            ("rotation keys", len(bundle["auto"])), ("key-registration signature and fingerprint", G1_BYTES + len(enr.key_reg.he_key_fp)), ("PDP public key", G2_BYTES),
            ("dataset commitment R", len(enr.root)), ("PDP tags", sum(len(t.to_compressed_bytes()) for t in enr.tags.values())),
            ("patient pseudonyms of the slices", sum(4 + len(v.encode()) for v in enr.patient_of.values()))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--max-slices", type=int, default=0, help="trial runs: only the first N slices of every institution (0 = all)")
    ap.add_argument("--sites", default="", help="trial runs: only these institutions (comma separated)")
    ap.add_argument("--out-tag", default="", help="suffix of the output file names")
    ap.add_argument("--numa1", action="store_true", help="use CPU 1 only (default: whole machine)")
    ap.add_argument("--parallel-hospital", action="store_true", help="parallelise the hospital side (registration, on-demand encryption) per slice as well")
    ap.add_argument("--concurrent-sites", action="store_true", help="audit several hospitals concurrently in every round (default: one after another)")
    ap.add_argument("--ready-file", default="", help="write this file after registration, so that training and auditing can start together")
    args = ap.parse_args()
    assert DATASET in ("lgg", "brats2021"), "set PFL_DATASET=lgg or brats2021"
    if args.numa1:
        os.sched_setaffinity(0, NUMA1)
    OUT.mkdir(parents=True, exist_ok=True)
    split = load_split()
    sites = [x for x in sorted(split["clients"]) if not args.sites or x in args.sites.split(",")]
    pp = pdp.setup(SLICE_BYTES)
    tpa = AuditService(pp, seed=0)
    hpool = None
    if args.parallel_hospital:
        from audit.parallel_hospital import HospitalPool
        hpool = HospitalPool()
    hs, reg, reg_bytes = {}, [], {}
    for s in sites:
        imgs, masks = load_site_slices(s, "train")
        train = sorted(split["clients"][s]["train"])
        pats = np.repeat(train, [split["patients"][p]["n_slices"] for p in train])
        if args.max_slices:
            imgs, masks, pats = imgs[:args.max_slices], masks[:args.max_slices], pats[:args.max_slices]
        h = MeteredHospital(s, imgs, pats, pool=hpool, masks=masks)      # with labels: PDP block = slice + label
        t0 = time.perf_counter()
        enr = h.enroll(pp)
        t_enroll = time.perf_counter() - t0
        t_reg = tpa.register(h, enr)
        tag_b = sum(len(t.to_compressed_bytes()) for t in enr.tags.values())
        reg.append((s, len(imgs), enr.times["encrypt_hash"], enr.times["pdp_tag"], t_enroll, t_reg, tag_b))
        hs[s] = h
        reg_bytes[s] = registration_bytes(h, enr)
        print(f"[registration] {s}: {len(imgs)} slices, encryption and hashing {enr.times['encrypt_hash']:.0f}s, tagging {enr.times['pdp_tag']:.0f}s, "
              f"auditor registration {t_reg:.0f}s, tags {tag_b / 1e6:.2f} MB, load {os.getloadavg()[0]:.1f}", flush=True)
    lines = [f"# {DATASET} registration cost (all training slices of {len(sites)} institutions, real execution)", "",
             f"{'CPU 1 only' if args.numa1 else 'whole machine'}; hospital side {'parallel per slice' if args.parallel_hospital else 'one slice at a time'}; scoring in parallel with {tpa.scorer.procs} processes x {tpa.scorer.threads} threads; "
             "timings depend on the machine load. Counts and byte numbers are exact.", "",
             "| Institution | Training slices | Seeded encryption + hashing | PDP tagging | Hospital registration in total | Auditor key registration + trap templates | PDP tags stored by the auditor |",
             "|---|---|---|---|---|---|---|"]
    for s, n, te, tt, tall, tr, tb in reg:
        lines.append(f"| {s} | {n} | {te:.0f} s ({te / n:.3f} s per slice) | {tt:.0f} s ({tt / n:.3f} s per slice) | {tall:.0f} s | {tr:.0f} s | {tb / 1e6:.2f} MB |")
    n_all = sum(r[1] for r in reg)
    lines.append(f"| Total | {n_all} | | | {sum(r[4] for r in reg):.0f} s | {sum(r[5] for r in reg):.0f} s | {sum(r[6] for r in reg) / 1e6:.2f} MB |")
    lines.append(f"\nFor comparison: encrypting and uploading all training slices would amount to about {n_all * len(hs[sites[0]].ciphertext(0)) / 1e9:.1f} GB of ciphertexts ("
                 f"{len(hs[sites[0]].ciphertext(0)) / 1e6:.2f} MB x {n_all} slices, actual size per ciphertext); EviFL sends ciphertexts only when slices are drawn (see the rounds).")
    (OUT / f"C7_registration{args.out_tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if args.ready_file:
        Path(args.ready_file).write_text(str(time.time()))
    rows = []
    pool_sites = ThreadPoolExecutor(len(hs)) if args.concurrent_sites else None
    if pool_sites and tpa.scorer._pool is None:                  # the process pools start on first use, and concurrent start-up from several threads fails, so they are started here first
        tpa.scorer._start()
    with open(OUT / f"C14_rounds{args.out_tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "site", "integrity_ok", "Q", "c", "c_q", "scored_new", "cache_hits", "ct_bytes", "seconds", "load1"])
        for t in range(1, args.rounds + 1):
            one = lambda sh: (sh[0], sh[1], *tpa.audit(sh[0], t, sh[1].commit(t, range(len(sh[1].images)))))
            for s, h, sc, tr in (pool_sites.map(one, hs.items()) if pool_sites else map(one, hs.items())):
                h._log("credential", len(sc.cred.payload()) + len(sc.sig))
                i = tr.info
                row = [t, s, sc.cred.integrity_ok, sc.cred.quality_score, i.get("c"), i.get("c_q"), i.get("scored_new", 0),
                       i.get("cache_hits", 0), i.get("ct_bytes_received", 0), round(sum(tr.times.values()), 2), round(os.getloadavg()[0], 1)]
                w.writerow(row)
                rows.append(row)
            f.flush()
            print(f"[audit] round {t}: {sum(r[6] for r in rows if r[0] == t)} newly scored, sent "
                  f"{sum(r[8] for r in rows if r[0] == t) / 1e6:.0f} MB, {sum(r[9] for r in rows if r[0] == t):.0f}s", flush=True)
    cache_b = sum(len(serialize_ct(v)) for v in tpa.cache._d.values())
    lines = [f"# {DATASET} savings of the score cache (real cryptographic audit, {args.rounds} rounds, {len(sites)} institutions, S0)", "",
             f"| Round | Newly scored ({len(sites)} institutions) | Cache hits | Ciphertexts sent by hospitals | Audit time ({len(sites)} institutions) |", "|---|---|---|---|---|"]
    for t in sorted({r[0] for r in rows}):
        rr = [r for r in rows if r[0] == t]
        if t in (1, 2, 3, 5, 10, 20, 30, 40, 50) or t == args.rounds:
            lines.append(f"| {t} | {sum(r[6] for r in rr)} | {sum(r[7] for r in rr)} | {sum(r[8] for r in rr) / 1e6:.0f} MB | {sum(r[9] for r in rr):.0f} s |")
    tot_new, tot_b = sum(r[6] for r in rows), sum(r[8] for r in rows)
    lines += ["", f"{args.rounds} rounds in total: {tot_new} newly scored, hospitals sent {tot_b / 1e9:.2f} GB; without the cache (all c_q slices scored again every round): "
              f"{sum(r[5] or 0 for r in rows)} slices; final score cache {len(tpa.cache._d)} entries, {cache_b / 1e9:.2f} GB.",
              "Full per-round, per-institution records in C14_rounds.csv."]
    (OUT / f"C14_cache{args.out_tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    write_comm(args, hs, reg_bytes)


def write_comm(args, hs, reg_bytes):
    """Bytes of every message in every round."""
    with open(OUT / f"C6_messages{args.out_tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "site", "message", "bytes"])
        for s, h in hs.items():
            for (t, m), n in sorted(h.sent.items()):
                w.writerow([t, s, m, n])
    fmt = lambda b: f"{b / 1e9:.2f} GB" if b >= 1e9 else f"{b / 1e6:.2f} MB" if b >= 1e6 else f"{b / 1e3:.1f} KB" if b >= 1e3 else f"{b} B"
    lines = [f"# {DATASET} communication cost (real cryptographic audit, {args.rounds} rounds, {len(hs)} institutions, S0)", "",
             "Ciphertexts, public keys, paths, signatures and tags with their actual serialised lengths; other fields with the raw lengths of the protocol fields; no transport-layer framing.", "",
             "## Registration (once per hospital)", "", "| Field | " + " | ".join(hs) + " |", "|---|" + "---|" * len(hs)]
    for k, (name, _) in enumerate(next(iter(reg_bytes.values()))):
        lines.append(f"| {name} | " + " | ".join(fmt(reg_bytes[s][k][1]) for s in hs) + " |")
    lines.append("| Total | " + " | ".join(fmt(sum(b for _, b in reg_bytes[s])) for s in hs) + " |")
    lines += ["", f"## Messages per round ({args.rounds} rounds, all institutions)", "",
              "| Message | Direction | Content | Occurrences | Mean size | Largest per hospital and round | Total |", "|---|---|---|---|---|---|---|"]
    per_round = {}
    for m, way, what in MESSAGES:
        v = [n for h in hs.values() for (_, mm), n in h.sent.items() if mm == m]
        if v:
            lines.append(f"| {m} | {way} | {what} | {len(v)} | {fmt(sum(v) // len(v))} | {fmt(max(v))} | {fmt(sum(v))} |")
    for h in hs.values():
        for (t, _), n in h.sent.items():
            per_round[t] = per_round.get(t, 0) + n
    total = sum(per_round.values())
    lines += ["", f"audit messages per round ({len(hs)} institutions): maximum {fmt(max(per_round.values()))}, median {fmt(int(np.median(list(per_round.values()))))}; "
              f"{args.rounds} rounds in total {fmt(total)}. ", "", "Full records in C6_messages.csv."]
    (OUT / f"C6_comm{args.out_tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

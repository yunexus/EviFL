# EviFL: Evidence-Driven Trustworthy Federated Learning for Medical Image Segmentation

This repository contains the implementation of EviFL and the experiment, analysis and figure scripts of the paper
"EviFL: Evidence-Driven Trustworthy Federated Learning for Medical Image Segmentation".

EviFL makes the aggregation weight of each hospital depend only on a **verifiable** data-quality score, and binds the
data of a hospital at four moments (registration, scoring, storage and training) to one registration commitment:

| Component | What it does | Main code |
|---|---|---|
| Data registration | ciphertext hashes from seeded (deterministic) CKKS encryption, versioned Merkle commitment, BLS-based homomorphic audit tags kept by the auditor, registration spot check | `src/evifl/crypto/commit.py`, `src/evifl/crypto/pdp.py`, `src/evifl/crypto/pdp_ext.py`, `src/evifl/he/seeded.py`, `src/evifl/audit/enroll_check.py` |
| Training-aware integrity verification | challenges drawn only from the batch declared for the round, bound to round, global model and data version through the auditor's unique BLS signature | `src/evifl/crypto/pdp.py`, `src/evifl/crypto/pdp_ext.py`, `src/evifl/audit/protocol.py` |
| Encrypted quality assessment | homomorphic scoring on CKKS ciphertexts, blinded identical replicas and traps against misreported decryptions, score cache | `src/evifl/he/`, `src/evifl/audit/full_audit.py`, `src/evifl/audit/parallel_hospital.py`, `src/scoring/` |
| Credentials and adaptive auditing | BLS-signed quality credentials, reputation-based audit intensity | `src/evifl/crypto/credential.py`, `src/evifl/crypto/policy.py` |
| Aggregation | quality-weighted aggregation, consistency check, floor rule, leave-one-out contribution detection, random spot checks drawn from the auditor's signature | `src/evifl/audit/aggregation_rules.py`, `src/evifl/audit/contribution.py`, `src/fl/strategies.py` |
| Forensic replay | deterministic replay of one round of local training in a simulated trusted execution environment and bitwise comparison of the model hashes | `src/evifl/audit/replay.py`, `src/evifl/audit/tee_sim.py`, `src/experiments/replay_formal.py` |

The trusted execution environment is **simulated**: an isolated process with a signed code hash stands in for remote
attestation.

## Repository layout

```
.
├── env/              pinned Python environment; OpenFHE build script for systems without a matching wheel
├── jobs/             job lists: one line = one training run of the paper (see "Training runs")
├── paper_figures/    scripts that draw the data figures (Fig. 3-6, Fig. S1-S3)
├── scripts/          sched.py (GPU job scheduler)
└── src/
    ├── config_paths.py   paths and dataset selection (the only place where they are configured)
    ├── data/             splits and slice caches, degradation scenarios, attack specifications, scenario names
    ├── fl/               U-Net, local and centralized training, federated simulation (Flower), aggregation strategies
    │                     (EviFL and the baselines), entry point fl_formal.py, checkpoints, environment fingerprint
    ├── scoring/          plaintext quality metrics, image sub-scores and label sub-score
    ├── evifl/            the protocol: crypto/ (commitments, PDP, credentials, audit policy), he/ (CKKS scoring,
    │                     seeded encryption, blinding, traps), audit/ (full audit, contribution detection, aggregation rules,
    │                     calibration, replay, simulated trusted execution environment), tools/ (calibration of the
    │                     frozen settings), config/ (frozen settings), tests/ (unit tests)
    ├── experiments/      replays, evaluation (HD95, cross-dataset), quality checks, cost measurements
    └── analysis/         statistics behind the tables
```

Folders created at run time (not part of the repository): `data/` (raw datasets, read-only), `work/` (splits, slice
caches, scheduler state; can be deleted and rebuilt) and `results/` (experiment outputs).

## Environment

Tested on Ubuntu 20.04 with 2 x Intel Xeon Gold 6242R, 256 GB RAM and 4 x NVIDIA RTX 3090 (24 GB), Python 3.10,
PyTorch 2.x with CUDA 12.6, MONAI, Flower 1.30, OpenFHE 1.5.1 and py-arkworks-bls12381 0.3.8.

```bash
conda create -n evifl python=3.10 && conda activate evifl
pip install -r env/requirements.lock.txt
python -c "import openfhe" || bash env/build_openfhe.sh   # build OpenFHE 1.5.1 from source only if the wheel cannot be imported
bash src/evifl/he/seeded_prng/build.sh                    # seeded PRNG extension of OpenFHE
mkdir -p results && cp src/evifl/config/auditor_secret.bin results/   # auditor key of the paper's runs (see "Reproducibility")
python src/fl/envfp.py                                    # print the environment fingerprint
```

Bitwise-identical runs and replays require the same GPU model, driver, library versions and the deterministic mode of
the GPU libraries; the environment fingerprint (`src/fl/envfp.py`) records these items.

## Data

All datasets are public. Place them under `data/` (or set `PFL_DATA_ROOT`); the code only reads from this folder.

| Dataset | Source | Expected location |
|---|---|---|
| LGG | Kaggle `mateuszbuda/lgg-mri-segmentation` | `data/mateuszbuda/lgg-mri-segmentation/kaggle_3m/` |
| BraTS 2021 (Task 1) | BraTS 2021 training data, plus the BraTS-to-TCIA mapping table `BraTS2021_MappingToTCIA.xlsx` | training archive extracted to `work/raw/brats2021/`; mapping table in `data/` |
| BraTS-Africa | TCIA (`PKG - BraTS-Africa`, with `BraTS-Africa_TCIA_datainfo_v2.xlsx`) | `data/PKG - BraTS-Africa/BraTS-Africa/95_Glioma/`; info table in `data/` |

```bash
python src/data/prepare_clients.py                        # LGG
python src/data/prepare_brats.py --dataset brats2021
python src/data/prepare_brats.py --dataset africa
python src/data/prepare_brats.py --dataset brats_africa   # combined federation (after the two above)
```

Every institution is split by patient into training / reference / test sets (split seed 42). The dataset of a run is
selected with `PFL_DATASET` (`lgg`, `brats2021`, `africa`, `brats_africa`; the last one is the combined federation of
the 6 BraTS 2021 institutions and the 3 African centres).

## Training runs

One federated run is (dataset, experiment, scenario, method, seed):

```bash
PFL_DATASET=brats2021 python src/fl/fl_formal.py --exp B-E12 --scenario BS1L --method ours --seed 0
```

Methods: `fedavg`, `krum`, `trimmed`, `fltrust`, `ours` (EviFL), the ablations `ours_<variant>`, `selfreport`;
attacks are given with `--attack <hospital>:<start round>:<payload>` and misreporting with `--liar <hospital>:<value>`.
Results are written to `results/formal/<dataset>/<experiment>/<scenario>[_attack_...]/<method>/seed<k>/`
(`log.csv`, `patient_dice.json`, `model.pt`, `config.json` and the protocol logs).

The job lists in `jobs/` contain the training runs of this repository (1017 runs), with the arguments and environment
variables they were run with (reconstructed from the `config.json` of each run):

| Job list | Experiments |
|---|---|
| `main_lgg.txt` | L-E03, L-E04, L-E20 (including the centralized reference) |
| `main_brats.txt` | B-E12, B-E04, B-E20 (including the centralized reference), A-2 |
| `krum_logs.txt` | L-E08K, B-E08K (Krum reruns that only add the selection log) |
| `ablation.txt` | L-E13, B-E13, B-E13F |
| `forensics.txt` | L-E14, L-E14N, B-E14, B-E14N, L-E07a, B-E07a, A-E01, C-E01, R-E01_* |
| `revision.txt` | L/B-E22R, L/B-E21P, L/B-E21V, L/B-E14V, L/B-E23 |
| `calibration.txt` | attack-free calibration runs of the rule thresholds (optional, the thresholds are frozen) |

Batch runs use a GPU scheduler that can be paused, resumed and given a different set of GPUs at any time; resumed runs
are bitwise identical to uninterrupted ones:

```bash
python scripts/sched.py run jobs/main_lgg.txt
python scripts/sched.py status jobs/main_lgg.txt
echo "0,1" > work/control/gpus      # GPUs to use
touch work/control/pause            # pause; remove the file to continue
```

After training, the evaluation, statistics and figure scripts listed under "Paper items" and "Figures" are run on the
result folders; the usage of each script is given in its header.

## Scenario names

Result folders use internal scenario identifiers; the paper uses descriptive names (`src/data/scenario_names.py`).

| Paper (dataset: scenario) | Internal id | Degraded hospitals (share of training slices) and degradation |
|---|---|---|
| LGG: No degradation | `lgg/S0` | none |
| LGG: Noise ×1 | `lgg/S1` | HT (25.3%): brain-only Rician noise, σ = 0.20 |
| LGG: Noise ×2 | `lgg/S6b` | HT, FG (42.0%): brain-only Rician noise, σ = 0.20 |
| LGG: Mixed degradation | `lgg/S2` | HT: noise σ = 0.10; FG: blur σ = 2 + missing modality in 30% of patients |
| LGG: Bias field | `lgg/SB` | HT: bias field, amplitude 0.30 |
| LGG: Motion artifact | `lgg/SMo` | HT: motion artifact (30% of k-space lines, shift ≤ 6 pixels) |
| LGG: Label error | `lgg/SLab` | HT: label dilation/erosion by 4 pixels + 20% of tumor slices unlabelled |
| BraTS 2021: No degradation | `brats2021/S0` | none |
| BraTS 2021: Noise ×1 (CPTAC) | `brats2021/BS1S` | CPTAC (3.1%): noise σ = 0.20 |
| BraTS 2021: Noise ×1 (TCGAGBM) | `brats2021/BR1` | TCGAGBM (3.2%): noise σ = 0.20 |
| BraTS 2021: Noise ×1 (UPENN) | `brats2021/BS1L` | UPENN (49.1%): noise σ = 0.20 |
| BraTS 2021: Noise ×2 | `brats2021/BR2` | TCGAGBM, SITE4 (7.5%): noise σ = 0.20 |
| BraTS 2021: Noise ×3 | `brats2021/BR3` | TCGAGBM, SITE4, UPENN (56.6%): noise σ = 0.20 |
| BraTS 2021: Mixed degradation | `brats2021/BS2` | UPENN: noise σ = 0.10; CPTAC: blur σ = 2 + missing modality in 30% of patients |
| BraTS 2021: Bias field | `brats2021/BSB` | UPENN: bias field, amplitude 0.30 |
| BraTS 2021: Label error | `brats2021/BSLab` | UPENN: label error as above |
| BraTS 2021 + BraTS-Africa: No degradation | `brats_africa/S0` | none (6 BraTS 2021 + 3 African hospitals) |

## Paper items

| Paper item | Experiments (result folders) | Script |
|---|---|---|
| Protocol parameters (Table S1) | frozen settings | `evifl/config/`, `evifl/crypto/policy.py`, `evifl/he/blind.py`, `evifl/he/blind_count.py`, `evifl/audit/fs_weighting.py` |
| Segmentation results, training curves (Table 5, Fig. 3, Tables S2-S5) | L-E03, L-E04, L-E20; B-E12, B-E04, B-E20; A-2 | `analysis/stats_bootstrap.py`, `analysis/stats_tost.py`, `experiments/eval_hd95.py` |
| Aggregation decisions, identification of degraded hospitals (Fig. 4, Table S19) | the same runs + Krum logs L-E08K, B-E08K | `analysis/stats_identify.py` |
| Quality-score validity (Table 6, Tables S15-S18, Fig. S1-S2) | validity grid on the slice caches (no training) | `analysis/stats_validity.py`, `analysis/ablation_subscores.py`, `experiments/feas_dice.py`, `experiments/feas_train_validity.py`, `experiments/noise_check.py` |
| Real low-resource hospitals (Tables S10-S11) | A-2, B-E12 | `experiments/check_quality.py`, `experiments/eval_cross.py`; aggregation shares from `protocol_log.csv` of A-2 |
| Ablations, adaptive vs. full-strength auditing (Table 7, Tables S12-S14, S30) | L-E13, B-E13 | `analysis/stats_sig.py`, `analysis/stats_adaptive.py`, `analysis/stats_combo.py` |
| Number of scored slices, reference-set sensitivity (Tables S28-S29) | slice caches; R-E01_* | `experiments/scan_sample_size.py`, `analysis/stats_refsens.py`, `analysis/stats_supp.py` |
| Cross-stage binding, predictive attackers, draw rules, malicious updates, late non-update fix (Table 8, Tables S23-S26) | L/B-E22R, L/B-E21P, L/B-E21V, L/B-E14V, L/B-E23; B-E13F | `analysis/stats_rev.py` |
| Cheating detection and forensics, variants of data-substitution training (Table 9, Fig. 5, Tables S20-S22) | L-E14, L-E14N, B-E14, B-E14N, L-E07a, B-E07a, A-E01, C-E01 | `analysis/stats_trace.py`, `analysis/stats_detect_seeds.py`, `analysis/stats_supp.py`, `experiments/replay_formal.py`, `experiments/label_tamper_pdp.py` |
| Bitwise replay in different environments (Table S27) | single-round replays from the global models saved by L-E14 / B-E14 | `experiments/srfe_replay.py`, `analysis/srfe_stats.py` |
| Cost (Fig. 6, Table S31, Fig. S3) | benchmarks | `experiments/bench_brats_audit.py`, `experiments/bench_scale.py`, `experiments/bench_transfer.py`, `experiments/scan_sample_size.py` |

All paths are relative to `src/`. Evaluation convention: test slices are stacked back into 3D volumes per patient; Dice
and HD95 are computed per patient and averaged; the model of the last round (round 50) is used; 5 seeds (0-4). HD95 is
in mm for the BraTS datasets and in voxels for LGG.

## Reproducibility

- Unit tests: `cd src/evifl && python -m pytest tests -q`.
- The frozen protocol settings (quality calibration, label calibration, noise flooding, rule thresholds) are in
  `src/evifl/config/`; `src/evifl/audit/calibration.py`, `src/evifl/audit/label_calibration.py`,
  `src/evifl/tools/flood_calib.py` and `src/evifl/tools/calibrate_rules.py` recompute them (see the header of each script).
- The random spot check of a hospital is drawn from the auditor's unique signature on the submitted update (VRF rule,
  default). The data-substitution experiments made before this rule was introduced (L-E14, B-E14, A-E01, C-E01) and
  the comparison runs L/B-E21P use the earlier seed-based draw; their job lines set `PFL_SPOT_RULE=public`.
- The VRF draw depends on the auditor's secret key. `src/evifl/config/auditor_secret.bin` is the simulated key used for
  the paper's runs (it has no security relevance; it is copied to `results/auditor_secret.bin` by the `env` stage). Without
  it a fresh key is generated and the VRF-based draws differ from the paper.
- Label-error runs made before the label sub-score was added are kept as the variants `ours_nolabel` and
  `ours_combo_nolabel`; for all other runs made before that change the label sub-score is 1 for every hospital, so they
  are unaffected.
- The released code was checked against the development code: on the same GPU, runs of EviFL, FedAvg and a
  data-substitution attack give bitwise-identical models, per-patient Dice, training logs and protocol logs, and the
  statistics scripts reproduce the reported numbers from the run records.

## Figures

```bash
bash paper_figures/make_all.sh     # writes figures/fig3.pdf ... figS3.pdf
```

## Citation

If you use this code, please cite the paper (citation to be added after publication).

## License

MIT License (see `LICENSE`). `src/evifl/he/seeded_prng/include/utils/prng/prng.h` is part of OpenFHE and is distributed
under the BSD 2-Clause License stated in that file (see `THIRD_PARTY_NOTICES.md`).

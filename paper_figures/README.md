# Figure scripts

Scripts that draw the data figures of the paper from the outputs of the experiments (nothing is retrained). The
schematic Fig. 1 (overview) and Fig. 2 (auditing process) are drawings and are not included.

| Figure | Script | Input (relative to the repository root) |
|---|---|---|
| Fig. 3 Training curves of all scenarios | `fig3_training.py` | `results/formal/<dataset>/<exp>/<scenario>/<method>/seed*/log.csv` |
| Fig. 4 Aggregation decisions | `fig4_decision.py` | `protocol_log.csv`, `fltrust_log.csv`, `krum_log.csv`, `patient_dice.json` of L-E03/L-E04/L-E20 and B-E12/B-E04/B-E20, Krum logs L-E08K/B-E08K; `src/evifl/config/aggregation_rules*.json` |
| Fig. 5 Forensics of data-substitution training | `fig5_forensics.py` | `results/formal/{lgg/L-E14,lgg/L-E14N,brats2021/B-E14}`, `*_replay_*.csv` of `src/experiments/replay_formal.py` |
| Fig. 6 Audit cost | `fig6_cost.py` | `results/formal/<dataset>/C14_rounds_whole.csv`, `C7_registration_whole.md`, `lgg/C8_score.md`, `client_log.csv` of the FedAvg runs |
| Fig. S1 Degradation examples (LGG) | `figS1_degradation.py` | slice cache in `work/cache`, `results/formal/lgg/R-E04_validity.csv`, L-E20 label-error runs |
| Fig. S2 Quality score vs. Dice | `figS2_quality_dice.py` | `results/feasibility/<dataset>/dice_link.csv` |
| Fig. S3 Audit parameters | `figS3_audit_params.py` | `results/scan/<dataset>/sample_size.csv`, `results/formal/lgg/C8_pdp.md` |

`figcommon.py` holds the paths, colours and scenario names. Run all: `bash paper_figures/make_all.sh` (matplotlib;
Fig. S1 also imports the project sources). Output: `figures/<name>.pdf` and `.png`.

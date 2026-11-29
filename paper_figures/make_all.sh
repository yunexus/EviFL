#!/usr/bin/env bash
# Draw the data figures of the EviFL paper (main text: Fig. 3-6; supplementary material: Fig. S1-S3) from the outputs
# of the experiments. EVIFL_ROOT is the repository root (default: parent of this folder); EVIFL_FIG_DIR is the output
# folder (default: figures/ in the repository root).
# Usage: bash paper_figures/make_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
$PY fig3_training.py
$PY fig4_decision.py
$PY fig5_forensics.py
$PY fig6_cost.py
PFL_DATASET=lgg $PY figS1_degradation.py
$PY figS2_quality_dice.py
$PY figS3_audit_params.py

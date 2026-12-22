#!/bin/bash
# ============================================================
#  model17 fine trace: last segment, the final collect (rows, slope change at
#  g_MF, free hinge breaks, figures) after job AFTER (the last gate).
#  Only sbatch calls and bookkeeping (Sheldon gate form).
#
#      AFTER=<jobid> RUN_TAG=<tag> bash scripts/submit_model17_trace_collect.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
AFTER="${AFTER:?set AFTER (job id to wait for)}"
export OUT_ROOT="${OUT_ROOT:-results_rate_model17}"
export COARSE_ROOT="${COARSE_ROOT:-results_rate_model17}"
export DS="${DS:-0.1 0.25 0.5 0.75 0.9}"
export G_MIN="${G_MIN:-0}"
export G_MAX="${G_MAX:-4}"
export G_STEP="${G_STEP:-0.125}"
export JP="${JP:-m17t}"
export STATE="${OUT_ROOT}/_state_${JP}_${RUN_TAG}"
export TAG="[model17 trace]"
export COLLECT="scripts/model17_trace_collect.py"
export CARGS="--out_root ${OUT_ROOT} --coarse_root ${COARSE_ROOT} --ds ${DS} --g_min ${G_MIN} --g_max ${G_MAX} --g_step ${G_STEP}"
mkdir -p logs "$STATE"

COL=$(sbatch --parsable --job-name="${JP}_collect" --dependency="afterany:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,STAGE=collect scripts/trace_ctl.slurm.sh)
echo "$TAG final collect ${COL%%;*}, outputs ${OUT_ROOT}/model17_trace{.npz,_rows.png,_lines.png}"

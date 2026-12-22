#!/bin/bash
# ============================================================
#  Rydberg-chain trace rows gamma_phi = 0.1, 0.2, 0.3: last segment, the
#  final collect after job AFTER (the last gate).  Writes
#  $OUT_ROOT/rydberg_trace_V3_lo{.npz,_rows.png,_lines.png}.
#  Only sbatch calls and bookkeeping (Sheldon gate form).
#
#      AFTER=<jobid> RUN_TAG=<tag> bash scripts/submit_rydberg_trace_lo_collect.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
AFTER="${AFTER:?set AFTER (job id to wait for)}"
export OUT_ROOT="${OUT_ROOT:-results_rate_rydberg}"
export COARSE_ROOT="${COARSE_ROOT:-results_rate_rydberg}"
export JP="${JP:-rydlo}"
export STATE="${OUT_ROOT}/_state_${JP}_${RUN_TAG}"
export TAG="[rydberg trace lo]"
export COLLECT="scripts/rydberg_trace_collect.py"
export CARGS="--out_root ${OUT_ROOT} --coarse_root ${COARSE_ROOT} --V 3 --gammas 0.1 0.2 0.3 --d_min=-1 --d_step 0.125 --tag _lo"
mkdir -p logs "$STATE"

COL=$(sbatch --parsable --job-name="${JP}_collect" --dependency="afterany:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,STAGE=collect scripts/trace_ctl.slurm.sh)
echo "$TAG final collect ${COL%%;*}, outputs ${OUT_ROOT}/rydberg_trace_V3_lo{.npz,_rows.png,_lines.png}"

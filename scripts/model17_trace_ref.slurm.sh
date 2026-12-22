#!/bin/bash
# ============================================================
#  SLURM job array: one refine round of the model17 fine trace
#  (scripts/model17_trace_worker.py --stage refine), 165 points, one per task.
#
#    D_EXT=m ROUND=r    refine round r at d_ext m (8 or 12); does nothing if
#                       $STATE/stop_d<m> exists (written by the gate job of
#                       scripts/trace_ctl.slurm.sh after PATIENCE quiet rounds)
#
#  Submitted only by scripts/submit_model17_trace.sh (dependency chain).
#  Reads and writes $OUT_ROOT/model17_trace/.
# ============================================================

#SBATCH --job-name=m17t_ref
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --array=0-164
#SBATCH --output=logs/m17trace_%x_%A_%a.out
#SBATCH --error=logs/m17trace_%x_%A_%a.err

OUT_ROOT=${OUT_ROOT:-results_rate_model17}
COARSE_ROOT=${COARSE_ROOT:-results_rate_model17}
DS=${DS:-"0.1 0.25 0.5 0.75 0.9"}
G_MIN=${G_MIN:-0}
G_MAX=${G_MAX:-4}
G_STEP=${G_STEP:-0.125}
N_CHUNKS=${N_CHUNKS:-165}             # must match the --array size
SEED=${SEED:-0}
D_EXT=${D_EXT:?set D_EXT (8 or 12)}
ROUND=${ROUND:?set ROUND}
MAX_SECONDS_REF8=${MAX_SECONDS_REF8:-1200}
MAX_SECONDS_REF12=${MAX_SECONDS_REF12:-3600}
STATE=${STATE:-}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

if [ -n "$STATE" ] && [ -f "${STATE}/stop_d${D_EXT}" ]; then
    echo "[model17 trace] d_ext ${D_EXT} round ${ROUND}: stopped by the gate; nothing to do"
    exit 0
fi

echo "[model17 trace] refine d_ext ${D_EXT} round ${ROUND}, chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/model17_trace_worker.py \
    --stage             refine \
    --ds                $DS \
    --g_min             "$G_MIN" \
    --g_max             "$G_MAX" \
    --g_step            "$G_STEP" \
    --coarse_root       "$COARSE_ROOT" \
    --seed              "$SEED" \
    --out_root          "$OUT_ROOT" \
    --task_id           "$TASK" \
    --n_chunks          "$N_CHUNKS" \
    --d_ext             "$D_EXT" \
    --round             "$ROUND" \
    --max_seconds_ref8  "$MAX_SECONDS_REF8" \
    --max_seconds_ref12 "$MAX_SECONDS_REF12"
echo "[model17 trace] refine chunk ${TASK}: done"

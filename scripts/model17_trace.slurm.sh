#!/bin/bash
# ============================================================
#  SLURM job array: fine rows of the model17 rate (dissipative Ising,
#  arXiv:1606.08863) across the mean-field dome, d_ext 8 and 12
#  (scripts/model17_trace_worker.py).  165 points (5 rows x 33 g values),
#  one per task.
#
#    STAGE=seed                      d8 then d12 at every point
#    STAGE=smoke                     two points, short budgets, into
#                                    $SMOKE_ROOT (--array=0-0)
#  The refine rounds use scripts/model17_trace_ref.slurm.sh (shorter limit).
#
#  Submitted only by scripts/submit_model17_trace.sh (dependency chain).
#
#  Reads the coarse frames in $COARSE_ROOT/model17{,_real,_d12}/ (read only);
#  writes $OUT_ROOT/model17_trace/.
# ============================================================

#SBATCH --job-name=m17t
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:30:00
#SBATCH --array=0-164
#SBATCH --output=logs/m17trace_%x_%A_%a.out
#SBATCH --error=logs/m17trace_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (seed | smoke)}
OUT_ROOT=${OUT_ROOT:-results_rate_model17}
COARSE_ROOT=${COARSE_ROOT:-results_rate_model17}
DS=${DS:-"0.1 0.25 0.5 0.75 0.9"}
G_MIN=${G_MIN:-0}
G_MAX=${G_MAX:-4}
G_STEP=${G_STEP:-0.125}
N_CHUNKS=${N_CHUNKS:-165}             # must match the --array size
SEED=${SEED:-0}
D_EXT=${D_EXT:-12}
ROUND=${ROUND:-1}
MAX_SECONDS8=${MAX_SECONDS8:-1800}
MAX_SECONDS12=${MAX_SECONDS12:-7200}
MAX_SECONDS_REF8=${MAX_SECONDS_REF8:-1200}
MAX_SECONDS_REF12=${MAX_SECONDS_REF12:-3600}
SMOKE_ROOT=${SMOKE_ROOT:-${OUT_ROOT}/_smoke_trace}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

COMMON=(--ds $DS --g_min "$G_MIN" --g_max "$G_MAX" --g_step "$G_STEP"
        --coarse_root "$COARSE_ROOT" --seed "$SEED")

if [ "$STAGE" = "smoke" ]; then
    echo "[model17 trace] smoke test into ${SMOKE_ROOT}"
    python scripts/model17_trace_worker.py --smoke "${COMMON[@]}" \
        --out_root "${SMOKE_ROOT}"
    rc=$?
    echo "[model17 trace] smoke test: exit code ${rc}"
    exit "$rc"
fi

echo "[model17 trace] stage ${STAGE} d_ext ${D_EXT} round ${ROUND}, chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/model17_trace_worker.py "${COMMON[@]}" \
    --stage             "$STAGE" \
    --out_root          "$OUT_ROOT" \
    --task_id           "$TASK" \
    --n_chunks          "$N_CHUNKS" \
    --d_ext             "$D_EXT" \
    --round             "$ROUND" \
    --max_seconds8      "$MAX_SECONDS8" \
    --max_seconds12     "$MAX_SECONDS12" \
    --max_seconds_ref8  "$MAX_SECONDS_REF8" \
    --max_seconds_ref12 "$MAX_SECONDS_REF12"
echo "[model17 trace] stage ${STAGE}, chunk ${TASK}: done"

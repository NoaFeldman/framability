#!/bin/bash
# ============================================================
#  SLURM job array: trace the edge and the wedge of the Rydberg-chain rate
#  (V = 3) across gamma_phi at d_ext 8 and 12 (scripts/rydberg_trace_worker.py).
#  165 fine points (5 rows x 33 Delta values), one per task.
#
#    STAGE=seed                      d8 then d12 at every point
#    STAGE=refine D_EXT=m ROUND=r    one refine round at d_ext m (8 or 12)
#    STAGE=smoke                     two points, budgets of seconds, into
#                                    $OUT_ROOT/_smoke_trace (--array=0-0)
#
#  Driven by scripts/submit_rydberg_trace.sh; by hand, e.g.
#      STAGE=seed sbatch --array=0-164 scripts/rydberg_trace.slurm.sh
#
#  Reads the coarse frames in $COARSE_ROOT/ryd_V3_s2/ (read only); writes
#  $OUT_ROOT/trace_V3/.
# ============================================================

#SBATCH --job-name=rydt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:30:00
#SBATCH --array=0-164
#SBATCH --output=logs/rydtrace_%x_%A_%a.out
#SBATCH --error=logs/rydtrace_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (seed | refine | smoke)}
OUT_ROOT=${OUT_ROOT:-results_rate_rydberg}
COARSE_ROOT=${COARSE_ROOT:-results_rate_rydberg}
V=${V:-3}
GAMMAS=${GAMMAS:-"0 0.4 0.8 1.2 1.6"}
D_MIN=${D_MIN:--1}
D_STEP=${D_STEP:-0.125}
N_CHUNKS=${N_CHUNKS:-165}             # must match the --array size
SEED=${SEED:-0}
D_EXT=${D_EXT:-12}
ROUND=${ROUND:-1}
MAX_SECONDS8=${MAX_SECONDS8:-1800}
MAX_SECONDS12=${MAX_SECONDS12:-7200}
MAX_SECONDS_REF8=${MAX_SECONDS_REF8:-1200}
MAX_SECONDS_REF12=${MAX_SECONDS_REF12:-3600}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

COMMON=(--V "$V" --gammas $GAMMAS --d_min="$D_MIN" --d_step "$D_STEP"
        --coarse_root "$COARSE_ROOT" --seed "$SEED")

if [ "$STAGE" = "smoke" ]; then
    echo "[rydberg trace] smoke test into ${OUT_ROOT}/_smoke_trace"
    python scripts/rydberg_trace_worker.py --smoke "${COMMON[@]}" \
        --out_root "${OUT_ROOT}/_smoke_trace"
    rc=$?
    echo "[rydberg trace] smoke test: exit code ${rc}"
    exit "$rc"
fi

echo "[rydberg trace] stage ${STAGE} d_ext ${D_EXT} round ${ROUND}, chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/rydberg_trace_worker.py "${COMMON[@]}" \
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
echo "[rydberg trace] stage ${STAGE}, chunk ${TASK}: done"

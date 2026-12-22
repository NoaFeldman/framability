#!/bin/bash
# ============================================================
#  SLURM job array: Rydberg-chain trace (V = 3), extra rows gamma_phi = 0.1,
#  0.2, 0.3 (between the gamma_phi = 0 row, edge at Delta ~ -0.25, and the
#  0.4 row, edge at ~ 0.7 at d12), Delta = -1 .. 3 step 0.125: 99 points,
#  one per task.  Writes $OUT_ROOT/trace_V3_lo/.  Starts: the coarse map
#  ($COARSE_ROOT/ryd_V3_s2/, read only) and the frames of all five rows of
#  the first trace at the same Delta ($OUT_ROOT/trace_V3/, read only).
#
#    STAGE=seed     d8 then d12 at every point (done points are skipped)
#    STAGE=smoke    (--array=0-0) two points, short budgets, into $SMOKE_ROOT
#  Refine rounds: scripts/rydberg_trace_lo_ref.slurm.sh.
#
#  Submitted only by scripts/submit_rydberg_trace_lo.sh (dependency chain).
# ============================================================

#SBATCH --job-name=rydlo
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:30:00
#SBATCH --array=0-98
#SBATCH --output=logs/rydlo_%x_%A_%a.out
#SBATCH --error=logs/rydlo_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (seed | smoke)}
OUT_ROOT=${OUT_ROOT:-results_rate_rydberg}
COARSE_ROOT=${COARSE_ROOT:-results_rate_rydberg}
N_CHUNKS=${N_CHUNKS:-99}              # must match the --array size
SEED=${SEED:-0}
MAX_SECONDS8=${MAX_SECONDS8:-1800}
MAX_SECONDS12=${MAX_SECONDS12:-7200}
SMOKE_ROOT=${SMOKE_ROOT:-${OUT_ROOT}/_smoke_lo}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="[rydberg trace lo]"

COMMON=(--V 3 --gammas 0.1 0.2 0.3 --d_min=-1 --d_step 0.125 --tag _lo
        --seed_trace "${OUT_ROOT}/trace_V3" --seed_trace_rows 0 1 2 3 4
        --coarse_root "$COARSE_ROOT" --seed "$SEED")

if [ "$STAGE" = "smoke" ]; then
    echo "$TAG smoke test into ${SMOKE_ROOT}"
    python scripts/rydberg_trace_worker.py --smoke "${COMMON[@]}" --out_root "$SMOKE_ROOT"
    rc=$?
    echo "$TAG smoke test: exit code ${rc}"
    exit "$rc"
fi

echo "$TAG stage ${STAGE}, chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/rydberg_trace_worker.py "${COMMON[@]}" \
    --stage         "$STAGE" \
    --out_root      "$OUT_ROOT" \
    --task_id       "$TASK" \
    --n_chunks      "$N_CHUNKS" \
    --max_seconds8  "$MAX_SECONDS8" \
    --max_seconds12 "$MAX_SECONDS12"
echo "$TAG stage ${STAGE}, chunk ${TASK}: done"

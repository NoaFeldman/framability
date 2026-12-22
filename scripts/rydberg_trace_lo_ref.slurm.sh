#!/bin/bash
# ============================================================
#  SLURM job array: one refine round of the Rydberg-chain trace rows
#  gamma_phi = 0.1, 0.2, 0.3 (99 points, one per task; $OUT_ROOT/trace_V3_lo/).
#  Settings of the heavier row-refine run: budgets 1800 / 6000 s, 6 polished
#  starts, 20 hops, neighbours +-6 along the row and the same Delta (+-1) from
#  the other rows, plus the frames of the first trace at the same Delta.
#
#    D_EXT=m ROUND=r   refine round r at d_ext m (8 or 12); does nothing if
#                      $STATE/stop_d<m> exists (written by the gate job of
#                      scripts/trace_ctl.slurm.sh after PATIENCE quiet rounds)
#
#  Submitted only by scripts/submit_rydberg_trace_lo_rounds.sh.
# ============================================================

#SBATCH --job-name=rydlo_ref
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-98
#SBATCH --output=logs/rydlo_%x_%A_%a.out
#SBATCH --error=logs/rydlo_%x_%A_%a.err

OUT_ROOT=${OUT_ROOT:-results_rate_rydberg}
COARSE_ROOT=${COARSE_ROOT:-results_rate_rydberg}
N_CHUNKS=${N_CHUNKS:-99}              # must match the --array size
SEED=${SEED:-1}
D_EXT=${D_EXT:?set D_EXT (8 or 12)}
ROUND=${ROUND:?set ROUND}
MAX_SECONDS_REF8=${MAX_SECONDS_REF8:-1800}
MAX_SECONDS_REF12=${MAX_SECONDS_REF12:-6000}
STATE=${STATE:-}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="[rydberg trace lo]"

if [ -n "$STATE" ] && [ -f "${STATE}/stop_d${D_EXT}" ]; then
    echo "$TAG d_ext ${D_EXT} round ${ROUND}: stopped by the gate; nothing to do"
    exit 0
fi

echo "$TAG refine d_ext ${D_EXT} round ${ROUND}, chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/rydberg_trace_worker.py \
    --stage refine --V 3 --gammas 0.1 0.2 0.3 --d_min=-1 --d_step 0.125 --tag _lo \
    --seed_trace "${OUT_ROOT}/trace_V3" --seed_trace_rows 0 1 2 3 4 \
    --coarse_root       "$COARSE_ROOT" \
    --seed              "$SEED" \
    --out_root          "$OUT_ROOT" \
    --task_id           "$TASK" \
    --n_chunks          "$N_CHUNKS" \
    --d_ext             "$D_EXT" \
    --round             "$ROUND" \
    --max_seconds_ref8  "$MAX_SECONDS_REF8" \
    --max_seconds_ref12 "$MAX_SECONDS_REF12" \
    --n_polish 6 --hops 20 --row_radius 6 --cross_rows 0
echo "$TAG refine chunk ${TASK}: done"

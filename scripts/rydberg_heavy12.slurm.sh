#!/bin/bash
# ============================================================
#  SLURM job array: heavier d_ext 12 search on the Rydberg-chain cut points
#  (scripts/rydberg_heavy12_worker.py).  One item = (cut point, strategy);
#  172 items for the default 86 points x 2 strategies (struct, random), one
#  per task; with more items than tasks, task t takes items t, t + N_CHUNKS, ...
#
#    STAGE=heavy   the search (default)
#    STAGE=smoke   two points, budgets of seconds, into $OUT_ROOT/_smoke_heavy
#                  (submit with --array=0-0)
#
#  Driven by scripts/submit_rydberg_heavy12.sh; by hand:
#      N_CHUNKS=172 sbatch --array=0-171 scripts/rydberg_heavy12.slurm.sh
# ============================================================

#SBATCH --job-name=rydh
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --array=0-171
#SBATCH --output=logs/rydheavy_%x_%A_%a.out
#SBATCH --error=logs/rydheavy_%x_%A_%a.err

STAGE=${STAGE:-heavy}
OUT_ROOT=${OUT_ROOT:-results_rate_rydberg}
CUTS=${CUTS:-"ryd_V3:delta=1 ryd_V10:delta=1 ryd_V10:delta=6 ryd_V3:gamma_phi=0 ryd_V10:gamma_phi=0 ryd_V3:gamma_phi=1.6"}
STRIDE=${STRIDE:-2}
N_CHUNKS=${N_CHUNKS:-172}             # must match the --array size
SEED=${SEED:-0}
MAX_SECONDS=${MAX_SECONDS:-18000}     # per item; keep below --time
N_RANDOM=${N_RANDOM:-40}
HOPS=${HOPS:-24}
POLISH_ITERS=${POLISH_ITERS:-150}
N_SOURCES=${N_SOURCES:-3}
H_STEPS=${H_STEPS:-10}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

if [ "$STAGE" = "smoke" ]; then
    echo "[rydberg heavy12] smoke test into ${OUT_ROOT}/_smoke_heavy"
    python scripts/rydberg_heavy12_worker.py --smoke \
        --out_root "${OUT_ROOT}/_smoke_heavy" --stride "$STRIDE" --seed "$SEED"
    rc=$?
    echo "[rydberg heavy12] smoke test: exit code ${rc}"
    exit "$rc"
fi

echo "[rydberg heavy12] chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/rydberg_heavy12_worker.py \
    --out_root     "$OUT_ROOT" \
    --cuts         $CUTS \
    --stride       "$STRIDE" \
    --task_id      "$TASK" \
    --n_chunks     "$N_CHUNKS" \
    --seed         "$SEED" \
    --max_seconds  "$MAX_SECONDS" \
    --n_random     "$N_RANDOM" \
    --hops         "$HOPS" \
    --polish_iters "$POLISH_ITERS" \
    --n_sources    "$N_SOURCES" \
    --h_steps      "$H_STEPS"
echo "[rydberg heavy12] chunk ${TASK}: done"

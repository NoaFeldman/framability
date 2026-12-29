#!/bin/bash
# ============================================================
#  SLURM job array: one refine round of the hard-core Bose-Hubbard cuts
#  (198 points, one per task), scripts/hcb_cuts_worker.py --stage refine, at
#  d_ext 6, then 8, then 10 (budgets 10 + 20 + 40 min).  ROUND=r.  A frame
#  size whose gate job wrote $STATE/stop_d<m> (two quiet rounds) is skipped.
#  Output: $OUT_ROOT/cuts_hcb_g01/pt_<i>_<c>_ref_d<m>_r<NN>.npz
# ============================================================

#SBATCH --job-name=hcbc_ref
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=02:00:00
#SBATCH --array=0-197
#SBATCH --output=logs/hcbc_%x_%A_%a.out
#SBATCH --error=logs/hcbc_%x_%A_%a.err

OUT_ROOT=${OUT_ROOT:-results_rate_hcb}
COARSE_ROOT=${COARSE_ROOT:-results_rate_hcb}
N_CHUNKS=${N_CHUNKS:-198}             # must match the --array size
SEED=${SEED:-1}
ROUND=${ROUND:?set ROUND}
STATE=${STATE:-}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="[hcb cuts]"

for M in 6 8 10; do
    if [ -n "$STATE" ] && [ -f "${STATE}/stop_d${M}" ]; then
        echo "$TAG d${M} round ${ROUND}: stopped by the gate; nothing to do"
        continue
    fi
    echo "$TAG refine d${M} round ${ROUND}, chunk ${TASK}/${N_CHUNKS}: starting"
    python scripts/hcb_cuts_worker.py --stage refine \
        --out_root "$OUT_ROOT" --coarse_root "$COARSE_ROOT" \
        --task_id "$TASK" --n_chunks "$N_CHUNKS" --seed "$SEED" \
        --d_ext "$M" --round "$ROUND"
done
echo "$TAG refine chunk ${TASK}: done"

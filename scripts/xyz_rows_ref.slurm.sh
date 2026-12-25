#!/bin/bash
# ============================================================
#  SLURM job array: one refine round of the XYZ d12 check (93 points, one per
#  task), scripts/xyz_rows_worker.py --stage refine.  D_EXT=8|12, ROUND=r.
#  Exits at once if the gate job wrote $STATE/stop_d<D_EXT> (two quiet rounds).
#  Budgets: d8 30 min, d12 100 min per point.
#  Output: $OUT_ROOT/rows_xyz_g1/pt_<ix>_<ir>_ref_d<m>_r<NN>.npz
# ============================================================

#SBATCH --job-name=xyzr_ref
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-92
#SBATCH --output=logs/xyzr_%x_%A_%a.out
#SBATCH --error=logs/xyzr_%x_%A_%a.err

OUT_ROOT=${OUT_ROOT:-results_rate_xyz}
COARSE_ROOT=${COARSE_ROOT:-results_rate_xyz}
N_CHUNKS=${N_CHUNKS:-93}              # must match the --array size
SEED=${SEED:-1}
D_EXT=${D_EXT:?set D_EXT (8 or 12)}
ROUND=${ROUND:?set ROUND}
STATE=${STATE:-}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="[xyz rows]"

if [ -n "$STATE" ] && [ -f "${STATE}/stop_d${D_EXT}" ]; then
    echo "$TAG d_ext ${D_EXT} round ${ROUND}: stopped by the gate; nothing to do"
    exit 0
fi

echo "$TAG refine d_ext ${D_EXT} round ${ROUND}, chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/xyz_rows_worker.py --stage refine \
    --out_root "$OUT_ROOT" --coarse_root "$COARSE_ROOT" \
    --task_id "$TASK" --n_chunks "$N_CHUNKS" --seed "$SEED" \
    --d_ext "$D_EXT" --round "$ROUND" \
    --max_seconds_ref8 1800 --max_seconds_ref12 6000
echo "$TAG refine chunk ${TASK}: done"

#!/bin/bash
# ============================================================
#  SLURM job array: one d8 refine round of the XYZ onset run (248 points,
#  2 per task), scripts/xyz_rows_worker.py --preset onset --stage refine.
#  ROUND=r.  Exits at once if the gate job wrote $STATE/stop_d8 (two quiet
#  rounds).  Budget 25 min per point.
#  Output: $OUT_ROOT/rows_xyz_g1_onset/pt_<ix>_<ir>_ref_d8_r<NN>.npz
# ============================================================

#SBATCH --job-name=xyzo_ref
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=02:00:00
#SBATCH --array=0-123
#SBATCH --output=logs/xyzo_%x_%A_%a.out
#SBATCH --error=logs/xyzo_%x_%A_%a.err

OUT_ROOT=${OUT_ROOT:-results_rate_xyz}
COARSE_ROOT=${COARSE_ROOT:-results_rate_xyz}
N_CHUNKS=${N_CHUNKS:-124}             # must match the --array size
SEED=${SEED:-1}
ROUND=${ROUND:?set ROUND}
STATE=${STATE:-}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="[xyz onset]"

if [ -n "$STATE" ] && [ -f "${STATE}/stop_d8" ]; then
    echo "$TAG d8 round ${ROUND}: stopped by the gate; nothing to do"
    exit 0
fi

echo "$TAG refine d8 round ${ROUND}, chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/xyz_rows_worker.py --preset onset --stage refine \
    --out_root "$OUT_ROOT" --coarse_root "$COARSE_ROOT" \
    --task_id "$TASK" --n_chunks "$N_CHUNKS" --seed "$SEED" \
    --d_ext 8 --round "$ROUND"
echo "$TAG refine chunk ${TASK}: done"

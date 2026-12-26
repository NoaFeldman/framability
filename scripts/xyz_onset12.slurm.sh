#!/bin/bash
# ============================================================
#  SLURM job array: d12 subset of the XYZ onset run (filter test 1): rows
#  Jy = 1.25, 1.5, 2.5, Jx 0.65 .. 1.05 (51 points, one per task),
#  scripts/xyz_rows_worker.py --preset onset.
#
#    STAGE=seed12          d12 seed per point (up to 2 h), starts from the
#                          point's d8 frame (split / augmented), coarse map,
#                          d12 frames of the rows run, library
#    STAGE=refine ROUND=r  one d12 refine round (up to 100 min per point);
#                          exits at once if $STATE/stop_d12 exists
#  Submitted by scripts/submit_xyz_onset.sh (dependency chain, Sheldon gate).
#  Output: $OUT_ROOT/rows_xyz_g1_onset/pt_<ix>_<ir>_{seed_d12,ref_d12_r<NN>}.npz
# ============================================================

#SBATCH --job-name=xyzo_d12
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=03:00:00
#SBATCH --array=0-50
#SBATCH --output=logs/xyzo_%x_%A_%a.out
#SBATCH --error=logs/xyzo_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (seed12 | refine)}
OUT_ROOT=${OUT_ROOT:-results_rate_xyz}
COARSE_ROOT=${COARSE_ROOT:-results_rate_xyz}
N12=${N12:-51}                        # must match the --array size
SEED=${SEED:-2}
STATE=${STATE:-}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="[xyz onset d12]"

if [ "$STAGE" = "seed12" ]; then
    echo "$TAG seed12, chunk ${TASK}/${N12}: starting"
    python scripts/xyz_rows_worker.py --preset onset --stage seed12 \
        --out_root "$OUT_ROOT" --coarse_root "$COARSE_ROOT" \
        --task_id "$TASK" --n_chunks "$N12" --seed "$SEED"
    echo "$TAG seed12 chunk ${TASK}: done"
    exit 0
fi

ROUND=${ROUND:?set ROUND}
if [ -n "$STATE" ] && [ -f "${STATE}/stop_d12" ]; then
    echo "$TAG d12 round ${ROUND}: stopped by the gate; nothing to do"
    exit 0
fi
echo "$TAG refine d12 round ${ROUND}, chunk ${TASK}/${N12}: starting"
python scripts/xyz_rows_worker.py --preset onset --stage refine \
    --out_root "$OUT_ROOT" --coarse_root "$COARSE_ROOT" \
    --task_id "$TASK" --n_chunks "$N12" --seed "$SEED" \
    --d_ext 12 --round "$ROUND"
echo "$TAG refine chunk ${TASK}: done"

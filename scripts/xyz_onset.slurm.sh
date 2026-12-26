#!/bin/bash
# ============================================================
#  SLURM job array: onset run of the dissipative XYZ rate (xyz_g1), d8 on
#  rows Jy = 1.125 .. 3, Jx 0.4 .. 1.15 step 0.025 (248 points, 2 per task),
#  scripts/xyz_rows_worker.py --preset onset.  Starts: the coarse map
#  results_rate_xyz/xyz_g1_s2/ and the rows run results_rate_xyz/rows_xyz_g1/
#  (both read only).
#
#    STAGE=seed    d8 per point (up to 30 min each)
#    STAGE=smoke   two points with budgets of seconds into $SMOKE_ROOT
#                  (submit with --array=0-0)
#  Refine rounds: scripts/xyz_onset_ref.slurm.sh.  Submitted by
#  scripts/submit_xyz_onset.sh (dependency chain, Sheldon gate).
#  Output: $OUT_ROOT/rows_xyz_g1_onset/pt_<ix>_<ir>_seed_d8.npz
# ============================================================

#SBATCH --job-name=xyzo_seed
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=03:00:00
#SBATCH --array=0-123
#SBATCH --output=logs/xyzo_%x_%A_%a.out
#SBATCH --error=logs/xyzo_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (seed | smoke)}
OUT_ROOT=${OUT_ROOT:-results_rate_xyz}
COARSE_ROOT=${COARSE_ROOT:-results_rate_xyz}
SMOKE_ROOT=${SMOKE_ROOT:-${OUT_ROOT}/_smoke_onset}
N_CHUNKS=${N_CHUNKS:-124}             # must match the --array size
SEED=${SEED:-0}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="[xyz onset]"

if [ "$STAGE" = "smoke" ]; then
    echo "$TAG smoke test into ${SMOKE_ROOT}"
    python scripts/xyz_rows_worker.py --preset onset --smoke --out_root "$SMOKE_ROOT" \
        --coarse_root "$COARSE_ROOT" --prev_rows "${OUT_ROOT}/rows_xyz_g1" --seed "$SEED"
    rc=$?
    echo "$TAG smoke test: exit code ${rc}"
    exit "$rc"
fi

echo "$TAG seed, chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/xyz_rows_worker.py --preset onset --stage seed \
    --out_root "$OUT_ROOT" --coarse_root "$COARSE_ROOT" \
    --task_id "$TASK" --n_chunks "$N_CHUNKS" --seed "$SEED"
echo "$TAG seed chunk ${TASK}: done"

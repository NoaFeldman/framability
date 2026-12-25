#!/bin/bash
# ============================================================
#  SLURM job array: d12 check of the dissipative XYZ rate (xyz_g1) on fine Jx
#  rows Jy = 0.5, 1.5, 2.0 (Jx 0.5 .. 2.0 step 0.05, 93 points, one per task),
#  scripts/xyz_rows_worker.py.  Starts from the coarse map results_rate_xyz/xyz_g1_s2/.
#
#    STAGE=seed    d8 (up to 30 min), then d12 (up to 2 h) per point
#    STAGE=smoke   two points with budgets of seconds into $SMOKE_ROOT
#                  (submit with --array=0-0)
#  Refine rounds: scripts/xyz_rows_ref.slurm.sh.  Submitted by
#  scripts/submit_xyz_rows.sh (dependency chain, Sheldon gate).
#  Output: $OUT_ROOT/rows_xyz_g1/pt_<ix>_<ir>_seed_d<m>.npz
# ============================================================

#SBATCH --job-name=xyzr_seed
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:30:00
#SBATCH --array=0-92
#SBATCH --output=logs/xyzr_%x_%A_%a.out
#SBATCH --error=logs/xyzr_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (seed | smoke)}
OUT_ROOT=${OUT_ROOT:-results_rate_xyz}
COARSE_ROOT=${COARSE_ROOT:-results_rate_xyz}
SMOKE_ROOT=${SMOKE_ROOT:-${OUT_ROOT}/_smoke_rows}
N_CHUNKS=${N_CHUNKS:-93}              # must match the --array size
SEED=${SEED:-0}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="[xyz rows]"

if [ "$STAGE" = "smoke" ]; then
    echo "$TAG smoke test into ${SMOKE_ROOT}"
    python scripts/xyz_rows_worker.py --smoke --out_root "$SMOKE_ROOT" \
        --coarse_root "$COARSE_ROOT" --seed "$SEED"
    rc=$?
    echo "$TAG smoke test: exit code ${rc}"
    exit "$rc"
fi

echo "$TAG seed, chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/xyz_rows_worker.py --stage seed \
    --out_root "$OUT_ROOT" --coarse_root "$COARSE_ROOT" \
    --task_id "$TASK" --n_chunks "$N_CHUNKS" --seed "$SEED"
echo "$TAG seed chunk ${TASK}: done"

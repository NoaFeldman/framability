#!/bin/bash
# ============================================================
#  SLURM job array: converged cuts of the hard-core Bose-Hubbard rate
#  (hcb_g01) at d_ext 6, 8, 10 across the line Delta^2 + Omega^2/2 = (zJ)^2,
#  scripts/hcb_cuts_worker.py.  198 points on 6 cuts (rows w = 0.7 and the
#  control rows w = 1.6 at d = +-(0.475 .. 1.25), columns d = +-0.5 at
#  w = 0.8 .. 1.65, step 0.025), one point per task.  Starts: the first map
#  $COARSE_ROOT/hcb_g01_s2/ (read only).
#
#    STAGE=seed    d6, d8, d10 per point (budgets 15 + 30 + 60 min)
#    STAGE=smoke   three points with budgets of seconds into $SMOKE_ROOT
#                  (submit with --array=0-0)
#  Refine rounds: scripts/hcb_cuts_ref.slurm.sh.  Submitted by
#  scripts/submit_hcb_cuts.sh (dependency chain, Sheldon gate).
#  Output: $OUT_ROOT/cuts_hcb_g01/pt_<i>_<c>_seed_d<m>.npz
# ============================================================

#SBATCH --job-name=hcbc_seed
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=03:00:00
#SBATCH --array=0-197
#SBATCH --output=logs/hcbc_%x_%A_%a.out
#SBATCH --error=logs/hcbc_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (seed | smoke)}
OUT_ROOT=${OUT_ROOT:-results_rate_hcb}
COARSE_ROOT=${COARSE_ROOT:-results_rate_hcb}
SMOKE_ROOT=${SMOKE_ROOT:-${OUT_ROOT}/_smoke_cuts}
N_CHUNKS=${N_CHUNKS:-198}             # must match the --array size
SEED=${SEED:-0}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="[hcb cuts]"

if [ "$STAGE" = "smoke" ]; then
    echo "$TAG smoke test into ${SMOKE_ROOT}"
    python scripts/hcb_cuts_worker.py --smoke --out_root "$SMOKE_ROOT" \
        --coarse_root "$COARSE_ROOT" --seed "$SEED"
    rc=$?
    echo "$TAG smoke test: exit code ${rc}"
    exit "$rc"
fi

echo "$TAG seed, chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/hcb_cuts_worker.py --stage seed \
    --out_root "$OUT_ROOT" --coarse_root "$COARSE_ROOT" \
    --task_id "$TASK" --n_chunks "$N_CHUNKS" --seed "$SEED"
echo "$TAG seed chunk ${TASK}: done"

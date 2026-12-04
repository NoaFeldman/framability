#!/bin/bash
# ============================================================
#  SLURM job array: framability rates of model17 (arXiv:1606.08863 dissipative
#  Ising model) at d_ext 4, 6, 8, scripts/model17_rate_worker.py.  The 1025
#  points of the full grid (g = gamma/zJ 0..8 step 0.2, d = Delta/zJ 0..1.2
#  step 0.05) are split over N_CHUNKS tasks: task t takes points t, t +
#  N_CHUNKS, ...
#
#    STAGE=seed                      floor, Pauli, stabilizer-3, rescaled Pauli,
#                                    d_ext 4 (DE), 6 and 8 (multistart)
#    STAGE=refine D_EXT=m ROUND=r    one neighbour-transfer + basin-hopping round
#    FRAMES=complex (default) | real track (real: folder $OUT_ROOT/model17_real)
#
#  Driven by scripts/submit_model17_rate.sh; by hand, e.g.
#      STAGE=seed sbatch scripts/model17_rate.slurm.sh
#
#  Output: $OUT_ROOT/model17[_real]/pt_<ix>_<iy>[_refine_d<m>_r<NN>].npz
#  Finished points are skipped, so resubmitting a stage fills holes.
# ============================================================

#SBATCH --job-name=m17_rate
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-199
#SBATCH --output=logs/m17rate_%x_%A_%a.out
#SBATCH --error=logs/m17rate_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (seed | refine)}
OUT_ROOT=${OUT_ROOT:-results_rate_model17}
FRAMES=${FRAMES:-complex}             # complex | real
N_CHUNKS=${N_CHUNKS:-200}             # must match the --array size
ROUND=${ROUND:-1}
D_EXT=${D_EXT:-6}
SEED=${SEED:-0}
# seed stage
DE_POPSIZE4=${DE_POPSIZE4:-24}
DE_MAXITER4=${DE_MAXITER4:-300}
NM_MAXFEV4=${NM_MAXFEV4:-20000}
N_STARTS=${N_STARTS:-3}
N_KICKS=${N_KICKS:-2}
KICK0=${KICK0:-0.05}
BUNDLE_ITERS=${BUNDLE_ITERS:-60}
NM_MAXFEV=${NM_MAXFEV:-400}
MAX_SECONDS6=${MAX_SECONDS6:-1200}
MAX_SECONDS8=${MAX_SECONDS8:-1800}
# refine stage
RADIUS=${RADIUS:-1}
HOPS=${HOPS:-12}
SCALES=${SCALES:-"0.02 0.06 0.15"}
POLISH_ITERS=${POLISH_ITERS:-40}
MAX_SECONDS=${MAX_SECONDS:-900}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="$SLURM_ARRAY_TASK_ID"

echo "[model17 ${FRAMES}] stage ${STAGE} d_ext ${D_EXT} round ${ROUND}, chunk ${TASK}/${N_CHUNKS}: starting"

python scripts/model17_rate_worker.py \
    --stage         "$STAGE" \
    --out_root      "$OUT_ROOT" \
    --frames        "$FRAMES" \
    --task_id       "$TASK" \
    --n_chunks      "$N_CHUNKS" \
    --seed          "$SEED" \
    --de_popsize4   "$DE_POPSIZE4" \
    --de_maxiter4   "$DE_MAXITER4" \
    --nm_maxfev4    "$NM_MAXFEV4" \
    --n_starts      "$N_STARTS" \
    --n_kicks       "$N_KICKS" \
    --kick0         "$KICK0" \
    --bundle_iters  "$BUNDLE_ITERS" \
    --nm_maxfev     "$NM_MAXFEV" \
    --max_seconds6  "$MAX_SECONDS6" \
    --max_seconds8  "$MAX_SECONDS8" \
    --d_ext         "$D_EXT" \
    --round         "$ROUND" \
    --radius        "$RADIUS" \
    --hops          "$HOPS" \
    --scales        $SCALES \
    --polish_iters  "$POLISH_ITERS" \
    --max_seconds   "$MAX_SECONDS"

echo "[model17 ${FRAMES}] stage ${STAGE} d_ext ${D_EXT} round ${ROUND}, chunk ${TASK}: done"

#!/bin/bash
# ============================================================
#  SLURM job-array: cross-evaluation stage of the two-replica rate run
#  (scripts/replica_rate_xeval.py).  Every point tries the best frames of its
#  neighbours, polishes the promising ones and keeps a lower rate; the lemma
#  check (mean in the marginal frame) is recomputed with a status text.
#  Each task takes every N_CHUNKS-th point of the plan and rewrites only its
#  own point files (atomic replace); neighbours' files are only read, so
#  tasks never collide.
#
#  Submitted by scripts/submit_replica_xeval.sh (which sets --array, ROUND,
#  the chain of rounds and the collect job); by hand:
#    mkdir -p logs
#    N_CHUNKS=200 ROUND=1 sbatch --array=0-199 scripts/replica_rate_xeval.slurm.sh
#
#  Knobs (env): the plan knobs of replica_rate.slurm.sh (MODEL, DIMS, STRIDE,
#  LINE_VALS, LINE_FIXED, OUT_DIR: they must be those of the worker run),
#  N_CHUNKS (= array size), ROUND (1), N_NEIGHBOURS (8), N_POLISH (2),
#  MARGIN (0.02), SMOOTH_ITERS (300), BUNDLE_ITERS (40), NO_CERTIFY, FORCE.
#  Expect 1 to 3 min per point.
# ============================================================

#SBATCH --job-name=replica_xeval
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --array=0-199
#SBATCH --output=logs/replica_xeval_%x_%A_%a.out
#SBATCH --error=logs/replica_xeval_%x_%A_%a.err

MODEL=${MODEL:-model10}
DIMS=${DIMS:-1 2}
STRIDE=${STRIDE:-5}
LINE_VALS=${LINE_VALS-3 4 5 6 8 10 12 16 20 24 32 40 64}   # set but empty: no lines
LINE_FIXED=${LINE_FIXED-0.25 1.0}
OUT_DIR=${OUT_DIR:-results_replica}
N_CHUNKS=${N_CHUNKS:-200}          # must match the --array size
ROUND=${ROUND:-1}
N_NEIGHBOURS=${N_NEIGHBOURS:-8}
N_POLISH=${N_POLISH:-2}
MARGIN=${MARGIN:-0.02}
SMOOTH_ITERS=${SMOOTH_ITERS:-300}
BUNDLE_ITERS=${BUNDLE_ITERS:-40}
NO_CERTIFY=${NO_CERTIFY:-}
FORCE=${FORCE:-}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"

echo "[${MODEL} replica xeval] round ${ROUND}, chunk ${SLURM_ARRAY_TASK_ID}/${N_CHUNKS}: starting"

# DIMS, LINE_VALS and LINE_FIXED are word lists: left unquoted on purpose
python scripts/replica_rate_xeval.py \
    --model        "$MODEL" \
    --dims         $DIMS \
    --stride       "$STRIDE" \
    --line_vals    $LINE_VALS \
    --line_fixed   $LINE_FIXED \
    --out_dir      "$OUT_DIR" \
    --task_id      "$SLURM_ARRAY_TASK_ID" \
    --n_chunks     "$N_CHUNKS" \
    --round        "$ROUND" \
    --n_neighbours "$N_NEIGHBOURS" \
    --n_polish     "$N_POLISH" \
    --margin       "$MARGIN" \
    --smooth_iters "$SMOOTH_ITERS" \
    --bundle_iters "$BUNDLE_ITERS" \
    ${NO_CERTIFY:+--no_certify} \
    ${FORCE:+--force}

echo "[${MODEL} replica xeval] round ${ROUND}, chunk ${SLURM_ARRAY_TASK_ID}: done"

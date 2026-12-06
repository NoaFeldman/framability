#!/bin/bash
# ============================================================
#  SLURM job-array: two-replica noise-average framability rate
#  (scripts/replica_rate_worker.py).  Hermitian jump operators are read as
#  classical white noise shared by two copies of the system; a 2-qubit frame
#  S sits on every replica pair, the bond patch is certified with S (x) S.
#  Each task takes every N_CHUNKS-th point of the plan (one file per point,
#  written atomically, named by its parameters), so tasks never collide.
#
#  Submitted by scripts/submit_replica_rate.sh (which sets --array and the
#  dependent collect job); by hand:
#    mkdir -p logs
#    N_CHUNKS=200 sbatch --array=0-199 scripts/replica_rate.slurm.sh
#
#  Output: results_replica/<model>_dim<d>/grid/pt_<ix>_<iy>.npz
#          results_replica/<model>_dim<d>/line_<kind>/v_<p1>_<p2>.npz
#
#  Knobs (env): MODEL (model10), DIMS ("1 2"), STRIDE (5), LINE_VALS
#  ("3 4 5 6 8 10 12 16 20 24 32 40 64"; LINE_VALS="" for no lines),
#  LINE_FIXED ("0.25 1.0": fixed values of the p1 / p2 lines), OUT_DIR
#  (results_replica), N_CHUNKS (= array size),
#  RW_RANDOM (1), RW_MAXFEV (200; 0 disables rotate+weight), N_POLISH (3),
#  SMOOTH_ITERS (300 per smoothing stage), N_KICKS (2 per kick scale),
#  BUNDLE_ITERS (40), M_EXT (unset: m = 16 only), STAB3 (unset; 1 adds the
#  stabilizer-3 rate of the mean), INDEPENDENT (unset; 1 = control run
#  without the collective coupling), NO_CERTIFY, NO_STORED, SEED (0), FORCE.
#  Expect ~5 min per point at the defaults.
# ============================================================

#SBATCH --job-name=replica
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --array=0-199
#SBATCH --output=logs/replica_%x_%A_%a.out
#SBATCH --error=logs/replica_%x_%A_%a.err

MODEL=${MODEL:-model10}
DIMS=${DIMS:-1 2}
STRIDE=${STRIDE:-5}
LINE_VALS=${LINE_VALS-3 4 5 6 8 10 12 16 20 24 32 40 64}   # set but empty: no lines
LINE_FIXED=${LINE_FIXED-0.25 1.0}
OUT_DIR=${OUT_DIR:-results_replica}
N_CHUNKS=${N_CHUNKS:-200}          # must match the --array size
RW_RANDOM=${RW_RANDOM:-1}
RW_MAXFEV=${RW_MAXFEV:-200}
N_POLISH=${N_POLISH:-3}
SMOOTH_ITERS=${SMOOTH_ITERS:-300}
N_KICKS=${N_KICKS:-2}
BUNDLE_ITERS=${BUNDLE_ITERS:-40}
M_EXT=${M_EXT:-}
STAB3=${STAB3:-}
INDEPENDENT=${INDEPENDENT:-}
NO_CERTIFY=${NO_CERTIFY:-}
NO_STORED=${NO_STORED:-}
SEED=${SEED:-0}
FORCE=${FORCE:-}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"

echo "[${MODEL} replica] chunk ${SLURM_ARRAY_TASK_ID}/${N_CHUNKS}: starting"

# DIMS, LINE_VALS and LINE_FIXED are word lists: left unquoted on purpose
python scripts/replica_rate_worker.py \
    --model        "$MODEL" \
    --dims         $DIMS \
    --stride       "$STRIDE" \
    --line_vals    $LINE_VALS \
    --line_fixed   $LINE_FIXED \
    --out_dir      "$OUT_DIR" \
    --task_id      "$SLURM_ARRAY_TASK_ID" \
    --n_chunks     "$N_CHUNKS" \
    --rw_random    "$RW_RANDOM" \
    --rw_maxfev    "$RW_MAXFEV" \
    --n_polish     "$N_POLISH" \
    --smooth_iters "$SMOOTH_ITERS" \
    --n_kicks      "$N_KICKS" \
    --bundle_iters "$BUNDLE_ITERS" \
    --seed         "$SEED" \
    ${M_EXT:+--m_ext "$M_EXT"} \
    ${STAB3:+--stab3} \
    ${INDEPENDENT:+--independent} \
    ${NO_CERTIFY:+--no_certify} \
    ${NO_STORED:+--no_stored} \
    ${FORCE:+--force}

echo "[${MODEL} replica] chunk ${SLURM_ARRAY_TASK_ID}: done"

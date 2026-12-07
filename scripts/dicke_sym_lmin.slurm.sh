#!/bin/bash
# ============================================================
#  SLURM job-array: lower bound for symmetrised (occupation-number) product
#  operator frames on the homogeneous open Dicke model
#  (scripts/dicke_sym_frame_lmin.py).  A combo is (variant, grid point with a
#  positive stored rate); task t takes combos t, t + N_TASKS, ... (one file
#  per combo, written atomically, finished combos skipped), so tasks never
#  collide and a re-submit resumes.
#
#  Submitted by scripts/submit_dicke_sym_lmin.sh (runs the self-test, sets
#  --array to the number of combos, capped at 200, and the dependent collect
#  job); by hand:
#    mkdir -p logs
#    N_TASKS=200 sbatch --array=0-199 scripts/dicke_sym_lmin.slurm.sh
#
#  Input:  results_dicke_disorder/<family>_N<N>_M<M>_w0.00/pt_<ix>_<iy>.npz
#          results_dicke_disorder/<family>_N<N>_M<M>_panels.npz
#  Output: results_dicke_disorder/<family>_N<N>_sym_lmin<tag>/pt_<ix>_<iy>.npz
#          (tag: "" base, "_w0.2", "_rho0")
#
#  Knobs (env): FAMILY (dicke_dec), N_ATOMS (100), M_SPECIES (4), D_EXTS
#  ("8 12"), VARIANTS ("base w0.2 rho0"), CUSTOM (unset; e.g.
#  "w0.1:auto:0.1"), N_ITER (100), N_RAND (6), N_KICKS (4), N_TASKS (= array
#  size), OUT_ROOT (results_dicke_disorder), FORCE.
#  Load (untimed estimate): a few minutes per combo, 2-3 combos per task
#  with the default 480 combos on 200 tasks.
# ============================================================

#SBATCH --job-name=dicke_lmin
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00
#SBATCH --output=logs/dicke_lmin_%A_%a.out
#SBATCH --error=logs/dicke_lmin_%A_%a.err

FAMILY=${FAMILY:-dicke_dec}
N_ATOMS=${N_ATOMS:-100}
M_SPECIES=${M_SPECIES:-4}
D_EXTS=${D_EXTS:-"8 12"}
VARIANTS=${VARIANTS:-"base w0.2 rho0"}
CUSTOM=${CUSTOM:-}
N_ITER=${N_ITER:-100}
N_RAND=${N_RAND:-6}
N_KICKS=${N_KICKS:-4}
N_TASKS=${N_TASKS:-1}              # must match the --array size
OUT_ROOT=${OUT_ROOT:-results_dicke_disorder}
FORCE=${FORCE:-}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "[dicke lmin] task ${SLURM_ARRAY_TASK_ID}/${N_TASKS}: ${FAMILY} N=${N_ATOMS} d_ext=${D_EXTS} variants=${VARIANTS} ${CUSTOM:+custom=${CUSTOM}}"

python scripts/dicke_sym_frame_lmin.py \
    --task_id  "$SLURM_ARRAY_TASK_ID" \
    --n_tasks  "$N_TASKS" \
    --family   "$FAMILY" \
    --N        "$N_ATOMS" \
    --M        "$M_SPECIES" \
    --d_exts   $D_EXTS \
    --variants $VARIANTS \
    --results  "$OUT_ROOT" \
    --n_iter   "$N_ITER" \
    --n_rand   "$N_RAND" \
    --n_kicks  "$N_KICKS" \
    --no_self_test \
    ${CUSTOM:+--custom $CUSTOM} \
    ${FORCE:+--force}

echo "[dicke lmin] task ${SLURM_ARRAY_TASK_ID}: done"

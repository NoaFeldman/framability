#!/bin/bash
# ============================================================
#  Collect of the symmetrised-frame lower-bound run
#  (scripts/dicke_sym_frame_lmin.py --collect).  Submitted by
#  scripts/submit_dicke_sym_lmin.sh after the worker array
#  (--dependency=afterany: missing combos are simply absent and the summary
#  prints how many point files it found; re-run by hand after a resubmit):
#    sbatch scripts/dicke_sym_lmin_collect.slurm.sh
#
#  Knobs (env): FAMILY (dicke_dec), N_ATOMS (100), M_SPECIES (4), D_EXTS
#  ("8 12"), VARIANTS ("base w0.2 rho0"), CUSTOM (unset), OUT_ROOT
#  (results_dicke_disorder).
#
#  Output: results_dicke_disorder/<family>_N<N>_sym_lmin<tag>.npz (one per
#          variant) and the summary in logs/dicke_lmin_collect_<id>.out
# ============================================================

#SBATCH --job-name=dicke_lmin_collect
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=logs/dicke_lmin_collect_%j.out
#SBATCH --error=logs/dicke_lmin_collect_%j.err

FAMILY=${FAMILY:-dicke_dec}
N_ATOMS=${N_ATOMS:-100}
M_SPECIES=${M_SPECIES:-4}
D_EXTS=${D_EXTS:-"8 12"}
VARIANTS=${VARIANTS:-"base w0.2 rho0"}
CUSTOM=${CUSTOM:-}
OUT_ROOT=${OUT_ROOT:-results_dicke_disorder}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"

python scripts/dicke_sym_frame_lmin.py --collect \
    --family   "$FAMILY" \
    --N        "$N_ATOMS" \
    --M        "$M_SPECIES" \
    --d_exts   $D_EXTS \
    --variants $VARIANTS \
    --results  "$OUT_ROOT" \
    ${CUSTOM:+--custom $CUSTOM}

#!/bin/bash
# ============================================================
#  Collect of the smoke array (scripts/dextpkg.py collect --stage smoke),
#  one node.  Fails when a rate disagrees with the independent solver, which
#  keeps the full array from starting.
# ============================================================

#SBATCH --job-name=dextpkg_smokecol
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/dextpkg_smokecol_%j.out
#SBATCH --error=logs/dextpkg_smokecol_%j.err

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/dextpkg.py collect --stage smoke --workers "$SLURM_CPUS_PER_TASK"

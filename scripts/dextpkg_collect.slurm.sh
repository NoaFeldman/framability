#!/bin/bash
# ============================================================
#  Collect of the rate-vs-d_ext package run, one node: refinement along
#  d_ext, independent check, summary and figures in results_dextpkg/full/
#  (scripts/dextpkg.py).  Stops when chains are missing; resubmitting resumes.
# ============================================================

#SBATCH --job-name=dextpkg_collect
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/dextpkg_collect_%j.out
#SBATCH --error=logs/dextpkg_collect_%j.err

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/dextpkg.py collect --stage full --workers "$SLURM_CPUS_PER_TASK"

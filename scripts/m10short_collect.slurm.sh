#!/bin/bash
# ============================================================
#  Single short job: summary of the short-axis check (scripts/m10short.py
#  collect) -> results_m10short/summary.txt.  Fails when points are missing.
# ============================================================

#SBATCH --job-name=m10short_collect
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/m10short_collect_%j.out
#SBATCH --error=logs/m10short_collect_%j.err

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/m10short.py collect

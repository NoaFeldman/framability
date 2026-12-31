#!/bin/bash
# ============================================================
#  Smoke array of the rate-vs-d_ext package run (scripts/dextpkg.py): one
#  point per model, d_ext 4 and 6, both variants, 1 core per task.
#  Submitted by scripts/submit_dextpkg.sh.
# ============================================================

#SBATCH --job-name=dextpkg_smoke
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/dextpkg_smoke_%A_%a.out
#SBATCH --error=logs/dextpkg_smoke_%A_%a.err

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/dextpkg.py run --stage smoke --task_id "$SLURM_ARRAY_TASK_ID"

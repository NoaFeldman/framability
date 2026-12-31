#!/bin/bash
# ============================================================
#  Rate vs d_ext from the framability-rate package (scripts/dextpkg.py),
#  global variant: one independent full search (point, d_ext 4 / 6 / 8 / 12)
#  per task, 1 core.  Finished points are skipped.
#  Submitted by scripts/submit_dextpkg.sh.
# ============================================================

#SBATCH --job-name=dextpkg_global
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --array=0-51
#SBATCH --output=logs/dextpkg_global_%A_%a.out
#SBATCH --error=logs/dextpkg_global_%A_%a.err

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/dextpkg.py run --stage full --variant global --task_id "$SLURM_ARRAY_TASK_ID"

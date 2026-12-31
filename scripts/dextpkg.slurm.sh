#!/bin/bash
# ============================================================
#  Rate vs d_ext from the framability-rate package (scripts/dextpkg.py),
#  default (warm-started) variant:
#  one chain (point; d_ext 4 .. 16) per task, 1 core.
#  A chain took about 9 h in the test of 2026-12-26 (package 9e538f7); every
#  d_ext is saved, so resubmitting the array resumes.
#  Submitted by scripts/submit_dextpkg.sh.
# ============================================================

#SBATCH --job-name=dextpkg_chain
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=60:00:00
#SBATCH --array=0-12
#SBATCH --output=logs/dextpkg_%A_%a.out
#SBATCH --error=logs/dextpkg_%A_%a.err

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/dextpkg.py run --stage full --variant default --task_id "$SLURM_ARRAY_TASK_ID"

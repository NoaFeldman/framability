#!/bin/bash
# ============================================================
#  SLURM job array: stage 1 of the model10 package test
#  (scripts/m10pkg_worker.py, scans in scripts/m10pkg_config.py).
#  All chains / fixed-frame points of the panel, line, d_ext and norm scans
#  are split over the N_TASKS array tasks (balanced on a cost model); every
#  point is written to results_m10pkg/<scan>/ when done, so resubmitting
#  fills holes and resumes interrupted chains.  PLAN_FILE (from
#  scripts/m10pkg_plan.py, set by submit_m10pkg_cross.sh): run only the
#  unfinished jobs, split by measured cost.
#
#      sbatch scripts/m10pkg.slurm.sh
#  (or scripts/submit_m10pkg.sh, which chains the collect job)
# ============================================================

#SBATCH --job-name=m10pkg
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --array=0-199
#SBATCH --output=logs/m10pkg_%A_%a.out
#SBATCH --error=logs/m10pkg_%A_%a.err

N_TASKS=${N_TASKS:-200}               # must match the --array size

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/m10pkg_worker.py --task_id "$SLURM_ARRAY_TASK_ID" --n_tasks "$N_TASKS" \
    ${PLAN_FILE:+--plan_file "$PLAN_FILE"}

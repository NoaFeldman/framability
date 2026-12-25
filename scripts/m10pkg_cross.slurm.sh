#!/bin/bash
# ============================================================
#  SLURM job array: one cross-seeding round of the model10 package test
#  (scripts/m10pkg_cross_worker.py).  ROUND=0 (d_ext 4 from Pauli / weighted
#  Pauli), 1 (d_ext 8 from the smaller frames), 2 (d_ext 12).  Round r needs
#  rounds 0..r-1 finished; scripts/submit_m10pkg_cross.sh chains them.
#  Resubmitting a round fills its holes.  PLAN_FILE (from
#  scripts/m10pkg_plan.py): run only the unfinished jobs, split by cost.
#
#      ROUND=1 sbatch scripts/m10pkg_cross.slurm.sh
# ============================================================

#SBATCH --job-name=m10pkg_cross
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --array=0-199
#SBATCH --output=logs/m10pkg_cross_%A_%a.out
#SBATCH --error=logs/m10pkg_cross_%A_%a.err

N_TASKS=${N_TASKS:-200}               # must match the --array size
: "${ROUND:?set ROUND=0, 1 or 2}"

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/m10pkg_cross_worker.py --round "$ROUND" \
    --task_id "$SLURM_ARRAY_TASK_ID" --n_tasks "$N_TASKS" \
    ${PLAN_FILE:+--plan_file "$PLAN_FILE"} ${MAX_JOBS:+--max_jobs "$MAX_JOBS"}

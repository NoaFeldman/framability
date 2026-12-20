#!/bin/bash
# ============================================================
#  Single small job: plan one pass of the model10 package test
#  (scripts/m10pkg_plan.py) before its array starts, so all array tasks
#  read the same partition of the unfinished work.
#      STAGE=stage1 PLAN_FILE=results_m10pkg/plans/s1.json sbatch scripts/m10pkg_plan.slurm.sh
#      STAGE=cross ROUND=1 PLAN_FILE=... sbatch scripts/m10pkg_plan.slurm.sh
#  (chained by scripts/submit_m10pkg_cross.sh)
# ============================================================

#SBATCH --job-name=m10pkg_plan
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/m10pkg_plan_%j.out
#SBATCH --error=logs/m10pkg_plan_%j.err

: "${STAGE:?set STAGE=stage1 or cross}"
: "${PLAN_FILE:?set PLAN_FILE}"

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/m10pkg_plan.py --stage "$STAGE" ${ROUND:+--round "$ROUND"} \
    --n_tasks "${N_TASKS:-200}" --out "$PLAN_FILE"

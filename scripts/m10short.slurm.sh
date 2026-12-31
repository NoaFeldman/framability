#!/bin/bash
# ============================================================
#  SLURM job array: short-axis check of the model10 zero-rate lines
#  (scripts/m10short.py), 1 core per task.  STAGE=smoke (array 0-2),
#  round1 (0-91, one point per task) or round2 (0-39, neighbours of new
#  zeros; tasks without a point end at once).  Finished points are skipped.
#  Submitted by scripts/submit_m10short.sh.
# ============================================================

#SBATCH --job-name=m10short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --array=0-91
#SBATCH --output=logs/m10short_%A_%a.out
#SBATCH --error=logs/m10short_%A_%a.err

: "${STAGE:?set STAGE=smoke, round1 or round2}"

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

case "$STAGE" in
    smoke)  python scripts/m10short.py smoke --task_id "$SLURM_ARRAY_TASK_ID" ;;
    round1) python scripts/m10short.py run --round 1 --task_id "$SLURM_ARRAY_TASK_ID" --n_tasks 92 ;;
    round2) python scripts/m10short.py run --round 2 --task_id "$SLURM_ARRAY_TASK_ID" --n_tasks 40 ;;
    *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac

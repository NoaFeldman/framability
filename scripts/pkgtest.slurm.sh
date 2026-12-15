#!/bin/bash
# ============================================================
#  SLURM job array: the framability-rate test suite (stage 1).
#  Task i runs the tests results_pkgtest/manifest.json gives it
#  (scripts/pkgtest_split.py) and appends one result line per finished test
#  to results_pkgtest/task_<i>.jsonl.  Resubmitting with the same manifest
#  skips finished tests, so a task killed by the time limit resumes.
#
#      bash scripts/submit_pkgtest.sh          (split + array + collect)
#  The array size is set on the command line by submit_pkgtest.sh
#  (--array=0-<n_tasks-1>); the default below is the 200-task maximum.
# ============================================================

#SBATCH --job-name=pkgtest
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --array=0-199
#SBATCH --output=logs/pkgtest_%A_%a.out
#SBATCH --error=logs/pkgtest_%A_%a.err

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/pkgtest_worker.py --task_id "$SLURM_ARRAY_TASK_ID" ${RERUN:+--rerun}

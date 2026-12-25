#!/bin/bash
# ============================================================
#  Single job, one node (8 cores): stage 2 of the model10 package test
#  (scripts/m10pkg_collect.py).  Loads stage 1 from results_m10pkg/<scan>/,
#  computes anything stage 1 left out, runs REFINE_PASSES neighbour-
#  refinement passes on all cores of the job, saves results_m10pkg/<scan>.json
#  and draws the figures in results_m10pkg/figures/.  Resubmitting resumes
#  (finished refinement points are reloaded).
#
#      sbatch scripts/m10pkg_collect.slurm.sh
#      SCANS="dext norm" sbatch scripts/m10pkg_collect.slurm.sh
# ============================================================

#SBATCH --job-name=m10pkg_collect
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/m10pkg_collect_%j.out
#SBATCH --error=logs/m10pkg_collect_%j.err

SCANS=${SCANS:-"panel line dext norm"}
REFINE_PASSES=${REFINE_PASSES:-3}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/m10pkg_collect.py --scans $SCANS --workers "$SLURM_CPUS_PER_TASK" \
    --refine_passes "$REFINE_PASSES" --progress \
    ${RESULT_DIR:+--result_dir "$RESULT_DIR"} ${REQUIRE_COMPLETE:+--require_complete}

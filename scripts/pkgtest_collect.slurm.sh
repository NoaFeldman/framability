#!/bin/bash
# ============================================================
#  Single job: collect the framability-rate test run (stage 2,
#  scripts/pkgtest_collect.py) -> results_pkgtest/summary.txt,
#  summary.json, durations.json.  Chained by submit_pkgtest.sh with
#  afterany, so it also runs when array tasks were killed (their unfinished
#  tests are listed as "without result").
#
#      sbatch scripts/pkgtest_collect.slurm.sh
# ============================================================

#SBATCH --job-name=pkgtest_collect
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=logs/pkgtest_collect_%j.out
#SBATCH --error=logs/pkgtest_collect_%j.err

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"

python scripts/pkgtest_collect.py

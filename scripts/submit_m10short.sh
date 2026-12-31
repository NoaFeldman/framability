#!/bin/bash
# ============================================================
#  Short-axis check of the model10 zero-rate lines (scripts/m10short.py):
#    smoke (3 tasks) -> round 1 (92 points, only if the smoke succeeds)
#    -> round 2 (neighbours of new zeros) -> summary
#  Needs framability-rate/ at commit e3dab1b or later (the smoke fails
#  otherwise).  Only sbatch calls and bookkeeping (Sheldon gate form).
#
#      bash scripts/submit_m10short.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results_m10short/points

S=$(sbatch --parsable --job-name=m10s_smoke --array=0-2 --export=ALL,STAGE=smoke scripts/m10short.slurm.sh)
R1=$(sbatch --parsable --job-name=m10s_round1 --array=0-91 --dependency="afterok:${S%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=round1 scripts/m10short.slurm.sh)
R2=$(sbatch --parsable --job-name=m10s_round2 --array=0-39 --dependency="afterany:${R1%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=round2 scripts/m10short.slurm.sh)
C=$(sbatch --parsable --job-name=m10s_collect --dependency="afterany:${R2%%;*}" --kill-on-invalid-dep=yes scripts/m10short_collect.slurm.sh)

echo "[m10short] smoke ${S%%;*}, round 1 ${R1%%;*}, round 2 ${R2%%;*}, collect ${C%%;*}"

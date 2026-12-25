#!/bin/bash
# ============================================================
#  model10 package test, part 2 of the remainder:
#    plan -> cross round 2 (d_ext 12, 200 tasks) -> plan of what is left
#    -> second pass (50 tasks; exits at once if nothing is left) -> collect
#  The collect job stops if anything is missing and writes its json files and
#  figures to results_m10pkg/final_<tag>/ (nothing is overwritten).
#  Submit part 1 (scripts/submit_m10pkg_finish.sh) first.
#  Only sbatch calls and bookkeeping (Sheldon gate form).
#
#      RUN_TAG=<tag> bash scripts/submit_m10pkg_round2.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
export PLANS="results_m10pkg/plans"
mkdir -p logs "$PLANS"

export RESULT_DIR="results_m10pkg/final_${RUN_TAG}"

P1=$(sbatch --parsable --job-name=m10f_plan3 --export=ALL,STAGE=cross,ROUND=2,N_TASKS=200,PLAN_FILE=${PLANS}/${RUN_TAG}_r2_p1.json scripts/m10pkg_plan.slurm.sh)
C1=$(sbatch --parsable --job-name=m10f_cross1 --array=0-199 --dependency="afterok:${P1%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=2,PLAN_FILE=${PLANS}/${RUN_TAG}_r2_p1.json scripts/m10pkg_cross.slurm.sh)
P2=$(sbatch --parsable --job-name=m10f_plan4 --dependency="afterany:${C1%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=cross,ROUND=2,N_TASKS=50,PLAN_FILE=${PLANS}/${RUN_TAG}_r2_p2.json scripts/m10pkg_plan.slurm.sh)
C2=$(sbatch --parsable --job-name=m10f_cross2 --array=0-49 --dependency="afterok:${P2%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=2,PLAN_FILE=${PLANS}/${RUN_TAG}_r2_p2.json scripts/m10pkg_cross.slurm.sh)
COL=$(sbatch --parsable --job-name=m10f_collect --dependency="afterany:${C2%%;*}" --kill-on-invalid-dep=yes --export=ALL,REFINE_PASSES=0,REQUIRE_COMPLETE=1 scripts/m10pkg_collect.slurm.sh)

echo "[m10pkg round 2] plan ${P1%%;*}, pass 1 ${C1%%;*}, plan ${P2%%;*}, pass 2 ${C2%%;*}, collect ${COL%%;*}"
echo "[m10pkg round 2] output: ${RESULT_DIR}/figures/"

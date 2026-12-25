#!/bin/bash
# ============================================================
#  model10 package test, part 1 of the remainder:
#    plan -> the last unfinished stage-1 chain (1 task) -> plan of cross
#    round 2 (d_ext 12) -> smoke test: one job of that round
#  Look at run time and memory of the smoke test, then submit part 2
#  (scripts/submit_m10pkg_round2.sh).
#  Only sbatch calls and bookkeeping (Sheldon gate form).
#
#      RUN_TAG=<tag> bash scripts/submit_m10pkg_finish.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
export PLANS="results_m10pkg/plans"
mkdir -p logs "$PLANS"

P1=$(sbatch --parsable --job-name=m10f_plan1 --export=ALL,STAGE=stage1,ROUND=,N_TASKS=1,PLAN_FILE=${PLANS}/${RUN_TAG}_stage1.json scripts/m10pkg_plan.slurm.sh)
A1=$(sbatch --parsable --job-name=m10f_chain --array=0-0 --dependency="afterok:${P1%%;*}" --kill-on-invalid-dep=yes --export=ALL,N_TASKS=1,PLAN_FILE=${PLANS}/${RUN_TAG}_stage1.json scripts/m10pkg.slurm.sh)
P2=$(sbatch --parsable --job-name=m10f_plan2 --dependency="afterok:${A1%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=cross,ROUND=2,N_TASKS=200,PLAN_FILE=${PLANS}/${RUN_TAG}_smoke.json scripts/m10pkg_plan.slurm.sh)
S1=$(sbatch --parsable --job-name=m10f_smoke --array=0-0 --dependency="afterok:${P2%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=2,MAX_JOBS=1,PLAN_FILE=${PLANS}/${RUN_TAG}_smoke.json scripts/m10pkg_cross.slurm.sh)

echo "[m10pkg finish] plan ${P1%%;*}, chain ${A1%%;*}, round 2 plan ${P2%%;*}, smoke ${S1%%;*}"

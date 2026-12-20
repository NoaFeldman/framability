#!/bin/bash
# ============================================================
#  model10 package test: stage 1 (optional), the cross-seeding rounds of the
#  panel and line scans (rounds 0, 1, 2 = d_ext 4, 8, 12), then the collect
#  job for the figures.
#
#      bash scripts/submit_m10pkg_cross.sh
#
#  Every array runs in passes.  A pass is a small planning job
#  (scripts/m10pkg_plan.slurm.sh: lists what is not finished on disk and
#  splits it over the 200 tasks by measured cost) and the array it plans.  A
#  task killed by the 24 h limit loses only its current point; the next pass
#  picks up what is left, spread over all tasks.  An empty plan makes its
#  array exit at once.  Every step waits for the one before with afterany
#  (not afterok), so time-limit kills no longer cancel the rest of the chain.
#
#  Knobs (env):
#    STAGE1=0        1: run stage 1 first (scripts/m10pkg.slurm.sh), e.g.
#                    after scripts/m10pkg_stale.py --delete or a time-out
#    STAGE1_PASSES=2 passes of stage 1
#    CROSS_PASSES=2  passes of every cross round
#    FIRST_ROUND=0   skip finished rounds
#    REFINE_PASSES=0 neighbour-refinement passes of the collect job (0: load
#                    and plot only; refinement on one node is slow)
#    SCANS="panel line"  scans of the collect job (add dext norm to redraw those)
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."               # repo root
mkdir -p logs results_m10pkg/plans
TAG=$(date +%Y%m%d_%H%M%S)
PLANS=results_m10pkg/plans

dep=""
submit_pass () {   # $1 stage (stage1|cross), $2 round (or ""), $3 pass, $4 array script
    local plan="${PLANS}/${TAG}_${1}${2:+_r$2}_p$3.json"
    local pid aid
    pid=$(sbatch --parsable ${dep} \
          --export=ALL,STAGE="$1",ROUND="$2",PLAN_FILE="$plan" scripts/m10pkg_plan.slurm.sh)
    aid=$(sbatch --parsable --dependency=afterok:${pid} \
          --export=ALL,ROUND="$2",PLAN_FILE="$plan" "$4")
    echo "[m10pkg] ${1}${2:+ round $2} pass $3: plan job ${pid}, array job ${aid} (${plan})"
    dep="--dependency=afterany:${aid}"
}

if [ "${STAGE1:-0}" = "1" ]; then
    for p in $(seq 1 "${STAGE1_PASSES:-2}"); do
        submit_pass stage1 "" "$p" scripts/m10pkg.slurm.sh
    done
fi
for r in $(seq "${FIRST_ROUND:-0}" 2); do
    for p in $(seq 1 "${CROSS_PASSES:-2}"); do
        submit_pass cross "$r" "$p" scripts/m10pkg_cross.slurm.sh
    done
done
cid=$(sbatch --parsable ${dep} \
      --export=ALL,REFINE_PASSES="${REFINE_PASSES:-0}",SCANS="${SCANS:-panel line}" \
      scripts/m10pkg_collect.slurm.sh)
echo "[m10pkg] collect job ${cid} (${SCANS:-panel line}) -> results_m10pkg/figures/"

#!/bin/bash
# ============================================================
#  model10 package test: stage 1 (200-task array) then the collect job
#  (refinement + figures), which starts when the array has ended (afterany:
#  points a timed-out task left are computed by the collect job).
#
#      bash scripts/submit_m10pkg.sh
#
#  Knobs (env): REFINE_PASSES (3), SCANS ("panel line dext norm").
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."               # repo root
mkdir -p logs results_m10pkg

jid=$(sbatch --parsable scripts/m10pkg.slurm.sh)
echo "[m10pkg] stage 1: array job ${jid}"
cid=$(sbatch --parsable --dependency=afterany:${jid} \
      --export=ALL,REFINE_PASSES="${REFINE_PASSES:-3}",SCANS="${SCANS:-panel line dext norm}" \
      scripts/m10pkg_collect.slurm.sh)
echo "[m10pkg] stage 2: collect job ${cid} (after ${jid})"

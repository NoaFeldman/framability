#!/bin/bash
# ============================================================
#  model10 package test: cross seeding of the panel and line scans (rounds
#  0, 1, 2 = d_ext 4, 8, 12, each a 200-task array, chained with afterok),
#  then the collect job for the panel and line figures.
#
#      bash scripts/submit_m10pkg_cross.sh
#
#  Knobs (env): STAGE1 (0; 1 first reruns the stage-1 array
#  scripts/m10pkg.slurm.sh, which fills the points missing on disk, e.g.
#  after scripts/m10pkg_stale.py --delete), FIRST_ROUND (0; skip finished
#  rounds), REFINE_PASSES for the collect job (0: load and plot only;
#  neighbour refinement on one node is slow, see the 24 h timeout of the
#  first collect job), SCANS of the collect job ("panel line"; add dext norm
#  after a stage-1 rerun to redraw those figures too).
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."               # repo root
mkdir -p logs results_m10pkg

dep=""
if [ "${STAGE1:-0}" = "1" ]; then
    jid=$(sbatch --parsable scripts/m10pkg.slurm.sh)
    echo "[m10pkg cross] stage 1: array job ${jid}"
    dep="--dependency=afterok:${jid}"
fi
for r in $(seq "${FIRST_ROUND:-0}" 2); do
    jid=$(sbatch --parsable ${dep} --export=ALL,ROUND="$r" scripts/m10pkg_cross.slurm.sh)
    echo "[m10pkg cross] round ${r}: array job ${jid}"
    dep="--dependency=afterok:${jid}"
done
cid=$(sbatch --parsable ${dep} \
      --export=ALL,REFINE_PASSES="${REFINE_PASSES:-0}",SCANS="${SCANS:-panel line}" \
      scripts/m10pkg_collect.slurm.sh)
echo "[m10pkg cross] collect job ${cid} (${SCANS:-panel line})"

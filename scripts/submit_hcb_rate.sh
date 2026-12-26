#!/bin/bash
# ============================================================
#  Hard-core driven-dissipative Bose-Hubbard (hcb_g01): first rate map,
#  d4 + d8, stride 2 (693 points).  One dependency chain, only sbatch calls
#  and bookkeeping (Sheldon gate form):
#    smoke (1 task) -> smoke collect -> cold pass 1 (200) -> cold pass 2 (200,
#    fills holes; finished points exit at once) -> count -> warm attempts 1-3
#    (54 lines each; killed sweeps resume, finished lines exit at once)
#    -> final collect (compares the map with the predicted lines)
#  Everything after the smoke test depends on it with afterok, and
#  --kill-on-invalid-dep=yes removes the chain if it fails.  Progress:
#  $STATE/progress.log.
#
#      RUN_TAG=<tag> bash scripts/submit_hcb_rate.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
export OUT_ROOT="${OUT_ROOT:-results_rate_hcb}"
export MODELS="hcb_g01"
export STRIDE=2
export JP="${JP:-hcb}"
export STATE="${OUT_ROOT}/_state_${JP}_${RUN_TAG}"
export SMOKE_ROOT="${OUT_ROOT}/_smoke_${JP}_${RUN_TAG}"
export TAG="[hcb rate]"
export COLLECT="scripts/hcb_rate_collect.py"
export CARGS="--out_root ${OUT_ROOT} --stride 2"
mkdir -p logs "$STATE"

SM=$(sbatch --parsable --job-name="${JP}_smoke" --array=0-0 --export=ALL,STAGE=smoke,N_CHUNKS=1 scripts/hcb_rate.slurm.sh)
SMC=$(sbatch --parsable --job-name="${JP}_smokecol" --dependency="afterok:${SM%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=smoke_collect scripts/trace_ctl.slurm.sh)
C1=$(sbatch --parsable --job-name="${JP}_cold1" --array=0-199 --dependency="afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=cold,N_CHUNKS=200 scripts/hcb_rate.slurm.sh)
C2=$(sbatch --parsable --job-name="${JP}_cold2" --array=0-199 --dependency="afterany:${C1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=cold,N_CHUNKS=200 scripts/hcb_rate.slurm.sh)
CNT=$(sbatch --parsable --job-name="${JP}_count" --dependency="afterany:${C2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=count scripts/trace_ctl.slurm.sh)
W1=$(sbatch --parsable --job-name="${JP}_warm1a" --array=0-53 --dependency="afterany:${CNT%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=warm,WARM_PASS=1,N_CHUNKS=54 scripts/hcb_rate.slurm.sh)
W2=$(sbatch --parsable --job-name="${JP}_warm1b" --array=0-53 --dependency="afterany:${W1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=warm,WARM_PASS=1,N_CHUNKS=54 scripts/hcb_rate.slurm.sh)
W3=$(sbatch --parsable --job-name="${JP}_warm1c" --array=0-53 --dependency="afterany:${W2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=warm,WARM_PASS=1,N_CHUNKS=54 scripts/hcb_rate.slurm.sh)
COL=$(sbatch --parsable --job-name="${JP}_collect" --dependency="afterany:${W3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=collect scripts/trace_ctl.slurm.sh)

echo "$TAG smoke ${SM%%;*}, smoke collect ${SMC%%;*}, cold ${C1%%;*} and ${C2%%;*}, count ${CNT%%;*}"
echo "$TAG warm ${W1%%;*}, ${W2%%;*} and ${W3%%;*}, collect ${COL%%;*}"
echo "$TAG outputs: ${OUT_ROOT}/hcb_g01_s2_rate_predict.png, ${OUT_ROOT}/hcb_g01_s2_rate_kinks.png"
echo "$TAG progress: ${STATE}/progress.log"

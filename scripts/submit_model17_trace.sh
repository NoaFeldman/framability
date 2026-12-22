#!/bin/bash
# ============================================================
#  model17 fine trace (dissipative Ising, arXiv:1606.08863), segment 1 of the
#  dependency chain: smoke, smoke collect, seed (two passes), count.
#  Rows d = 0.1, 0.25, 0.5, 0.75, 0.9 across the mean-field dome, g = 0 .. 4
#  step 0.125 (165 points), d_ext 8 and 12.  Needs $COARSE_ROOT/model17/.
#
#  Only sbatch calls and bookkeeping (Sheldon gate form: one line per call,
#  literal job scripts, no loops).  Later segments:
#    scripts/submit_model17_trace_rounds.sh  4 refine rounds + gates, after AFTER
#    scripts/submit_model17_trace_collect.sh final collect, after AFTER
#  All segments of one run share RUN_TAG (the state folder of the gates).
#  Everything after the smoke test depends on it with afterok, and
#  --kill-on-invalid-dep=yes removes the chain if it fails.
#
#      RUN_TAG=<tag> bash scripts/submit_model17_trace.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
export OUT_ROOT="${OUT_ROOT:-results_rate_model17}"
export COARSE_ROOT="${COARSE_ROOT:-results_rate_model17}"
export DS="${DS:-0.1 0.25 0.5 0.75 0.9}"
export G_MIN="${G_MIN:-0}"
export G_MAX="${G_MAX:-4}"
export G_STEP="${G_STEP:-0.125}"
export N_CHUNKS=165
export JP="${JP:-m17t}"
export MIN_GAIN="${MIN_GAIN:-1e-3}"
export PATIENCE="${PATIENCE:-2}"
export STATE="${OUT_ROOT}/_state_${JP}_${RUN_TAG}"
export SMOKE_ROOT="${OUT_ROOT}/_smoke_${JP}_${RUN_TAG}"
export TAG="[model17 trace]"
export COLLECT="scripts/model17_trace_collect.py"
export CARGS="--out_root ${OUT_ROOT} --coarse_root ${COARSE_ROOT} --ds ${DS} --g_min ${G_MIN} --g_max ${G_MAX} --g_step ${G_STEP}"
mkdir -p logs "$STATE"

if [ ! -d "${COARSE_ROOT}/model17" ]; then
    echo "$TAG ERROR: ${COARSE_ROOT}/model17/ is missing (coarse frames are the starts)"
    exit 1
fi

SM=$(sbatch --parsable --job-name="${JP}_smoke" --array=0-0 --export=ALL,STAGE=smoke scripts/model17_trace.slurm.sh)
SMC=$(sbatch --parsable --job-name="${JP}_smokecol" --dependency="afterok:${SM%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=smoke_collect scripts/trace_ctl.slurm.sh)
S1=$(sbatch --parsable --job-name="${JP}_seed1" --dependency="afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/model17_trace.slurm.sh)
S2=$(sbatch --parsable --job-name="${JP}_seed2" --dependency="afterany:${S1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/model17_trace.slurm.sh)
CNT=$(sbatch --parsable --job-name="${JP}_count" --dependency="afterany:${S2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=count scripts/trace_ctl.slurm.sh)

echo "$TAG smoke ${SM%%;*}, smoke collect ${SMC%%;*}, seed ${S1%%;*} and ${S2%%;*}, count ${CNT%%;*}"
echo "$TAG next: AFTER=${CNT%%;*} M=8 R1=1 R2=2 R3=3 R4=4 RUN_TAG=${RUN_TAG} bash scripts/submit_model17_trace_rounds.sh"
echo "$TAG progress: ${STATE}/progress.log"

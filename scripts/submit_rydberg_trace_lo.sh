#!/bin/bash
# ============================================================
#  Rydberg-chain trace (V = 3), rows gamma_phi = 0.1, 0.2, 0.3 (99 points,
#  d8 and d12): does the window edge move smoothly from Delta ~ -0.25
#  (gamma_phi = 0) to ~ 0.7 (gamma_phi = 0.4), or jump?  Segment 1 of the
#  dependency chain: smoke, smoke collect, seed (two passes), count.
#  Needs $COARSE_ROOT/ryd_V3_s2/ and $OUT_ROOT/trace_V3/ (read only).
#
#  Only sbatch calls and bookkeeping (Sheldon gate form).  Later segments:
#    scripts/submit_rydberg_trace_lo_rounds.sh  2 cycles (d8, d12) + gates, after AFTER
#    scripts/submit_rydberg_trace_lo_collect.sh final collect, after AFTER
#  All segments of one run share RUN_TAG (the state folder of the gates).
#  Everything after the smoke test depends on it with afterok, and
#  --kill-on-invalid-dep=yes removes the chain if it fails.
#
#      RUN_TAG=<tag> bash scripts/submit_rydberg_trace_lo.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
export OUT_ROOT="${OUT_ROOT:-results_rate_rydberg}"
export COARSE_ROOT="${COARSE_ROOT:-results_rate_rydberg}"
export N_CHUNKS=99
export JP="${JP:-rydlo}"
export MIN_GAIN="${MIN_GAIN:-1e-3}"
export PATIENCE="${PATIENCE:-2}"
export STATE="${OUT_ROOT}/_state_${JP}_${RUN_TAG}"
export SMOKE_ROOT="${OUT_ROOT}/_smoke_${JP}_${RUN_TAG}"
export TAG="[rydberg trace lo]"
export COLLECT="scripts/rydberg_trace_collect.py"
export CARGS="--out_root ${OUT_ROOT} --coarse_root ${COARSE_ROOT} --V 3 --gammas 0.1 0.2 0.3 --d_min=-1 --d_step 0.125 --tag _lo"
mkdir -p logs "$STATE"

if [ ! -d "${OUT_ROOT}/trace_V3" ]; then
    echo "$TAG ERROR: ${OUT_ROOT}/trace_V3/ is missing (its frames are starts)"
    exit 1
fi
if [ ! -d "${COARSE_ROOT}/ryd_V3_s2" ]; then
    echo "$TAG ERROR: ${COARSE_ROOT}/ryd_V3_s2/ is missing (coarse frames are starts)"
    exit 1
fi

SM=$(sbatch --parsable --job-name="${JP}_smoke" --array=0-0 --export=ALL,STAGE=smoke scripts/rydberg_trace_lo.slurm.sh)
SMC=$(sbatch --parsable --job-name="${JP}_smokecol" --dependency="afterok:${SM%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=smoke_collect scripts/trace_ctl.slurm.sh)
S1=$(sbatch --parsable --job-name="${JP}_seed1" --dependency="afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/rydberg_trace_lo.slurm.sh)
S2=$(sbatch --parsable --job-name="${JP}_seed2" --dependency="afterany:${S1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/rydberg_trace_lo.slurm.sh)
CNT=$(sbatch --parsable --job-name="${JP}_count" --dependency="afterany:${S2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=count scripts/trace_ctl.slurm.sh)

echo "$TAG smoke ${SM%%;*}, smoke collect ${SMC%%;*}, seed ${S1%%;*} and ${S2%%;*}, count ${CNT%%;*}"
echo "$TAG next: AFTER=${CNT%%;*} R1=1 R2=2 RUN_TAG=${RUN_TAG} bash scripts/submit_rydberg_trace_lo_rounds.sh"
echo "$TAG progress: ${STATE}/progress.log"

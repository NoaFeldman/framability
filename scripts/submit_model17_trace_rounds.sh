#!/bin/bash
# ============================================================
#  model17 fine trace: one segment of 4 refine rounds at d_ext M (rounds R1..R4),
#  each followed by a gate job (scripts/trace_ctl.slurm.sh) that writes
#  $STATE/stop_d<M> after PATIENCE quiet rounds; later rounds then exit at once.
#  The first round waits for job AFTER (the count job of segment 1, or the
#  last gate of the previous segment), which must still be known to Slurm.
#
#  Only sbatch calls and bookkeeping (Sheldon gate form).
#
#      AFTER=<jobid> M=8 R1=1 R2=2 R3=3 R4=4 RUN_TAG=<tag> bash scripts/submit_model17_trace_rounds.sh
#  Planned: d8 rounds 1-4, d8 5-8, d12 1-4, d12 5-8, then
#  scripts/submit_model17_trace_collect.sh.
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
AFTER="${AFTER:?set AFTER (job id to wait for)}"
M="${M:?set M (8 or 12)}"
R1="${R1:?set R1}"
R2="${R2:?set R2}"
R3="${R3:?set R3}"
R4="${R4:?set R4}"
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
export TAG="[model17 trace]"
export COLLECT="scripts/model17_trace_collect.py"
export CARGS="--out_root ${OUT_ROOT} --coarse_root ${COARSE_ROOT} --ds ${DS} --g_min ${G_MIN} --g_max ${G_MAX} --g_step ${G_STEP}"
mkdir -p logs "$STATE"

A1=$(sbatch --parsable --job-name="${JP}_ref${M}_r${R1}" --dependency="afterok:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=${M},ROUND=${R1} scripts/model17_trace_ref.slurm.sh)
G1=$(sbatch --parsable --job-name="${JP}_gate${M}_r${R1}" --dependency="afterany:${A1%%;*},afterok:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=${M},ROUND=${R1} scripts/trace_ctl.slurm.sh)
A2=$(sbatch --parsable --job-name="${JP}_ref${M}_r${R2}" --dependency="afterok:${G1%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=${M},ROUND=${R2} scripts/model17_trace_ref.slurm.sh)
G2=$(sbatch --parsable --job-name="${JP}_gate${M}_r${R2}" --dependency="afterany:${A2%%;*},afterok:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=${M},ROUND=${R2} scripts/trace_ctl.slurm.sh)
A3=$(sbatch --parsable --job-name="${JP}_ref${M}_r${R3}" --dependency="afterok:${G2%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=${M},ROUND=${R3} scripts/model17_trace_ref.slurm.sh)
G3=$(sbatch --parsable --job-name="${JP}_gate${M}_r${R3}" --dependency="afterany:${A3%%;*},afterok:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=${M},ROUND=${R3} scripts/trace_ctl.slurm.sh)
A4=$(sbatch --parsable --job-name="${JP}_ref${M}_r${R4}" --dependency="afterok:${G3%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=${M},ROUND=${R4} scripts/model17_trace_ref.slurm.sh)
G4=$(sbatch --parsable --job-name="${JP}_gate${M}_r${R4}" --dependency="afterany:${A4%%;*},afterok:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=${M},ROUND=${R4} scripts/trace_ctl.slurm.sh)

echo "$TAG d${M} rounds ${R1}-${R4}: arrays ${A1%%;*} ${A2%%;*} ${A3%%;*} ${A4%%;*}, gates ${G1%%;*} ${G2%%;*} ${G3%%;*} ${G4%%;*}"
echo "$TAG next segment: AFTER=${G4%%;*}"

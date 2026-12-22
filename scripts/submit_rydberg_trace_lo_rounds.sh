#!/bin/bash
# ============================================================
#  Rydberg-chain trace rows gamma_phi = 0.1, 0.2, 0.3: one segment of two
#  refine cycles, d8 round R1, d12 round R1, d8 round R2, d12 round R2, each
#  followed by a gate job (scripts/trace_ctl.slurm.sh) that writes
#  $STATE/stop_d<m> after PATIENCE quiet rounds; later rounds of that d_ext
#  then exit at once.  The first round waits for job AFTER (the count job of
#  segment 1, or the last gate of the previous segment), which must still be
#  known to Slurm.
#
#  Only sbatch calls and bookkeeping (Sheldon gate form).
#
#      AFTER=<jobid> R1=1 R2=2 RUN_TAG=<tag> bash scripts/submit_rydberg_trace_lo_rounds.sh
#  Planned: rounds 1-2, 3-4, 5-6, then scripts/submit_rydberg_trace_lo_collect.sh.
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
AFTER="${AFTER:?set AFTER (job id to wait for)}"
R1="${R1:?set R1}"
R2="${R2:?set R2}"
export OUT_ROOT="${OUT_ROOT:-results_rate_rydberg}"
export COARSE_ROOT="${COARSE_ROOT:-results_rate_rydberg}"
export N_CHUNKS=99
export JP="${JP:-rydlo}"
export MIN_GAIN="${MIN_GAIN:-1e-3}"
export PATIENCE="${PATIENCE:-2}"
export STATE="${OUT_ROOT}/_state_${JP}_${RUN_TAG}"
export TAG="[rydberg trace lo]"
export COLLECT="scripts/rydberg_trace_collect.py"
export CARGS="--out_root ${OUT_ROOT} --coarse_root ${COARSE_ROOT} --V 3 --gammas 0.1 0.2 0.3 --d_min=-1 --d_step 0.125 --tag _lo"
mkdir -p logs "$STATE"

A1=$(sbatch --parsable --job-name="${JP}_ref8_r${R1}" --dependency="afterok:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=8,ROUND=${R1} scripts/rydberg_trace_lo_ref.slurm.sh)
G1=$(sbatch --parsable --job-name="${JP}_gate8_r${R1}" --dependency="afterany:${A1%%;*},afterok:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=${R1} scripts/trace_ctl.slurm.sh)
A2=$(sbatch --parsable --job-name="${JP}_ref12_r${R1}" --dependency="afterok:${G1%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=12,ROUND=${R1} scripts/rydberg_trace_lo_ref.slurm.sh)
G2=$(sbatch --parsable --job-name="${JP}_gate12_r${R1}" --dependency="afterany:${A2%%;*},afterok:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=${R1} scripts/trace_ctl.slurm.sh)
A3=$(sbatch --parsable --job-name="${JP}_ref8_r${R2}" --dependency="afterok:${G2%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=8,ROUND=${R2} scripts/rydberg_trace_lo_ref.slurm.sh)
G3=$(sbatch --parsable --job-name="${JP}_gate8_r${R2}" --dependency="afterany:${A3%%;*},afterok:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=${R2} scripts/trace_ctl.slurm.sh)
A4=$(sbatch --parsable --job-name="${JP}_ref12_r${R2}" --dependency="afterok:${G3%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=12,ROUND=${R2} scripts/rydberg_trace_lo_ref.slurm.sh)
G4=$(sbatch --parsable --job-name="${JP}_gate12_r${R2}" --dependency="afterany:${A4%%;*},afterok:${AFTER}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=${R2} scripts/trace_ctl.slurm.sh)

echo "$TAG rounds ${R1}-${R2}: arrays ${A1%%;*} ${A2%%;*} ${A3%%;*} ${A4%%;*}, gates ${G1%%;*} ${G2%%;*} ${G3%%;*} ${G4%%;*}"
echo "$TAG next segment: AFTER=${G4%%;*}"

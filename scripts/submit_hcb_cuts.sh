#!/bin/bash
# ============================================================
#  Converged cuts of the hard-core Bose-Hubbard rate (hcb_g01) at d_ext 6, 8,
#  10: is there a kink on the line Delta^2 + Omega^2/2 = (zJ)^2, at the same
#  place at two or more frame sizes, on either sign of Delta?  198 points on 6
#  cuts (rows w = 0.7, control rows w = 1.6, columns d = +-0.5), one per task.
#  Needs the first map $COARSE_ROOT/hcb_g01_s2/ (read only, starts).
#
#  One dependency chain, only sbatch calls and bookkeeping (Sheldon gate form):
#    smoke -> smoke collect -> seed pass 1 -> seed pass 2 (fills holes) -> count
#    -> 6 refine rounds (d6, d8, d10 in one task), each followed by one gate
#    per frame size -> final collect
#  A gate job writes $STATE/stop_d<m> after PATIENCE quiet rounds (largest drop
#  <= MIN_GAIN); later rounds then skip that frame size.  Everything depends on
#  the smoke test with afterok, and --kill-on-invalid-dep=yes removes the chain
#  if it fails.
#
#      RUN_TAG=<tag> bash scripts/submit_hcb_cuts.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
export OUT_ROOT="${OUT_ROOT:-results_rate_hcb}"
export COARSE_ROOT="${COARSE_ROOT:-results_rate_hcb}"
export N_CHUNKS=198
export JP="${JP:-hcbc}"
export MIN_GAIN="${MIN_GAIN:-1e-3}"
export PATIENCE="${PATIENCE:-2}"
export STATE="${OUT_ROOT}/_state_${JP}_${RUN_TAG}"
export SMOKE_ROOT="${OUT_ROOT}/_smoke_${JP}_${RUN_TAG}"
export TAG="[hcb cuts]"
export COLLECT="scripts/hcb_cuts_collect.py"
export CARGS="--out_root ${OUT_ROOT} --coarse_root ${COARSE_ROOT}"
mkdir -p logs "$STATE"

if [ ! -d "${COARSE_ROOT}/hcb_g01_s2" ]; then
    echo "$TAG ERROR: ${COARSE_ROOT}/hcb_g01_s2/ is missing (frames of the first map are starts)"
    exit 1
fi

SM=$(sbatch --parsable --job-name="${JP}_smoke" --array=0-0 --export=ALL,STAGE=smoke scripts/hcb_cuts.slurm.sh)
SMC=$(sbatch --parsable --job-name="${JP}_smokecol" --dependency="afterok:${SM%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=smoke_collect scripts/trace_ctl.slurm.sh)
S1=$(sbatch --parsable --job-name="${JP}_seed1" --dependency="afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/hcb_cuts.slurm.sh)
S2=$(sbatch --parsable --job-name="${JP}_seed2" --dependency="afterany:${S1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/hcb_cuts.slurm.sh)
CNT=$(sbatch --parsable --job-name="${JP}_count" --dependency="afterany:${S2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=count scripts/trace_ctl.slurm.sh)

A1=$(sbatch --parsable --job-name="${JP}_ref_r1" --dependency="afterok:${CNT%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=1 scripts/hcb_cuts_ref.slurm.sh)
P1=$(sbatch --parsable --job-name="${JP}_gate6_r1" --dependency="afterany:${A1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=6,ROUND=1 scripts/trace_ctl.slurm.sh)
Q1=$(sbatch --parsable --job-name="${JP}_gate8_r1" --dependency="afterany:${A1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=1 scripts/trace_ctl.slurm.sh)
R1=$(sbatch --parsable --job-name="${JP}_gate10_r1" --dependency="afterany:${A1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=10,ROUND=1 scripts/trace_ctl.slurm.sh)
A2=$(sbatch --parsable --job-name="${JP}_ref_r2" --dependency="afterok:${P1%%;*}:${Q1%%;*}:${R1%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=2 scripts/hcb_cuts_ref.slurm.sh)
P2=$(sbatch --parsable --job-name="${JP}_gate6_r2" --dependency="afterany:${A2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=6,ROUND=2 scripts/trace_ctl.slurm.sh)
Q2=$(sbatch --parsable --job-name="${JP}_gate8_r2" --dependency="afterany:${A2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=2 scripts/trace_ctl.slurm.sh)
R2=$(sbatch --parsable --job-name="${JP}_gate10_r2" --dependency="afterany:${A2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=10,ROUND=2 scripts/trace_ctl.slurm.sh)
A3=$(sbatch --parsable --job-name="${JP}_ref_r3" --dependency="afterok:${P2%%;*}:${Q2%%;*}:${R2%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=3 scripts/hcb_cuts_ref.slurm.sh)
P3=$(sbatch --parsable --job-name="${JP}_gate6_r3" --dependency="afterany:${A3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=6,ROUND=3 scripts/trace_ctl.slurm.sh)
Q3=$(sbatch --parsable --job-name="${JP}_gate8_r3" --dependency="afterany:${A3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=3 scripts/trace_ctl.slurm.sh)
R3=$(sbatch --parsable --job-name="${JP}_gate10_r3" --dependency="afterany:${A3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=10,ROUND=3 scripts/trace_ctl.slurm.sh)
A4=$(sbatch --parsable --job-name="${JP}_ref_r4" --dependency="afterok:${P3%%;*}:${Q3%%;*}:${R3%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=4 scripts/hcb_cuts_ref.slurm.sh)
P4=$(sbatch --parsable --job-name="${JP}_gate6_r4" --dependency="afterany:${A4%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=6,ROUND=4 scripts/trace_ctl.slurm.sh)
Q4=$(sbatch --parsable --job-name="${JP}_gate8_r4" --dependency="afterany:${A4%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=4 scripts/trace_ctl.slurm.sh)
R4=$(sbatch --parsable --job-name="${JP}_gate10_r4" --dependency="afterany:${A4%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=10,ROUND=4 scripts/trace_ctl.slurm.sh)
A5=$(sbatch --parsable --job-name="${JP}_ref_r5" --dependency="afterok:${P4%%;*}:${Q4%%;*}:${R4%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=5 scripts/hcb_cuts_ref.slurm.sh)
P5=$(sbatch --parsable --job-name="${JP}_gate6_r5" --dependency="afterany:${A5%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=6,ROUND=5 scripts/trace_ctl.slurm.sh)
Q5=$(sbatch --parsable --job-name="${JP}_gate8_r5" --dependency="afterany:${A5%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=5 scripts/trace_ctl.slurm.sh)
R5=$(sbatch --parsable --job-name="${JP}_gate10_r5" --dependency="afterany:${A5%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=10,ROUND=5 scripts/trace_ctl.slurm.sh)
A6=$(sbatch --parsable --job-name="${JP}_ref_r6" --dependency="afterok:${P5%%;*}:${Q5%%;*}:${R5%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=6 scripts/hcb_cuts_ref.slurm.sh)
P6=$(sbatch --parsable --job-name="${JP}_gate6_r6" --dependency="afterany:${A6%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=6,ROUND=6 scripts/trace_ctl.slurm.sh)
Q6=$(sbatch --parsable --job-name="${JP}_gate8_r6" --dependency="afterany:${A6%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=6 scripts/trace_ctl.slurm.sh)
R6=$(sbatch --parsable --job-name="${JP}_gate10_r6" --dependency="afterany:${A6%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=10,ROUND=6 scripts/trace_ctl.slurm.sh)
COL=$(sbatch --parsable --job-name="${JP}_collect" --dependency="afterany:${P6%%;*}:${Q6%%;*}:${R6%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=collect scripts/trace_ctl.slurm.sh)

echo "$TAG smoke ${SM%%;*}, smoke collect ${SMC%%;*}, seed ${S1%%;*} and ${S2%%;*}, count ${CNT%%;*}"
echo "$TAG rounds: arrays ${A1%%;*} ${A2%%;*} ${A3%%;*} ${A4%%;*} ${A5%%;*} ${A6%%;*}"
echo "$TAG last gates ${P6%%;*} ${Q6%%;*} ${R6%%;*}, collect ${COL%%;*}"
echo "$TAG outputs: ${OUT_ROOT}/hcb_cuts_hcb_g01{.npz,.png}, progress: ${STATE}/progress.log"

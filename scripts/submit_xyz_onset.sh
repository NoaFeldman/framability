#!/bin/bash
# ============================================================
#  Onset run of the dissipative XYZ rate (xyz_g1): does the onset of the
#  optimised-frame gain over rescaled Pauli follow the mean-field FM boundary
#  Jx_c = 1 - (g/4)^2 / (Jy - 1), or sit at a Jy-independent Jx?  d8 on rows
#  Jy = 1.125, 1.25, 1.375, 1.5, 1.75, 2, 2.5, 3, Jx 0.4 .. 1.15 step 0.025
#  (248 points, 124 tasks of 2), d12 on rows Jy = 1.25, 1.5, 2.5 for
#  Jx 0.65 .. 1.05 (51 points, filter test 1).  Needs the coarse map $COARSE_ROOT/xyz_g1_s2/
#  and the rows run $OUT_ROOT/rows_xyz_g1/ (read only, starts).
#
#  One dependency chain, only sbatch calls and bookkeeping (Sheldon gate form):
#    smoke -> smoke collect -> seed pass 1 -> seed pass 2 (fills holes) -> count
#    -> 6 d8 rounds, each followed by a gate                 \
#    -> (after count, in parallel) d12 seed x2 -> 3 d12 rounds + gates -> final collect
#  A gate job writes $STATE/stop_d8 after PATIENCE quiet rounds (largest drop
#  <= MIN_GAIN), later rounds then exit at once.  Everything depends on the
#  smoke test with afterok, and --kill-on-invalid-dep=yes removes the chain if
#  it fails.
#
#      RUN_TAG=<tag> bash scripts/submit_xyz_onset.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
export OUT_ROOT="${OUT_ROOT:-results_rate_xyz}"
export COARSE_ROOT="${COARSE_ROOT:-results_rate_xyz}"
export N_CHUNKS=124
export N12=51
export JP="${JP:-xyzo}"
export MIN_GAIN="${MIN_GAIN:-1e-3}"
export PATIENCE="${PATIENCE:-2}"
export STATE="${OUT_ROOT}/_state_${JP}_${RUN_TAG}"
export SMOKE_ROOT="${OUT_ROOT}/_smoke_${JP}_${RUN_TAG}"
export TAG="[xyz onset]"
export COLLECT="scripts/xyz_onset_collect.py"
export CARGS="--preset onset --out_root ${OUT_ROOT} --coarse_root ${COARSE_ROOT}"
mkdir -p logs "$STATE"

if [ ! -d "${COARSE_ROOT}/xyz_g1_s2" ]; then
    echo "$TAG ERROR: ${COARSE_ROOT}/xyz_g1_s2/ is missing (coarse frames are starts)"
    exit 1
fi
if [ ! -d "${OUT_ROOT}/rows_xyz_g1" ]; then
    echo "$TAG ERROR: ${OUT_ROOT}/rows_xyz_g1/ is missing (rows-run frames are starts)"
    exit 1
fi

SM=$(sbatch --parsable --job-name="${JP}_smoke" --array=0-0 --export=ALL,STAGE=smoke scripts/xyz_onset.slurm.sh)
SMC=$(sbatch --parsable --job-name="${JP}_smokecol" --dependency="afterok:${SM%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=smoke_collect scripts/trace_ctl.slurm.sh)
S1=$(sbatch --parsable --job-name="${JP}_seed1" --dependency="afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/xyz_onset.slurm.sh)
S2=$(sbatch --parsable --job-name="${JP}_seed2" --dependency="afterany:${S1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/xyz_onset.slurm.sh)
CNT=$(sbatch --parsable --job-name="${JP}_count" --dependency="afterany:${S2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=count scripts/trace_ctl.slurm.sh)

A1=$(sbatch --parsable --job-name="${JP}_ref8_r1" --dependency="afterok:${CNT%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=1 scripts/xyz_onset_ref.slurm.sh)
G1=$(sbatch --parsable --job-name="${JP}_gate8_r1" --dependency="afterany:${A1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=1 scripts/trace_ctl.slurm.sh)
A2=$(sbatch --parsable --job-name="${JP}_ref8_r2" --dependency="afterok:${G1%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=2 scripts/xyz_onset_ref.slurm.sh)
G2=$(sbatch --parsable --job-name="${JP}_gate8_r2" --dependency="afterany:${A2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=2 scripts/trace_ctl.slurm.sh)
A3=$(sbatch --parsable --job-name="${JP}_ref8_r3" --dependency="afterok:${G2%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=3 scripts/xyz_onset_ref.slurm.sh)
G3=$(sbatch --parsable --job-name="${JP}_gate8_r3" --dependency="afterany:${A3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=3 scripts/trace_ctl.slurm.sh)
A4=$(sbatch --parsable --job-name="${JP}_ref8_r4" --dependency="afterok:${G3%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=4 scripts/xyz_onset_ref.slurm.sh)
G4=$(sbatch --parsable --job-name="${JP}_gate8_r4" --dependency="afterany:${A4%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=4 scripts/trace_ctl.slurm.sh)
A5=$(sbatch --parsable --job-name="${JP}_ref8_r5" --dependency="afterok:${G4%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=5 scripts/xyz_onset_ref.slurm.sh)
G5=$(sbatch --parsable --job-name="${JP}_gate8_r5" --dependency="afterany:${A5%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=5 scripts/trace_ctl.slurm.sh)
A6=$(sbatch --parsable --job-name="${JP}_ref8_r6" --dependency="afterok:${G5%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=6 scripts/xyz_onset_ref.slurm.sh)
G6=$(sbatch --parsable --job-name="${JP}_gate8_r6" --dependency="afterany:${A6%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=6 scripts/trace_ctl.slurm.sh)
B1=$(sbatch --parsable --job-name="${JP}_seed12a" --dependency="afterok:${CNT%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed12 scripts/xyz_onset12.slurm.sh)
B2=$(sbatch --parsable --job-name="${JP}_seed12b" --dependency="afterany:${B1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed12 scripts/xyz_onset12.slurm.sh)
C1=$(sbatch --parsable --job-name="${JP}_ref12_r1" --dependency="afterany:${B2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=refine,ROUND=1 scripts/xyz_onset12.slurm.sh)
H1=$(sbatch --parsable --job-name="${JP}_gate12_r1" --dependency="afterany:${C1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=1 scripts/trace_ctl.slurm.sh)
C2=$(sbatch --parsable --job-name="${JP}_ref12_r2" --dependency="afterok:${H1%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=refine,ROUND=2 scripts/xyz_onset12.slurm.sh)
H2=$(sbatch --parsable --job-name="${JP}_gate12_r2" --dependency="afterany:${C2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=2 scripts/trace_ctl.slurm.sh)
C3=$(sbatch --parsable --job-name="${JP}_ref12_r3" --dependency="afterok:${H2%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=refine,ROUND=3 scripts/xyz_onset12.slurm.sh)
H3=$(sbatch --parsable --job-name="${JP}_gate12_r3" --dependency="afterany:${C3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=3 scripts/trace_ctl.slurm.sh)
COL=$(sbatch --parsable --job-name="${JP}_collect" --dependency="afterany:${G6%%;*}:${H3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=collect scripts/trace_ctl.slurm.sh)

echo "$TAG smoke ${SM%%;*}, smoke collect ${SMC%%;*}, seed ${S1%%;*} and ${S2%%;*}, count ${CNT%%;*}"
echo "$TAG rounds: arrays ${A1%%;*} ${A2%%;*} ${A3%%;*} ${A4%%;*} ${A5%%;*} ${A6%%;*}"
echo "$TAG d12: seed ${B1%%;*} and ${B2%%;*}, rounds ${C1%%;*} ${C2%%;*} ${C3%%;*}, gates ${H1%%;*} ${H2%%;*} ${H3%%;*}"
echo "$TAG gates ${G1%%;*} ${G2%%;*} ${G3%%;*} ${G4%%;*} ${G5%%;*} ${G6%%;*}, collect ${COL%%;*}"
echo "$TAG outputs: ${OUT_ROOT}/xyz_onset_xyz_g1{.npz,.png}, progress: ${STATE}/progress.log"

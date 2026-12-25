#!/bin/bash
# ============================================================
#  d12 check of the dissipative XYZ rate (xyz_g1): fine Jx rows Jy = 0.5,
#  1.5, 2.0 (93 points), d8 + d12.  Does the gain over rescaled Pauli in the
#  quadrant Jx, Jy > Jz survive at d12 with its onset on Jx = Jz, and is there
#  a kink at the mean-field FM boundary (row Jy = 0.5, Jx = 1.125)?
#  Needs the coarse map $COARSE_ROOT/xyz_g1_s2/ (read only).
#
#  One dependency chain, only sbatch calls and bookkeeping (Sheldon gate form):
#    smoke -> smoke collect -> seed pass 1 -> seed pass 2 (fills holes) -> count
#    -> 4 cycles of (d8 round, gate, d12 round, gate) -> final collect
#  A gate job writes $STATE/stop_d<m> after PATIENCE quiet rounds (largest drop
#  <= MIN_GAIN); later rounds of that d_ext then exit at once.  Everything
#  depends on the smoke test with afterok, and --kill-on-invalid-dep=yes
#  removes the chain if it fails.
#
#      RUN_TAG=<tag> bash scripts/submit_xyz_rows.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
export OUT_ROOT="${OUT_ROOT:-results_rate_xyz}"
export COARSE_ROOT="${COARSE_ROOT:-results_rate_xyz}"
export N_CHUNKS=93
export JP="${JP:-xyzr}"
export MIN_GAIN="${MIN_GAIN:-1e-3}"
export PATIENCE="${PATIENCE:-2}"
export STATE="${OUT_ROOT}/_state_${JP}_${RUN_TAG}"
export SMOKE_ROOT="${OUT_ROOT}/_smoke_${JP}_${RUN_TAG}"
export TAG="[xyz rows]"
export COLLECT="scripts/xyz_rows_collect.py"
export CARGS="--out_root ${OUT_ROOT} --coarse_root ${COARSE_ROOT}"
mkdir -p logs "$STATE"

if [ ! -d "${COARSE_ROOT}/xyz_g1_s2" ]; then
    echo "$TAG ERROR: ${COARSE_ROOT}/xyz_g1_s2/ is missing (coarse frames are starts)"
    exit 1
fi

SM=$(sbatch --parsable --job-name="${JP}_smoke" --array=0-0 --export=ALL,STAGE=smoke scripts/xyz_rows.slurm.sh)
SMC=$(sbatch --parsable --job-name="${JP}_smokecol" --dependency="afterok:${SM%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=smoke_collect scripts/trace_ctl.slurm.sh)
S1=$(sbatch --parsable --job-name="${JP}_seed1" --dependency="afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/xyz_rows.slurm.sh)
S2=$(sbatch --parsable --job-name="${JP}_seed2" --dependency="afterany:${S1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/xyz_rows.slurm.sh)
CNT=$(sbatch --parsable --job-name="${JP}_count" --dependency="afterany:${S2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=count scripts/trace_ctl.slurm.sh)

A1=$(sbatch --parsable --job-name="${JP}_ref8_r1" --dependency="afterok:${CNT%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=8,ROUND=1 scripts/xyz_rows_ref.slurm.sh)
G1=$(sbatch --parsable --job-name="${JP}_gate8_r1" --dependency="afterany:${A1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=1 scripts/trace_ctl.slurm.sh)
A2=$(sbatch --parsable --job-name="${JP}_ref12_r1" --dependency="afterok:${G1%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=12,ROUND=1 scripts/xyz_rows_ref.slurm.sh)
G2=$(sbatch --parsable --job-name="${JP}_gate12_r1" --dependency="afterany:${A2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=1 scripts/trace_ctl.slurm.sh)
A3=$(sbatch --parsable --job-name="${JP}_ref8_r2" --dependency="afterok:${G2%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=8,ROUND=2 scripts/xyz_rows_ref.slurm.sh)
G3=$(sbatch --parsable --job-name="${JP}_gate8_r2" --dependency="afterany:${A3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=2 scripts/trace_ctl.slurm.sh)
A4=$(sbatch --parsable --job-name="${JP}_ref12_r2" --dependency="afterok:${G3%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=12,ROUND=2 scripts/xyz_rows_ref.slurm.sh)
G4=$(sbatch --parsable --job-name="${JP}_gate12_r2" --dependency="afterany:${A4%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=2 scripts/trace_ctl.slurm.sh)
A5=$(sbatch --parsable --job-name="${JP}_ref8_r3" --dependency="afterok:${G4%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=8,ROUND=3 scripts/xyz_rows_ref.slurm.sh)
G5=$(sbatch --parsable --job-name="${JP}_gate8_r3" --dependency="afterany:${A5%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=3 scripts/trace_ctl.slurm.sh)
A6=$(sbatch --parsable --job-name="${JP}_ref12_r3" --dependency="afterok:${G5%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=12,ROUND=3 scripts/xyz_rows_ref.slurm.sh)
G6=$(sbatch --parsable --job-name="${JP}_gate12_r3" --dependency="afterany:${A6%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=3 scripts/trace_ctl.slurm.sh)
A7=$(sbatch --parsable --job-name="${JP}_ref8_r4" --dependency="afterok:${G6%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=8,ROUND=4 scripts/xyz_rows_ref.slurm.sh)
G7=$(sbatch --parsable --job-name="${JP}_gate8_r4" --dependency="afterany:${A7%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=4 scripts/trace_ctl.slurm.sh)
A8=$(sbatch --parsable --job-name="${JP}_ref12_r4" --dependency="afterok:${G7%%;*}" --kill-on-invalid-dep=yes --export=ALL,D_EXT=12,ROUND=4 scripts/xyz_rows_ref.slurm.sh)
G8=$(sbatch --parsable --job-name="${JP}_gate12_r4" --dependency="afterany:${A8%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=4 scripts/trace_ctl.slurm.sh)
COL=$(sbatch --parsable --job-name="${JP}_collect" --dependency="afterany:${G8%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=collect scripts/trace_ctl.slurm.sh)

echo "$TAG smoke ${SM%%;*}, smoke collect ${SMC%%;*}, seed ${S1%%;*} and ${S2%%;*}, count ${CNT%%;*}"
echo "$TAG rounds: arrays ${A1%%;*} ${A2%%;*} ${A3%%;*} ${A4%%;*} ${A5%%;*} ${A6%%;*} ${A7%%;*} ${A8%%;*}"
echo "$TAG gates ${G1%%;*} ${G2%%;*} ${G3%%;*} ${G4%%;*} ${G5%%;*} ${G6%%;*} ${G7%%;*} ${G8%%;*}, collect ${COL%%;*}"
echo "$TAG outputs: ${OUT_ROOT}/xyz_rows_xyz_g1{.npz,_rows.png}; progress: ${STATE}/progress.log"

#!/bin/bash
# ============================================================
#  Wedge map of the Rydberg-chain rate (steps 1 and 2 of
#  rydberg_kink_solid_plan.md): the wedge at Delta = V, where the optimal
#  frame switches from a real Pauli-type frame to a coherence frame.
#  x = V - Delta = 0 .. 3 step 0.125 on
#    V = 3    gamma_phi = 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0, 2.4
#    V = 1.5  gamma_phi = 0.6, 0.8, 1.6
#    V = 6    gamma_phi = 1.6, 2.4, 3.2
#  d8 on all 350 points (175 tasks of 2), d12 on every second x (182 points,
#  91 tasks of 2), d16 on 16 points near the opening (V = 3, gamma_phi 0.9 ..
#  1.2, x = 0, 1, 2, 3).  Needs $TRACE_ROOT/trace_V3/ (the earlier trace run,
#  read only, starts).
#
#  One dependency chain, only sbatch calls and bookkeeping (Sheldon gate form):
#    smoke -> smoke collect -> d8 seed x2 -> count -> 4 d8 rounds + gates
#    -> (after the d8 seed) d12 seed x2 -> count -> 4 d12 rounds + gates
#    -> (after the d12 seed) d16 seed x2 -> count -> 3 d16 rounds + gates
#    -> final collect after the last gate of every branch
#  A gate job writes $STATE/stop_d<m> after PATIENCE quiet rounds (largest drop
#  <= MIN_GAIN), later rounds of that d_ext then exit at once.  Everything
#  depends on the smoke test with afterok, and --kill-on-invalid-dep=yes
#  removes the chain if it fails.
#
#      RUN_TAG=<tag> bash scripts/submit_rydberg_wedge.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN_TAG="${RUN_TAG:?set RUN_TAG}"
export OUT_ROOT="${OUT_ROOT:-results_rate_rydberg}"
export TRACE_ROOT="${TRACE_ROOT:-results_rate_rydberg}"
export N8=175
export N12=91
export N16=16
export JP="${JP:-rydw}"
export MIN_GAIN="${MIN_GAIN:-1e-3}"
export PATIENCE="${PATIENCE:-2}"
export STATE="${OUT_ROOT}/_state_${JP}_${RUN_TAG}"
export SMOKE_ROOT="${OUT_ROOT}/_smoke_${JP}_${RUN_TAG}"
export TAG="[rydberg wedge]"
export COLLECT="scripts/rydberg_wedge_collect.py"
export CARGS="--out_root ${OUT_ROOT}"
mkdir -p logs "$STATE"

if [ ! -d "${TRACE_ROOT}/trace_V3" ]; then
    echo "$TAG ERROR: ${TRACE_ROOT}/trace_V3/ is missing (frames of the earlier trace run are starts)"
    exit 1
fi

SM=$(sbatch --parsable --job-name="${JP}_smoke" --array=0-0 --export=ALL,STAGE=smoke scripts/rydberg_wedge16.slurm.sh)
SMC=$(sbatch --parsable --job-name="${JP}_smokecol" --dependency="afterok:${SM%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=smoke_collect scripts/trace_ctl.slurm.sh)

S1=$(sbatch --parsable --job-name="${JP}_seed8a" --dependency="afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL scripts/rydberg_wedge8.slurm.sh)
S2=$(sbatch --parsable --job-name="${JP}_seed8b" --dependency="afterany:${S1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL scripts/rydberg_wedge8.slurm.sh)
CNT=$(sbatch --parsable --job-name="${JP}_count8" --dependency="afterany:${S2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=count scripts/trace_ctl.slurm.sh)
A1=$(sbatch --parsable --job-name="${JP}_ref8_r1" --dependency="afterok:${CNT%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=1 scripts/rydberg_wedge8_ref.slurm.sh)
G1=$(sbatch --parsable --job-name="${JP}_gate8_r1" --dependency="afterany:${A1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=1 scripts/trace_ctl.slurm.sh)
A2=$(sbatch --parsable --job-name="${JP}_ref8_r2" --dependency="afterok:${G1%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=2 scripts/rydberg_wedge8_ref.slurm.sh)
G2=$(sbatch --parsable --job-name="${JP}_gate8_r2" --dependency="afterany:${A2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=2 scripts/trace_ctl.slurm.sh)
A3=$(sbatch --parsable --job-name="${JP}_ref8_r3" --dependency="afterok:${G2%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=3 scripts/rydberg_wedge8_ref.slurm.sh)
G3=$(sbatch --parsable --job-name="${JP}_gate8_r3" --dependency="afterany:${A3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=3 scripts/trace_ctl.slurm.sh)
A4=$(sbatch --parsable --job-name="${JP}_ref8_r4" --dependency="afterok:${G3%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=4 scripts/rydberg_wedge8_ref.slurm.sh)
G4=$(sbatch --parsable --job-name="${JP}_gate8_r4" --dependency="afterany:${A4%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=8,ROUND=4 scripts/trace_ctl.slurm.sh)

B1=$(sbatch --parsable --job-name="${JP}_seed12a" --dependency="afterok:${CNT%%;*}" --kill-on-invalid-dep=yes --export=ALL scripts/rydberg_wedge12.slurm.sh)
B2=$(sbatch --parsable --job-name="${JP}_seed12b" --dependency="afterany:${B1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL scripts/rydberg_wedge12.slurm.sh)
CNB=$(sbatch --parsable --job-name="${JP}_count12" --dependency="afterany:${B2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=count scripts/trace_ctl.slurm.sh)
C1=$(sbatch --parsable --job-name="${JP}_ref12_r1" --dependency="afterok:${CNB%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=1 scripts/rydberg_wedge12_ref.slurm.sh)
H1=$(sbatch --parsable --job-name="${JP}_gate12_r1" --dependency="afterany:${C1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=1 scripts/trace_ctl.slurm.sh)
C2=$(sbatch --parsable --job-name="${JP}_ref12_r2" --dependency="afterok:${H1%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=2 scripts/rydberg_wedge12_ref.slurm.sh)
H2=$(sbatch --parsable --job-name="${JP}_gate12_r2" --dependency="afterany:${C2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=2 scripts/trace_ctl.slurm.sh)
C3=$(sbatch --parsable --job-name="${JP}_ref12_r3" --dependency="afterok:${H2%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=3 scripts/rydberg_wedge12_ref.slurm.sh)
H3=$(sbatch --parsable --job-name="${JP}_gate12_r3" --dependency="afterany:${C3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=3 scripts/trace_ctl.slurm.sh)
C4=$(sbatch --parsable --job-name="${JP}_ref12_r4" --dependency="afterok:${H3%%;*}" --kill-on-invalid-dep=yes --export=ALL,ROUND=4 scripts/rydberg_wedge12_ref.slurm.sh)
H4=$(sbatch --parsable --job-name="${JP}_gate12_r4" --dependency="afterany:${C4%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=12,ROUND=4 scripts/trace_ctl.slurm.sh)

E1=$(sbatch --parsable --job-name="${JP}_seed16a" --dependency="afterok:${CNB%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/rydberg_wedge16.slurm.sh)
E2=$(sbatch --parsable --job-name="${JP}_seed16b" --dependency="afterany:${E1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=seed scripts/rydberg_wedge16.slurm.sh)
CNE=$(sbatch --parsable --job-name="${JP}_count16" --dependency="afterany:${E2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=count scripts/trace_ctl.slurm.sh)
F1=$(sbatch --parsable --job-name="${JP}_ref16_r1" --dependency="afterok:${CNE%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=refine,ROUND=1 scripts/rydberg_wedge16.slurm.sh)
K1=$(sbatch --parsable --job-name="${JP}_gate16_r1" --dependency="afterany:${F1%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=16,ROUND=1 scripts/trace_ctl.slurm.sh)
F2=$(sbatch --parsable --job-name="${JP}_ref16_r2" --dependency="afterok:${K1%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=refine,ROUND=2 scripts/rydberg_wedge16.slurm.sh)
K2=$(sbatch --parsable --job-name="${JP}_gate16_r2" --dependency="afterany:${F2%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=16,ROUND=2 scripts/trace_ctl.slurm.sh)
F3=$(sbatch --parsable --job-name="${JP}_ref16_r3" --dependency="afterok:${K2%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=refine,ROUND=3 scripts/rydberg_wedge16.slurm.sh)
K3=$(sbatch --parsable --job-name="${JP}_gate16_r3" --dependency="afterany:${F3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=gate,D_EXT=16,ROUND=3 scripts/trace_ctl.slurm.sh)

COL=$(sbatch --parsable --job-name="${JP}_collect" --dependency="afterany:${G4%%;*}:${H4%%;*}:${K3%%;*},afterok:${SMC%%;*}" --kill-on-invalid-dep=yes --export=ALL,STAGE=collect scripts/trace_ctl.slurm.sh)

echo "$TAG smoke ${SM%%;*}, smoke collect ${SMC%%;*}"
echo "$TAG d8: seed ${S1%%;*} and ${S2%%;*}, count ${CNT%%;*}, rounds ${A1%%;*} ${A2%%;*} ${A3%%;*} ${A4%%;*}, gates ${G1%%;*} ${G2%%;*} ${G3%%;*} ${G4%%;*}"
echo "$TAG d12: seed ${B1%%;*} and ${B2%%;*}, count ${CNB%%;*}, rounds ${C1%%;*} ${C2%%;*} ${C3%%;*} ${C4%%;*}, gates ${H1%%;*} ${H2%%;*} ${H3%%;*} ${H4%%;*}"
echo "$TAG d16: seed ${E1%%;*} and ${E2%%;*}, count ${CNE%%;*}, rounds ${F1%%;*} ${F2%%;*} ${F3%%;*}, gates ${K1%%;*} ${K2%%;*} ${K3%%;*}"
echo "$TAG collect ${COL%%;*}, outputs: ${OUT_ROOT}/rydberg_wedge{.npz,.png}, progress: ${STATE}/progress.log"

#!/bin/bash
# ============================================================
#  Rate vs d_ext from the framability-rate package (scripts/dextpkg.py):
#    smoke (20 tasks, d_ext 4 and 6) -> smoke collect -> only if both succeed:
#    13 warm-started chains (d_ext 4 .. 16) and 52 independent global searches
#    (d_ext 4, 6, 8, 12) side by side -> collect
#  Needs framability-rate/ at commit e3dab1b or later.  Only sbatch calls and
#  bookkeeping (Sheldon gate form).
#
#      bash scripts/submit_dextpkg.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results_dextpkg

S=$(sbatch --parsable --job-name=dxp_smoke scripts/dextpkg_smoke.slurm.sh)
SC=$(sbatch --parsable --job-name=dxp_smokecol --dependency="afterok:${S%%;*}" --kill-on-invalid-dep=yes scripts/dextpkg_smoke_collect.slurm.sh)
F=$(sbatch --parsable --job-name=dxp_chain --dependency="afterok:${SC%%;*}" --kill-on-invalid-dep=yes scripts/dextpkg.slurm.sh)
G=$(sbatch --parsable --job-name=dxp_global --dependency="afterok:${SC%%;*}" --kill-on-invalid-dep=yes scripts/dextpkg_global.slurm.sh)
C=$(sbatch --parsable --job-name=dxp_collect --dependency="afterany:${F%%;*}:${G%%;*}" --kill-on-invalid-dep=yes scripts/dextpkg_collect.slurm.sh)

echo "[dextpkg] smoke ${S%%;*}, smoke collect ${SC%%;*}, chains ${F%%;*}, global ${G%%;*}, collect ${C%%;*}"

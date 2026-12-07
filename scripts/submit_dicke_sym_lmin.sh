#!/bin/bash
# ============================================================
#  Lower bound for symmetrised (occupation-number) product operator frames on
#  the homogeneous open Dicke model: self-test on the login node (a few small
#  linear programs; a failure stops the submission), one worker array
#  (scripts/dicke_sym_lmin.slurm.sh), then the collect job
#  (--dependency=afterany).  The array size is the number of combos
#  (variant x grid point with a positive stored rate), capped at 200; with
#  more combos each task takes every N_TASKS-th one.  Nothing here checks job
#  counts or the queue.
#
#  Needs on the cluster: results_dicke_disorder/<family>_N<N>_M<M>_w0.00/ and
#  results_dicke_disorder/<family>_N<N>_M<M>_panels.npz (the uniform run of
#  the disorder pipeline).
#
#  Usage (login node, repo root):
#      bash scripts/submit_dicke_sym_lmin.sh                      # base, w0.2, rho0
#      VARIANTS="base" bash scripts/submit_dicke_sym_lmin.sh      # one variant
#      CUSTOM="w0.1:auto:0.1" bash scripts/submit_dicke_sym_lmin.sh
#      FAMILY=dicke_dec_k025 bash scripts/submit_dicke_sym_lmin.sh
#      FORCE=1 bash scripts/submit_dicke_sym_lmin.sh              # recompute
#  Every knob of dicke_sym_lmin.slurm.sh passes through the environment
#  (FAMILY, N_ATOMS, M_SPECIES, D_EXTS, VARIANTS, CUSTOM, N_ITER, N_RAND,
#  N_KICKS, OUT_ROOT, FORCE).
#
#  Output: results_dicke_disorder/<family>_N<N>_sym_lmin<tag>/ (point files)
#          results_dicke_disorder/<family>_N<N>_sym_lmin<tag>.npz (collect)
#  Logs:   logs/dicke_lmin_<array id>_<task>.out, logs/dicke_lmin_collect_<id>.out
# ============================================================
set -euo pipefail

cd "$(dirname "$0")/.."               # repo root
mkdir -p logs

export FAMILY="${FAMILY:-dicke_dec}"
export N_ATOMS="${N_ATOMS:-100}"
export M_SPECIES="${M_SPECIES:-4}"
export D_EXTS="${D_EXTS:-8 12}"
export VARIANTS="${VARIANTS:-base w0.2 rho0}"
export CUSTOM="${CUSTOM:-}"
export OUT_ROOT="${OUT_ROOT:-results_dicke_disorder}"

source .venv/bin/activate

echo "===== self-test ====="
python scripts/dicke_sym_frame_lmin.py --self_test_only --family "$FAMILY" --N "$N_ATOMS" --M "$M_SPECIES"

n_combos=$(python scripts/dicke_sym_frame_lmin.py --count --family "$FAMILY" --N "$N_ATOMS" \
           --M "$M_SPECIES" --d_exts $D_EXTS --variants $VARIANTS --results "$OUT_ROOT" \
           ${CUSTOM:+--custom $CUSTOM})
if [ "$n_combos" -lt 1 ]; then
    echo "nothing to run (0 combos)"; exit 1
fi
export N_TASKS=$(( n_combos < 200 ? n_combos : 200 ))

aid=$(sbatch --parsable --array=0-$((N_TASKS - 1)) scripts/dicke_sym_lmin.slurm.sh)
aid="${aid%%;*}"
echo "===== worker array ${aid}: ${FAMILY} N=${N_ATOMS} d_ext=${D_EXTS} | variants=${VARIANTS} ${CUSTOM} | ${n_combos} combos on ${N_TASKS} tasks ====="

cid=$(sbatch --parsable --dependency=afterany:"${aid}" scripts/dicke_sym_lmin_collect.slurm.sh)
echo "===== collect job ${cid%%;*} (after ${aid}) ====="

#!/bin/bash
# ============================================================
#  framability-rate test suite on the cluster: split (login node, seconds),
#  the worker array, then the collect job (afterany).
#
#      bash scripts/submit_pkgtest.sh
#
#  Knobs (env):
#    RESUME=1     keep results_pkgtest/manifest.json and resubmit the array:
#                 every task skips its finished tests (after time-limit kills)
#    N_TASKS=200  maximum array size (fewer when there are fewer test units)
#    K="expr"     pytest -k filter, M="expr" pytest -m filter (e.g. M="not slow")
#    RERUN=1      with RESUME=1: rerun finished tests too
#  The split balances on results_pkgtest/durations.json of the previous run
#  when it exists (written by the collect job).
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."               # repo root
mkdir -p logs results_pkgtest
source .venv/bin/activate
python -c "import pytest" 2>/dev/null || { echo "pytest missing in .venv: pip install pytest"; exit 1; }

if [ "${RESUME:-0}" = "1" ] && [ -f results_pkgtest/manifest.json ]; then
    n=$(python -c "import json; print(json.load(open('results_pkgtest/manifest.json'))['n_tasks'])")
    echo "[pkgtest] resuming manifest results_pkgtest/manifest.json (${n} tasks)"
else
    args=(--n_tasks "${N_TASKS:-200}")
    [ -n "${K:-}" ] && args+=(-k "$K")
    [ -n "${M:-}" ] && args+=(-m "$M")
    MPLBACKEND=Agg python scripts/pkgtest_split.py "${args[@]}" > logs/pkgtest_split.log
    grep '^\[pkgtest split\]' logs/pkgtest_split.log
    n=$(tail -n 1 logs/pkgtest_split.log)
fi

jid=$(sbatch --parsable --array=0-$((n - 1)) --export=ALL,RERUN="${RERUN:-}" \
      scripts/pkgtest.slurm.sh)
echo "[pkgtest] test array job ${jid} (${n} tasks)"
cid=$(sbatch --parsable --dependency=afterany:${jid} scripts/pkgtest_collect.slurm.sh)
echo "[pkgtest] collect job ${cid} -> results_pkgtest/summary.txt"

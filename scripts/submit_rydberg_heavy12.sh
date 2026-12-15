#!/bin/bash
# ============================================================
#  Heavier d_ext 12 search on the Rydberg-chain cut points, then d12 refine
#  rounds and both collects.  Needs the files of the cuts run
#  (scripts/submit_rydberg_cuts.sh) in $OUT_ROOT/<model>_s<stride>/.
#
#    0.  smoke    one job, budgets of seconds; the array starts only if it passes
#    1.  heavy    172 tasks (86 points x struct / random); resubmitted once
#                 for missing items
#    2.  refine   d12 refine rounds of rydberg_cuts_worker (neighbours, mirror,
#                 hops) until PATIENCE quiet rounds or N_REF rounds
#    3.  collect  rydberg_heavy12_collect (before / after per point) and
#                 rydberg_cuts_collect (figure, tables), both into this log
#
#  Run on the login node:
#      nohup bash scripts/submit_rydberg_heavy12.sh > logs/submit_rydberg_heavy12.log 2>&1 &
#
#  Knobs (env): CUTS, STRIDE (2), OUT_ROOT (results_rate_rydberg), JP (rydh),
#  N_TASKS (200), HEAVY_TIME (06:00:00), N_REF (6), MIN_GAIN (1e-3),
#  PATIENCE (2), REF_TIME12 (02:30:00), SKIP_SMOKE=1, SKIP_HEAVY=1,
#  SKIP_REF=1, PY (.venv/bin/python), and the variables of
#  scripts/rydberg_heavy12.slurm.sh.
# ============================================================
set -euo pipefail

cd "$(dirname "$0")/.."
export OUT_ROOT="${OUT_ROOT:-results_rate_rydberg}"
export CUTS="${CUTS:-ryd_V3:delta=1 ryd_V10:delta=1 ryd_V10:delta=6 ryd_V3:gamma_phi=0 ryd_V10:gamma_phi=0 ryd_V3:gamma_phi=1.6}"
export STRIDE="${STRIDE:-2}"
JP="${JP:-rydh}"
N_TASKS="${N_TASKS:-200}"
N_REF="${N_REF:-6}"
MIN_GAIN="${MIN_GAIN:-1e-3}"
PATIENCE="${PATIENCE:-2}"
PY="${PY:-.venv/bin/python}"
TAG="[rydberg heavy12]"
mkdir -p logs

# a second driver on the same jobs would write the same files
if squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -qE "^${JP}_"; then
    echo "$TAG ERROR: ${JP}_* jobs are already queued (another driver running?)"
    exit 1
fi

q() {             # q <script> <options...>: its output, non-zero status if it fails
    local s="$1" out
    shift
    if ! out=$("$PY" "scripts/$s" --out_root "$OUT_ROOT" --cuts $CUTS --stride "$STRIDE" "$@" 2>/dev/null) \
            || [ -z "$out" ]; then
        echo "$TAG ERROR: $s $* failed (run it by hand to see why)" >&2
        return 1
    fi
    echo "$out"
}

# ---- the cuts run must be there ------------------------------------------------------
counts=$(q rydberg_cuts_collect.py --count_seed) || exit 1
read -r nd npts <<< "$counts"
echo "$TAG cuts: ${CUTS}"
echo "$TAG ${npts} cut points, d12 files of the cuts run at ${nd}"
if [ "$nd" -lt "$npts" ]; then
    echo "$TAG ERROR: run scripts/submit_rydberg_cuts.sh first (d12 missing at $(( npts - nd )) points)"
    exit 1
fi

# ---- 0. smoke ------------------------------------------------------------------------
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
    echo "$TAG stage 0 (smoke test)"
    if ! env STAGE=smoke sbatch --wait --job-name="${JP}_smoke" --time=01:30:00 \
            --array=0-0 scripts/rydberg_heavy12.slurm.sh; then
        echo "$TAG ERROR: the smoke test failed; see logs/rydheavy_${JP}_smoke_*.{out,err}"
        exit 1
    fi
    echo "$TAG smoke test passed"
fi

# ---- 1. heavy search -----------------------------------------------------------------
if [ "${SKIP_HEAVY:-0}" != "1" ]; then
    for pass in 1 2; do
        counts=$(q rydberg_heavy12_collect.py --count) || exit 1
        read -r nd total <<< "$counts"
        [ "$nd" -lt "$total" ] || break
        n=$(( total < N_TASKS ? total : N_TASKS ))
        echo "$TAG stage 1 (heavy), pass ${pass}: ${nd} / ${total} items done; ${n} tasks"
        env N_CHUNKS="$n" sbatch --wait --job-name="${JP}_heavy" --time="${HEAVY_TIME:-06:00:00}" \
            --array="0-$(( n - 1 ))" scripts/rydberg_heavy12.slurm.sh \
            || echo "$TAG warning: some ${JP}_heavy tasks failed; continuing"
    done
    counts=$(q rydberg_heavy12_collect.py --count) || exit 1
    echo "$TAG heavy items done: ${counts}"
fi

# ---- 2. d12 refine rounds (rydberg_cuts_worker) --------------------------------------
if [ "${SKIP_REF:-0}" != "1" ]; then
    quiet=0
    for i in $(seq 1 "$N_REF"); do
        r=$(q rydberg_cuts_collect.py --last_round 12) || exit 1
        r=$(( r + 1 ))
        n=$(( npts < N_TASKS ? npts : N_TASKS ))
        env STAGE=refine D_EXT=12 ROUND="$r" N_CHUNKS="$n" sbatch --wait \
            --job-name="${JP}_ref12" --time="${REF_TIME12:-02:30:00}" \
            --array="0-$(( n - 1 ))" scripts/rydberg_cuts.slurm.sh \
            || echo "$TAG warning: some ${JP}_ref12 tasks failed; continuing"
        gain=$(q rydberg_cuts_collect.py --round_gain 12 "$r") || exit 1
        read -r mx nf <<< "$gain"
        echo "$TAG d12 refine round ${r}: ${nf} point(s) lowered, largest drop ${mx}"
        if awk -v a="$mx" -v b="$MIN_GAIN" 'BEGIN { exit !(a > b) }'; then quiet=0
        else quiet=$(( quiet + 1 )); fi
        if [ "$quiet" -ge "$PATIENCE" ]; then
            echo "$TAG ${quiet} quiet round(s) in a row -- stopping"
            break
        fi
    done
fi

# ---- 3. collect ----------------------------------------------------------------------
echo "$TAG stage 3: collect"
"$PY" scripts/rydberg_heavy12_collect.py --out_root "$OUT_ROOT" --cuts $CUTS --stride "$STRIDE" \
    || echo "$TAG warning: heavy collect failed"
"$PY" scripts/rydberg_cuts_collect.py --out_root "$OUT_ROOT" --cuts $CUTS --stride "$STRIDE" \
    || echo "$TAG warning: cuts collect failed"
echo "$TAG done: ${OUT_ROOT}/rydberg_cuts.{npz,png} (overwritten with the new d12 values)"

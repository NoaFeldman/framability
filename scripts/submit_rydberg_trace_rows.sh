#!/bin/bash
# ============================================================
#  Extra refine rounds of the Rydberg-chain trace (V = 3) on the rows
#  gamma_phi = 0.4 and 0.8 (66 points), to decide whether the d12 kink of the
#  window edge near Delta = 0.65 is real.  Continues the round numbering of
#  the first trace run in $OUT_ROOT/trace_V3/ (needs its seed and ref files).
#
#  Rounds alternate d8, d12 (a d12 round starts from the latest d8 frame
#  split, so a d8 gain feeds d12).  A d_ext stops after PATIENCE quiet rounds
#  in a row (largest drop <= MIN_GAIN); the run stops when both have stopped
#  or after N_CYCLE cycles.  Then the collect over all five rows (the
#  previous collect output is kept as before_rows_rydberg_trace_V3*).
#
#  Run on the login node:
#      nohup bash scripts/submit_rydberg_trace_rows.sh > logs/submit_rydberg_trace_rows.log 2>&1 &
#
#  Knobs (env): OUT_ROOT, COARSE_ROOT (results_rate_rydberg), V (3), GAMMAS
#  (full trace row list), ROWS ("1 2"), D_MIN (-1), D_STEP (0.125), JP (rydr),
#  N_CYCLE (10), MIN_GAIN (1e-3), PATIENCE (2), REF_TIME8 (01:00:00),
#  REF_TIME12 (02:00:00), PY (.venv/bin/python), and the variables of
#  scripts/rydberg_trace_rows.slurm.sh (budgets, N_POLISH, HOPS, ROW_RADIUS,
#  CROSS_ROWS).
# ============================================================
set -euo pipefail

cd "$(dirname "$0")/.."
export OUT_ROOT="${OUT_ROOT:-results_rate_rydberg}"
export COARSE_ROOT="${COARSE_ROOT:-results_rate_rydberg}"
export V="${V:-3}"
export GAMMAS="${GAMMAS:-0 0.4 0.8 1.2 1.6}"
export ROWS="${ROWS:-1 2}"
export D_MIN="${D_MIN:--1}"
export D_STEP="${D_STEP:-0.125}"
JP="${JP:-rydr}"
N_CYCLE="${N_CYCLE:-10}"
MIN_GAIN="${MIN_GAIN:-1e-3}"
PATIENCE="${PATIENCE:-2}"
PY="${PY:-.venv/bin/python}"
TAG="[rydberg trace rows]"
FOLD="${OUT_ROOT}/trace_V${V}"
mkdir -p logs

# a second driver on the same jobs would write the same files
if squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -qE "^(${JP}|rydt)_"; then
    echo "$TAG ERROR: ${JP}_* or rydt_* jobs are already queued (another driver running?)"
    exit 1
fi

collect() {
    "$PY" scripts/rydberg_trace_collect.py --out_root "$OUT_ROOT" --coarse_root "$COARSE_ROOT" \
        --V "$V" --gammas $GAMMAS --d_min="$D_MIN" --d_step "$D_STEP" "$@"
}

query() {
    local out
    if ! out=$(collect "$@" 2>/dev/null) || [ -z "$out" ]; then
        echo "$TAG ERROR: collect $* failed (run it by hand to see why; PY=${PY})" >&2
        return 1
    fi
    echo "$out"
}

# points of the selected rows (from the worker's own point list)
N_POINTS=$("$PY" scripts/rydberg_trace_worker.py --dry_run --V "$V" --gammas $GAMMAS \
    --rows $ROWS --d_min="$D_MIN" --d_step "$D_STEP" --coarse_root "$COARSE_ROOT" \
    | sed -n 's/^\[dry run\] \([0-9]*\) points.*/\1/p')
if [ -z "$N_POINTS" ] || [ "$N_POINTS" -lt 1 ]; then
    echo "$TAG ERROR: could not get the point count of rows ${ROWS}"
    exit 1
fi
n_seed=$(ls "$FOLD"/pt_*_seed_d12.npz 2> /dev/null | wc -l)
if [ "$n_seed" -lt 1 ]; then
    echo "$TAG ERROR: no seed files in ${FOLD}/ (run scripts/submit_rydberg_trace.sh first)"
    exit 1
fi
echo "$TAG V=${V}, rows ${ROWS} of gamma_phi (${GAMMAS}): ${N_POINTS} points; d8 from round $(( $(query --last_round 8) + 1 )), d12 from round $(( $(query --last_round 12) + 1 ))"

for ext in .npz _rows.png _lines.png; do
    src="${OUT_ROOT}/rydberg_trace_V${V}${ext}"
    if [ -f "$src" ]; then cp -p "$src" "${OUT_ROOT}/before_rows_rydberg_trace_V${V}${ext}"; fi
done

declare -A quiet=([8]=0 [12]=0)
for cycle in $(seq 1 "$N_CYCLE"); do
    for m in 8 12; do
        if [ "${quiet[$m]}" -ge "$PATIENCE" ]; then continue; fi
        if [ "$m" = "8" ]; then t="${REF_TIME8:-01:00:00}"; else t="${REF_TIME12:-02:00:00}"; fi
        r=$(query --last_round "$m") || exit 1
        r=$(( r + 1 ))
        env N_CHUNKS="$N_POINTS" D_EXT="$m" ROUND="$r" \
            sbatch --wait --job-name="${JP}_ref${m}" --time="$t" \
            --array="0-$(( N_POINTS - 1 ))" scripts/rydberg_trace_rows.slurm.sh \
            || echo "$TAG warning: some ${JP}_ref${m} tasks failed; continuing"
        gain=$(query --round_gain "$m" "$r") || exit 1
        read -r mx nf <<< "$gain"
        echo "$TAG cycle ${cycle}: d_ext=${m} round ${r}: ${nf} point(s) lowered, largest drop ${mx}"
        if awk -v a="$mx" -v b="$MIN_GAIN" 'BEGIN { exit !(a > b) }'; then quiet[$m]=0
        else quiet[$m]=$(( ${quiet[$m]} + 1 )); fi
        if [ "${quiet[$m]}" -ge "$PATIENCE" ]; then
            echo "$TAG d_ext=${m}: ${quiet[$m]} quiet round(s) in a row -- stopping"
        fi
    done
    if [ "${quiet[8]}" -ge "$PATIENCE" ] && [ "${quiet[12]}" -ge "$PATIENCE" ]; then break; fi
done

echo "$TAG collect (all rows)"
collect || echo "$TAG warning: collect failed"
echo "$TAG done: ${OUT_ROOT}/rydberg_trace_V${V}{.npz,_rows.png,_lines.png} (before: before_rows_rydberg_trace_V${V}*)"

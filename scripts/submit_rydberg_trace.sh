#!/bin/bash
# ============================================================
#  Trace the edge of the flat window (near Delta = 0 and 2V) and the wedge
#  (dip at Delta = V) of the Rydberg-chain rate, V = 3, across gamma_phi =
#  0, 0.4, 0.8, 1.2, 1.6 at d_ext 8 and 12; Delta step 0.125.
#  Needs the coarse frames of the earlier runs in $COARSE_ROOT/ryd_V3_s2/.
#
#    0.  smoke    one job, budgets of seconds, then the collect on its output;
#                 the arrays start only if both pass
#    1.  seed     165 tasks: d8, then d12 (resubmitted once for missing points)
#    2.  refine   rounds at d_ext 8, then 12, until PATIENCE quiet rounds
#                 (largest drop <= MIN_GAIN) or N_REF rounds
#    3.  collect  rate rows, fitted edge / wedge positions, figures
#
#  Run on the login node:
#      nohup bash scripts/submit_rydberg_trace.sh > logs/submit_rydberg_trace.log 2>&1 &
#
#  Knobs (env): OUT_ROOT, COARSE_ROOT (results_rate_rydberg), V (3), GAMMAS,
#  D_MIN (-1), D_STEP (0.125), JP (rydt), N_TASKS (200), N_REF (8), MIN_GAIN
#  (1e-3), PATIENCE (2), SEED_TIME (03:30:00), REF_TIME8 (00:45:00),
#  REF_TIME12 (01:30:00), SKIP_SMOKE=1, SKIP_SEED=1, SKIP_REF=1, PY
#  (.venv/bin/python), and the variables of scripts/rydberg_trace.slurm.sh.
# ============================================================
set -euo pipefail

cd "$(dirname "$0")/.."
export OUT_ROOT="${OUT_ROOT:-results_rate_rydberg}"
export COARSE_ROOT="${COARSE_ROOT:-results_rate_rydberg}"
export V="${V:-3}"
export GAMMAS="${GAMMAS:-0 0.4 0.8 1.2 1.6}"
export D_MIN="${D_MIN:--1}"
export D_STEP="${D_STEP:-0.125}"
JP="${JP:-rydt}"
N_TASKS="${N_TASKS:-200}"
N_REF="${N_REF:-8}"
MIN_GAIN="${MIN_GAIN:-1e-3}"
PATIENCE="${PATIENCE:-2}"
PY="${PY:-.venv/bin/python}"
TAG="[rydberg trace]"
mkdir -p logs

# a second driver on the same jobs would write the same files
if squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -qE "^${JP}_"; then
    echo "$TAG ERROR: ${JP}_* jobs are already queued (another driver running?)"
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

run_array() {     # run_array <name> <time> VAR=value ...   (blocks)
    local name="$1" time="$2" n
    shift 2
    n=$(( N_POINTS < N_TASKS ? N_POINTS : N_TASKS ))
    env N_CHUNKS="$n" "$@" sbatch --wait --job-name="${JP}_${name}" --time="$time" \
        --array="0-$(( n - 1 ))" scripts/rydberg_trace.slurm.sh \
        || echo "$TAG warning: some ${JP}_${name} tasks failed; continuing"
}

if ! ls "${COARSE_ROOT}"/ryd_V3_s2/pt_*.npz > /dev/null 2>&1; then
    echo "$TAG ERROR: no coarse frames in ${COARSE_ROOT}/ryd_V3_s2/ (they are the starts)"
    exit 1
fi
counts=$(query --count) || exit 1
read -r nd N_POINTS <<< "$counts"
echo "$TAG V=${V}, rows gamma_phi ${GAMMAS}, Delta from ${D_MIN} step ${D_STEP}: ${N_POINTS} points (${nd} seeded)"

# ---- 0. smoke ------------------------------------------------------------------------
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
    echo "$TAG stage 0 (smoke test)"
    if ! env STAGE=smoke sbatch --wait --job-name="${JP}_smoke" --time=01:30:00 \
            --array=0-0 scripts/rydberg_trace.slurm.sh; then
        echo "$TAG ERROR: the smoke test failed; see logs/rydtrace_${JP}_smoke_*.{out,err}"
        exit 1
    fi
    if ! "$PY" scripts/rydberg_trace_collect.py --out_root "${OUT_ROOT}/_smoke_trace" \
            --V "$V" --gammas $GAMMAS --d_min="$D_MIN" --d_step "$D_STEP"; then
        echo "$TAG ERROR: the collect failed on the smoke output"
        exit 1
    fi
    echo "$TAG smoke test passed"
fi

# ---- 1. seed -------------------------------------------------------------------------
if [ "${SKIP_SEED:-0}" != "1" ]; then
    for pass in 1 2; do
        counts=$(query --count) || exit 1
        read -r nd total <<< "$counts"
        [ "$nd" -lt "$total" ] || break
        echo "$TAG stage 1 (seed), pass ${pass}: ${nd} / ${total} points done"
        run_array seed "${SEED_TIME:-03:30:00}" STAGE=seed
    done
    counts=$(query --count) || exit 1
    echo "$TAG seeded: ${counts}"
fi

# ---- 2. refine -----------------------------------------------------------------------
if [ "${SKIP_REF:-0}" != "1" ]; then
    for m in 8 12; do
        if [ "$m" = "8" ]; then t="${REF_TIME8:-00:45:00}"; else t="${REF_TIME12:-01:30:00}"; fi
        quiet=0
        for i in $(seq 1 "$N_REF"); do
            r=$(query --last_round "$m") || exit 1
            r=$(( r + 1 ))
            run_array "ref${m}" "$t" STAGE=refine D_EXT="$m" ROUND="$r"
            gain=$(query --round_gain "$m" "$r") || exit 1
            read -r mx nf <<< "$gain"
            echo "$TAG d_ext=${m} refine round ${r}: ${nf} point(s) lowered, largest drop ${mx}"
            if awk -v a="$mx" -v b="$MIN_GAIN" 'BEGIN { exit !(a > b) }'; then quiet=0
            else quiet=$(( quiet + 1 )); fi
            if [ "$quiet" -ge "$PATIENCE" ]; then
                echo "$TAG d_ext=${m}: ${quiet} quiet round(s) in a row -- stopping"
                break
            fi
        done
    done
fi

# ---- 3. collect ----------------------------------------------------------------------
echo "$TAG stage 3: collect"
collect || echo "$TAG warning: collect failed"
echo "$TAG done: ${OUT_ROOT}/rydberg_trace_V${V}{.npz,_rows.png,_lines.png}"

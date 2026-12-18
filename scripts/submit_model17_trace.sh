#!/bin/bash
# ============================================================
#  Positive test of the kink method on model17 (dissipative Ising,
#  arXiv:1606.08863): fine rows at d = 0.1, 0.25, 0.5, 0.75, 0.9 across the
#  mean-field dome g_MF = 4 sqrt(d (1 - d)), g = 0 .. 4 step 0.125, d_ext 8
#  and 12.  Needs the coarse frames in $COARSE_ROOT/model17/.
#
#    0.  smoke    one job, short budgets, then the collect on its output;
#                 the arrays start only if both pass
#    1.  seed     165 tasks: d8, then d12 (resubmitted once for missing points)
#    2.  refine   rounds at d_ext 8, then 12, until PATIENCE quiet rounds
#                 (largest drop <= MIN_GAIN) or N_REF rounds
#    3.  collect  rows, slope change at g_MF, free hinge breaks, figures
#
#  Run on the login node:
#      nohup bash scripts/submit_model17_trace.sh > logs/submit_model17_trace.log 2>&1 &
#
#  Knobs (env): OUT_ROOT, COARSE_ROOT (results_rate_model17), DS, G_MIN (0),
#  G_MAX (4), G_STEP (0.125), JP (m17t), N_TASKS (200), N_REF (8), MIN_GAIN
#  (1e-3), PATIENCE (2), SEED_TIME (03:30:00), REF_TIME8 (00:45:00),
#  REF_TIME12 (01:30:00), SKIP_SMOKE=1, SKIP_SEED=1, SKIP_REF=1, PY
#  (.venv/bin/python), and the variables of scripts/model17_trace.slurm.sh.
# ============================================================
set -euo pipefail

cd "$(dirname "$0")/.."
export OUT_ROOT="${OUT_ROOT:-results_rate_model17}"
export COARSE_ROOT="${COARSE_ROOT:-results_rate_model17}"
export DS="${DS:-0.1 0.25 0.5 0.75 0.9}"
export G_MIN="${G_MIN:-0}"
export G_MAX="${G_MAX:-4}"
export G_STEP="${G_STEP:-0.125}"
JP="${JP:-m17t}"
N_TASKS="${N_TASKS:-200}"
N_REF="${N_REF:-8}"
MIN_GAIN="${MIN_GAIN:-1e-3}"
PATIENCE="${PATIENCE:-2}"
PY="${PY:-.venv/bin/python}"
TAG="[model17 trace]"
mkdir -p logs

# a second driver on the same jobs would write the same files
if squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -qE "^${JP}_"; then
    echo "$TAG ERROR: ${JP}_* jobs are already queued (another driver running?)"
    exit 1
fi

collect() {
    "$PY" scripts/model17_trace_collect.py --out_root "$OUT_ROOT" --coarse_root "$COARSE_ROOT" \
        --ds $DS --g_min "$G_MIN" --g_max "$G_MAX" --g_step "$G_STEP" "$@"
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
        --array="0-$(( n - 1 ))" scripts/model17_trace.slurm.sh \
        || echo "$TAG warning: some ${JP}_${name} tasks failed; continuing"
}

if ! ls "${COARSE_ROOT}"/model17/pt_*.npz > /dev/null 2>&1; then
    echo "$TAG ERROR: no coarse frames in ${COARSE_ROOT}/model17/ (they are the starts)"
    exit 1
fi
counts=$(query --count) || exit 1
read -r nd N_POINTS <<< "$counts"
echo "$TAG rows d ${DS}, g ${G_MIN} .. ${G_MAX} step ${G_STEP}: ${N_POINTS} points (${nd} seeded)"

# ---- 0. smoke ------------------------------------------------------------------------
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
    echo "$TAG stage 0 (smoke test)"
    if ! env STAGE=smoke sbatch --wait --job-name="${JP}_smoke" --time=01:30:00 \
            --array=0-0 scripts/model17_trace.slurm.sh; then
        echo "$TAG ERROR: the smoke test failed; see logs/m17trace_${JP}_smoke_*.{out,err}"
        exit 1
    fi
    if ! "$PY" scripts/model17_trace_collect.py --out_root "${OUT_ROOT}/_smoke_trace" \
            --coarse_root "$COARSE_ROOT" --ds $DS --g_min "$G_MIN" --g_max "$G_MAX" --g_step "$G_STEP"; then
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
echo "$TAG done: ${OUT_ROOT}/model17_trace{.npz,_rows.png,_lines.png}"

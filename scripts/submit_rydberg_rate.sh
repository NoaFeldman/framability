#!/bin/bash
# ============================================================
#  INITIAL framability-rate data of the Rydberg chain with Z dephasing
#  (models ryd_V3, ryd_V10:  H = (Omega/2) sum X - Delta sum n + V sum n n,
#  jump sqrt(gamma_phi) Z, Omega = 1, no decay), d_ext 4 and 8, complex
#  frames, on Delta -2..8 (step 0.5) x gamma_phi 0..1.6 (step 0.2): 189 points
#  per V, 378 in all.  Random re-initialisations and warm starts; no refine
#  rounds.
#
#    0.  smoke    one job: two points and one sweep with budgets of seconds
#                 (every code path of both stages), then the collect on its
#                 output.  The arrays start only if it passes.
#    1.  cold     378 points over N_TASKS (200) tasks; resubmitted once if a
#                 wall-time kill left points out
#    2.  warm     60 grid lines (9 rows + 21 columns per V), one per task,
#                 swept forward and backward with warm starts; WARM_PASSES
#                 (1) passes, each resubmitted once if lines are unfinished
#                 (a killed sweep resumes)
#    3.  collect  per V: $OUT_ROOT/<model>_s2_rate_panels.{npz,png} (rate and
#                 |grad|), <model>_s2_rate_kinks.png (both derivatives and the
#                 slope jump), and the largest slope jumps in this log
#
#  Run on the login node (stages use sbatch --wait):
#      mkdir -p logs
#      nohup bash scripts/submit_rydberg_rate.sh > logs/submit_rydberg_rate.log 2>&1 &
#
#  Knobs (env): MODELS ("ryd_V3 ryd_V10"), STRIDE (2), OUT_ROOT
#  (results_rate_rydberg), JP (ryd; jobs ${JP}_<stage>), N_TASKS (200),
#  WARM_PASSES (1), COLD_TIME (08:00:00), WARM_TIME (12:00:00), SKIP_SMOKE=1,
#  SKIP_COLD=1, SKIP_WARM=1, SKIP_PLOT=1, PY (.venv/bin/python), and every
#  variable of scripts/rydberg_rate.slurm.sh.
# ============================================================
set -euo pipefail

cd "$(dirname "$0")/.."               # repo root
export OUT_ROOT="${OUT_ROOT:-results_rate_rydberg}"
export MODELS="${MODELS:-ryd_V3 ryd_V10}"
export STRIDE="${STRIDE:-2}"
JP="${JP:-ryd}"
N_TASKS="${N_TASKS:-200}"
WARM_PASSES="${WARM_PASSES:-1}"
PY="${PY:-.venv/bin/python}"
TAG="[rydberg]"
mkdir -p logs "$OUT_ROOT"

# a second driver on the same jobs would write the same files
if squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -qE "^${JP}_"; then
    echo "$TAG ERROR: ${JP}_* jobs are already queued (another driver running?)"
    exit 1
fi

collect() {
    "$PY" scripts/rydberg_rate_collect.py --out_root "$OUT_ROOT" --models $MODELS \
        --stride "$STRIDE" "$@"
}

query() {         # query <collect option ...> -> "done total" (non-zero status if it fails)
    local out
    if ! out=$(collect "$@" 2>/dev/null) || [ -z "$out" ]; then
        echo "$TAG ERROR: collect $* failed (run it by hand to see why; PY=${PY})" >&2
        return 1
    fi
    echo "$out"
}

run_array() {     # run_array <stage name> <time> <items> VAR=value ...   (blocks)
    local name="$1" time="$2" total="$3" n
    shift 3
    n=$(( total < N_TASKS ? total : N_TASKS ))
    env N_CHUNKS="$n" "$@" sbatch --wait --job-name="${JP}_${name}" --time="$time" \
        --array="0-$(( n - 1 ))" scripts/rydberg_rate.slurm.sh \
        || echo "$TAG warning: some ${JP}_${name} tasks failed; continuing"
}

echo "$TAG models: ${MODELS}; stride ${STRIDE}; out ${OUT_ROOT}; up to ${N_TASKS} tasks"

# ---- 0. smoke test ------------------------------------------------------------
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
    echo "$TAG stage 0 (smoke test)"
    if ! env STAGE=smoke sbatch --wait --job-name="${JP}_smoke" --time=01:00:00 \
            --array=0-0 scripts/rydberg_rate.slurm.sh; then
        echo "$TAG ERROR: the smoke test failed; see logs/rydrate_${JP}_smoke_*.{out,err}"
        exit 1
    fi
    if ! "$PY" scripts/rydberg_rate_collect.py --out_root "${OUT_ROOT}/_smoke" \
            --models ${MODELS%% *} --stride "$STRIDE"; then
        echo "$TAG ERROR: the collect failed on the smoke output"
        exit 1
    fi
    echo "$TAG smoke test passed"
fi

# ---- 1. cold: independent points, random re-initialisations -------------------
if [ "${SKIP_COLD:-0}" != "1" ]; then
    for pass in 1 2; do
        counts=$(query --count) || exit 1
        read -r nd total <<< "$counts"
        [ "$nd" -lt "$total" ] || break
        echo "$TAG stage 1 (cold), pass ${pass}: ${nd} / ${total} points done"
        run_array cold "${COLD_TIME:-08:00:00}" "$total" STAGE=cold
    done
    counts=$(query --count) || exit 1
    read -r nd total <<< "$counts"
    echo "$TAG cold: ${nd} / ${total} points done"
fi

# ---- 2. warm: sweeps along the grid lines -------------------------------------
if [ "${SKIP_WARM:-0}" != "1" ]; then
    for p in $(seq 1 "$WARM_PASSES"); do
        for attempt in 1 2; do
            counts=$(query --warm_count "$p") || exit 1
            read -r nd total <<< "$counts"
            [ "$nd" -lt "$total" ] || break
            echo "$TAG stage 2 (warm), pass ${p}, attempt ${attempt}: ${nd} / ${total} lines done"
            run_array "warm${p}" "${WARM_TIME:-12:00:00}" "$total" STAGE=warm WARM_PASS="$p"
        done
        counts=$(query --warm_count "$p") || exit 1
        read -r nd total <<< "$counts"
        echo "$TAG warm pass ${p}: ${nd} / ${total} lines done"
    done
fi

# ---- 3. collect: rate panels, gradient panels, slope jumps --------------------
if [ "${SKIP_PLOT:-0}" != "1" ]; then
    echo "$TAG stage 3: collect"
    collect || echo "$TAG warning: collect failed"
    echo "$TAG done: ${OUT_ROOT}/<model>_s${STRIDE}_rate_panels.{npz,png}, <model>_s${STRIDE}_rate_kinks.png"
fi

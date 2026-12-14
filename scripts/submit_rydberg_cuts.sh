#!/bin/bash
# ============================================================
#  d_ext 12 on cuts of the Rydberg-chain rate map (models ryd_V3, ryd_V10),
#  with d_ext 4 and 8 converged on the same points, to decide which sharp
#  changes of the rate survive a larger frame.  Default cuts, 86 points:
#      ryd_V3:delta=1  ryd_V10:delta=1  ryd_V10:delta=6     (against dephasing)
#      ryd_V3:gamma_phi=0  ryd_V10:gamma_phi=0              (against detuning)
#      ryd_V3:gamma_phi=1.6                                 (the wedge at Delta = V)
#
#  NEEDS the per-point folders of the first run
#  ($OUT_ROOT/ryd_V3_s2, $OUT_ROOT/ryd_V10_s2): their frames are the starts.
#
#    0.  smoke    one job: two points with budgets of seconds (every code
#                 path, and a check of the mirror map), then the collect on
#                 its output.  The arrays start only if it passes.
#    1.  refine   rounds at d_ext 4, then 8 (neighbours, mirror point, basin
#                 hopping), until PATIENCE (2) rounds in a row lower no point
#                 by more than MIN_GAIN, or N_REF rounds
#    2.  seed12   d_ext 12 from scratch at every cut point (d8 padded, clock
#                 ladders with 10 phases, random frames); resubmitted once if
#                 points are missing
#    3.  refine   rounds at d_ext 12, same stop rule
#    4.  collect  $OUT_ROOT/rydberg_cuts.{npz,png} and the tables in this log
#
#  Run on the login node (stages use sbatch --wait):
#      nohup bash scripts/submit_rydberg_cuts.sh > logs/submit_rydberg_cuts.log 2>&1 &
#
#  Knobs (env): CUTS, STRIDE (2), OUT_ROOT (results_rate_rydberg), JP (rydc;
#  jobs ${JP}_<stage>), N_TASKS (200), N_REF (8), MIN_GAIN (1e-3), PATIENCE
#  (2), FIRST_DEXTS ("4 8"), REF_TIME (01:30:00; d_ext 12: REF_TIME12
#  02:30:00), SEED_TIME (04:00:00), SKIP_SMOKE=1, SKIP_FIRST=1, SKIP_SEED=1,
#  SKIP_REF12=1, SKIP_PLOT=1, PY (.venv/bin/python), and every variable of
#  scripts/rydberg_cuts.slurm.sh.
# ============================================================
set -euo pipefail

cd "$(dirname "$0")/.."               # repo root
export OUT_ROOT="${OUT_ROOT:-results_rate_rydberg}"
export CUTS="${CUTS:-ryd_V3:delta=1 ryd_V10:delta=1 ryd_V10:delta=6 ryd_V3:gamma_phi=0 ryd_V10:gamma_phi=0 ryd_V3:gamma_phi=1.6}"
export STRIDE="${STRIDE:-2}"
JP="${JP:-rydc}"
N_TASKS="${N_TASKS:-200}"
N_REF="${N_REF:-8}"
MIN_GAIN="${MIN_GAIN:-1e-3}"
PATIENCE="${PATIENCE:-2}"
FIRST_DEXTS="${FIRST_DEXTS:-4 8}"
PY="${PY:-.venv/bin/python}"
TAG="[rydberg cuts]"
mkdir -p logs "$OUT_ROOT"

# a second driver on the same jobs would write the same files
if squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -qE "^${JP}_"; then
    echo "$TAG ERROR: ${JP}_* jobs are already queued (another driver running?)"
    exit 1
fi

collect() {
    "$PY" scripts/rydberg_cuts_collect.py --out_root "$OUT_ROOT" --cuts $CUTS \
        --stride "$STRIDE" "$@"
}

query() {         # query <collect option ...> -> its output (non-zero status if it fails)
    local out
    if ! out=$(collect "$@" 2>/dev/null) || [ -z "$out" ]; then
        echo "$TAG ERROR: collect $* failed (run it by hand to see why; PY=${PY})" >&2
        return 1
    fi
    echo "$out"
}

run_array() {     # run_array <stage name> <time> VAR=value ...   (blocks)
    local name="$1" time="$2" n
    shift 2
    n=$(( N_POINTS < N_TASKS ? N_POINTS : N_TASKS ))
    env N_CHUNKS="$n" "$@" sbatch --wait --job-name="${JP}_${name}" --time="$time" \
        --array="0-$(( n - 1 ))" scripts/rydberg_cuts.slurm.sh \
        || echo "$TAG warning: some ${JP}_${name} tasks failed; continuing"
}

refine_rounds() { # refine_rounds <d_ext> <time>: rounds until quiet
    local m="$1" time="$2" quiet=0 i r gain mx nf
    for i in $(seq 1 "$N_REF"); do
        r=$(query --last_round "$m") || exit 1
        r=$(( r + 1 ))
        if [ "$r" -gt 99 ]; then break; fi
        run_array "ref${m}" "$time" STAGE=refine D_EXT="$m" ROUND="$r"
        gain=$(query --round_gain "$m" "$r") || exit 1
        read -r mx nf <<< "$gain"
        echo "$TAG d_ext=${m} refine round ${r}: ${nf} point(s) lowered, largest drop ${mx}"
        if awk -v a="$mx" -v b="$MIN_GAIN" 'BEGIN { exit !(a > b) }'; then
            quiet=0
        else
            quiet=$(( quiet + 1 ))
        fi
        if [ "$quiet" -ge "$PATIENCE" ]; then
            echo "$TAG d_ext=${m}: ${quiet} quiet round(s) in a row -- stopping"
            break
        fi
    done
}

# ---- the first run's files must be there -----------------------------------------
counts=$(query --count_cold) || exit 1
read -r nd N_POINTS <<< "$counts"
echo "$TAG cuts: ${CUTS}"
echo "$TAG ${N_POINTS} cut points; first-run files at ${nd} of them; out ${OUT_ROOT}"
if [ "$nd" -lt "$N_POINTS" ]; then
    echo "$TAG ERROR: the per-point files of the first run are missing at $(( N_POINTS - nd ))" \
         "cut point(s) (${OUT_ROOT}/<model>_s${STRIDE}/pt_*.npz); they are the starts"
    exit 1
fi

# ---- 0. smoke test ------------------------------------------------------------
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
    echo "$TAG stage 0 (smoke test)"
    if ! env STAGE=smoke sbatch --wait --job-name="${JP}_smoke" --time=01:30:00 \
            --array=0-0 scripts/rydberg_cuts.slurm.sh; then
        echo "$TAG ERROR: the smoke test failed; see logs/rydcuts_${JP}_smoke_*.{out,err}"
        exit 1
    fi
    if ! "$PY" scripts/rydberg_cuts_collect.py --out_root "${OUT_ROOT}/_smoke" \
            --cuts ryd_V3:gamma_phi=0 --stride "$STRIDE"; then
        echo "$TAG ERROR: the collect failed on the smoke output"
        exit 1
    fi
    echo "$TAG smoke test passed"
fi

# ---- 1. converge d_ext 4 and 8 on the cuts --------------------------------------
if [ "${SKIP_FIRST:-0}" != "1" ]; then
    for m in $FIRST_DEXTS; do
        echo "$TAG stage 1: refine d_ext ${m}"
        refine_rounds "$m" "${REF_TIME:-01:30:00}"
    done
fi

# ---- 2. d_ext 12 from scratch ---------------------------------------------------
if [ "${SKIP_SEED:-0}" != "1" ]; then
    for pass in 1 2; do
        counts=$(query --count_seed) || exit 1
        read -r nd total <<< "$counts"
        [ "$nd" -lt "$total" ] || break
        echo "$TAG stage 2 (seed12), pass ${pass}: ${nd} / ${total} points done"
        run_array seed12 "${SEED_TIME:-04:00:00}" STAGE=seed12
    done
    counts=$(query --count_seed) || exit 1
    read -r nd total <<< "$counts"
    echo "$TAG seed12: ${nd} / ${total} points done"
fi

# ---- 3. converge d_ext 12 --------------------------------------------------------
if [ "${SKIP_REF12:-0}" != "1" ]; then
    echo "$TAG stage 3: refine d_ext 12"
    refine_rounds 12 "${REF_TIME12:-02:30:00}"
fi

# ---- 4. collect ------------------------------------------------------------------
if [ "${SKIP_PLOT:-0}" != "1" ]; then
    echo "$TAG stage 4: collect"
    collect || echo "$TAG warning: collect failed"
    echo "$TAG done: ${OUT_ROOT}/rydberg_cuts.{npz,png}"
fi

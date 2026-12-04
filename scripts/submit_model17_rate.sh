#!/bin/bash
# ============================================================
#  model17 = the dissipative Ising model of arXiv:1606.08863
#  (H = Delta sum sigma_z - J sum sigma_x sigma_x, decay sqrt(gamma) sigma_-):
#  framability rates at d_ext 4, 6, 8 on the full grid g = gamma/zJ 0..8
#  (step 0.2) x d = Delta/zJ 0..1.2 (step 0.05), 1025 points, to compare the
#  rate-0 line with the mean-field FM/PM boundary g^2 = 16 d (1 - d) and the
#  paper's tricritical points.
#
#  Tracks (TRACKS, default "real complex"; run side by side, each stage waits
#  for both; the complex track seeds from the real one wherever it exists):
#      real     Hermitian frames      -> $OUT_ROOT/model17_real/
#      complex  non-Hermitian frames  -> $OUT_ROOT/model17/
#
#    1.  seed     floor, Pauli, stabilizer-3, rescaled Pauli, d_ext 4 (DE),
#                 6 and 8 (multistart); resubmitted once if a wall-time kill
#                 left points out
#    2.  refine   rounds at d_ext 4, 6, then 8 (neighbour transfer + basin
#                 hopping), per track until PATIENCE (2) rounds in a row bring
#                 no new rate-0 point and no drop above MIN_GAIN, or N_REF
#                 rounds per d_ext
#    3.  collect  $OUT_ROOT/model17_rate_panels.{npz,png} and the zero edge per
#                 Delta/zJ next to the mean-field boundary, in this log
#
#  Run on the login node (stages use sbatch --wait):
#      nohup bash scripts/submit_model17_rate.sh > logs/submit_model17_rate.log 2>&1 &
#
#  Knobs (env): TRACKS ("real complex"), JP (m17; jobs ${JP}r_<stage> /
#  ${JP}c_<stage>), OUT_ROOT (results_rate_model17), N_TASKS (200 per track),
#  REFINE_DEXTS ("4 6 8"), N_REF (8), MIN_GAIN (1e-3), PATIENCE (2),
#  SEED_TIME (12:00:00), REF_TIME (06:00:00), SKIP_SEED=1, SKIP_REF=1,
#  SKIP_PLOT=1, PY (.venv/bin/python), and every variable of
#  scripts/model17_rate.slurm.sh.
# ============================================================
set -euo pipefail

cd "$(dirname "$0")/.."               # repo root
export OUT_ROOT="${OUT_ROOT:-results_rate_model17}"
TRACKS="${TRACKS:-real complex}"
JP="${JP:-m17}"
N_TASKS="${N_TASKS:-200}"
REFINE_DEXTS="${REFINE_DEXTS:-4 6 8}"
N_REF="${N_REF:-8}"
MIN_GAIN="${MIN_GAIN:-1e-3}"
PATIENCE="${PATIENCE:-2}"
PY="${PY:-.venv/bin/python}"
TAG="[model17]"
mkdir -p logs "$OUT_ROOT"

for tr in $TRACKS; do
    case "$tr" in real|complex) ;; *) echo "$TAG ERROR: unknown track ${tr}"; exit 1 ;; esac
done

# a second driver on the same jobs would write the same files
if squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -qE "^${JP}[rc]_"; then
    echo "$TAG ERROR: ${JP}r_* / ${JP}c_* jobs are already queued (another driver running?)"
    exit 1
fi

collect() { "$PY" scripts/model17_rate_collect.py --out_root "$OUT_ROOT" "$@"; }

count() {         # count <track> -> "done total" ("0 1" if the query fails)
    local out; out=$(collect --frames "$1" --count 2>/dev/null || true)
    [ -n "$out" ] && echo "$out" || echo "0 1"
}

jp_of() { if [ "$1" = real ]; then echo "${JP}r"; else echo "${JP}c"; fi; }

run_array() {     # run_array <track> <stage name> <time> VAR=value ...   (blocks)
    local tr="$1" name="$2" time="$3" nd total n
    shift 3
    read -r nd total < <(count "$tr")
    n=$(( total < N_TASKS ? total : N_TASKS ))
    env FRAMES="$tr" N_CHUNKS="$n" "$@" sbatch --wait --job-name="$(jp_of "$tr")_${name}" \
        --time="$time" --array="0-$(( n - 1 ))" scripts/model17_rate.slurm.sh \
        || echo "$TAG warning: some $(jp_of "$tr")_${name} tasks failed; continuing"
}

run_tracks() {    # run_tracks "<tracks>" <stage name> <time> VAR=value ...
    local trs="$1" tr p pids=()
    shift
    [ -n "${trs// /}" ] || return 0
    for tr in $trs; do
        run_array "$tr" "$@" &
        pids+=("$!")
    done
    for p in "${pids[@]}"; do wait "$p" || true; done
}

pending() {       # the tracks with seed points still missing
    local tr d t out=""
    for tr in $TRACKS; do
        read -r d t < <(count "$tr")
        if [ "$d" -lt "$t" ]; then out="$out $tr"; fi
    done
    echo $out
}

echo "$TAG tracks: ${TRACKS}; out ${OUT_ROOT}; up to ${N_TASKS} tasks per track"

# ---- 1. seed: d_ext 4 / 6 / 8 --------------------------------------------------
if [ "${SKIP_SEED:-0}" != "1" ]; then
    for pass in 1 2; do
        todo=$(pending)
        [ -n "$todo" ] || break
        echo "$TAG stage 1 (seed), pass ${pass}: tracks ${todo}"
        run_tracks "$todo" seed "${SEED_TIME:-12:00:00}" STAGE=seed
        for tr in $TRACKS; do
            read -r d t < <(count "$tr")
            echo "$TAG   ${tr}: ${d} / ${t} points seeded"
        done
    done
fi

# ---- 2. refine rounds ---------------------------------------------------------
declare -A NEXT QUIET
if [ "${SKIP_REF:-0}" != "1" ]; then
    for m in $REFINE_DEXTS; do
        active=""
        for tr in $TRACKS; do
            NEXT[$tr]=$(( $(collect --frames "$tr" --last_round "$m") + 1 ))
            QUIET[$tr]=0
            if [ "${NEXT[$tr]}" -le 99 ]; then active="$active $tr"; fi
        done
        for i in $(seq 1 "$N_REF"); do
            [ -n "${active// /}" ] || break
            pids=()
            for tr in $active; do
                run_array "$tr" "ref${m}" "${REF_TIME:-06:00:00}" STAGE=refine \
                    D_EXT="$m" ROUND="${NEXT[$tr]}" &
                pids+=("$!")
            done
            for p in "${pids[@]}"; do wait "$p" || true; done
            still=""
            for tr in $active; do
                r="${NEXT[$tr]}"
                read -r mx nz nf < <(collect --frames "$tr" --round_gain "$m" "$r" \
                                     || echo "nan 0 0")
                echo "$TAG ${tr} d_ext=${m} refine round ${r}: ${nf} file(s)," \
                     "largest drop ${mx}, ${nz} new rate-0 point(s)"
                NEXT[$tr]=$(( r + 1 ))
                if [ "$nz" -gt 0 ] || awk -v a="$mx" -v b="$MIN_GAIN" 'BEGIN { exit !(a > b) }'; then
                    QUIET[$tr]=0
                else
                    QUIET[$tr]=$(( ${QUIET[$tr]} + 1 ))
                fi
                if [ "${QUIET[$tr]}" -ge "$PATIENCE" ]; then
                    echo "$TAG ${tr} d_ext=${m}: ${QUIET[$tr]} quiet round(s) in a row -- stopping"
                elif [ "${NEXT[$tr]}" -le 99 ]; then
                    still="$still $tr"
                fi
            done
            active="$still"
        done
    done
fi

# ---- 3. collect: panels, zero edges vs mean field ------------------------------
if [ "${SKIP_PLOT:-0}" != "1" ]; then
    echo "$TAG stage 3: collect"
    collect || echo "$TAG warning: collect failed"
    echo "$TAG done: ${OUT_ROOT}/model17_rate_panels.{npz,png}"
fi

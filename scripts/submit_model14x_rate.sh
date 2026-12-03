#!/bin/bash
# ============================================================
#  model14x: model14 (1D transverse-field Ising chain J ZZ + h X with S^-
#  decay and NO dephasing) with gamma_1 extended to 16, to find out whether a
#  zero-rate line exists at h > 0.  The Pauli frame has none there: its
#  Z(x)Z column costs 2h at every gamma_1.  On the old grid (gamma_1 <= 3)
#  the optimized rates are still falling at the edge.
#
#  Two tracks side by side, with the same stages and budgets
#  (scripts/rate_complex.slurm.sh with FRAMES=real / complex):
#      real     Hermitian frames      -> $OUT_ROOT/model14x_s<STRIDE>_real/
#      complex  non-Hermitian frames  -> $OUT_ROOT/model14x_s<STRIDE>/
#  The complex track also starts from the real track's frames (seed / d12 /
#  refine).  Arrays of the two tracks run at the same time; each stage
#  waits for both.
#
#  PHASE=cut (default): only h = CUT_H (0.4), 41 points per track (41 tasks
#      each).  Decide from its zero edges whether the panel is worth it.
#  PHASE=panel: every point, 41 x 7 at stride 2 (gamma_1 0..16 step 0.4,
#      h 0..1.2 step 0.2), N_TASKS per track; the cut's points are skipped
#      (finished work is never redone, round numbers continue from the disk).
#
#    0.  import   the complex model14 run ($SRC_MODEL14) is copied into
#                 model14x_s<STRIDE> (same points for gamma_1 <= 2.8; files
#                 that already exist are left alone)
#    1.  seed     Pauli, stabilizer-3, d_ext 4 (DE) and 8 (multistart);
#                 resubmitted once if a wall-time kill left points out
#    1b. recert   complex track: re-certify imported frames stored with rate inf
#    2.  d12      d_ext 12; resubmitted once
#    3.  refine   rounds at d_ext 8, then 12 (neighbour transfer + basin
#                 hopping), per track until PATIENCE (2) rounds in a row bring no
#                 new rate-0 point and no drop above MIN_GAIN, or N_REF8 /
#                 N_REF12 rounds
#    4.  collect  cut:   $OUT_ROOT/model14x_cut_h<CUT_H>.png, model14x_cut_rate.npz
#                 panel: $OUT_ROOT/model14x_complex_rate_panels.{npz,png}
#                 and in both cases the zero edge per h, in this log
#
#  Run on the login node (stages use sbatch --wait):
#      nohup bash scripts/submit_model14x_rate.sh > logs/submit_model14x_cut.log 2>&1 &
#      PHASE=panel nohup bash scripts/submit_model14x_rate.sh \
#          > logs/submit_model14x_panel.log 2>&1 &
#
#  Knobs (env): PHASE (cut), CUT_H ("0.4"; several values allowed), TRACKS
#  ("real complex"), JP (m14x; jobs are ${JP}r_<stage> and ${JP}c_<stage>),
#  STRIDE (2), OUT_ROOT (results_rate_complex), SRC_MODEL14
#  ($OUT_ROOT/model14_s$STRIDE), N_TASKS (100 per track), REFINE_DEXTS
#  ("8 12"), N_REF8 (6), N_REF12 (4), MIN_GAIN (1e-3), PATIENCE (2),
#  SEED_TIME (12:00:00), RECERT_TIME (01:00:00), D12_TIME (08:00:00),
#  REF_TIME (06:00:00), SKIP_SEED=1, SKIP_RECERT=1, SKIP_D12=1, SKIP_REF=1,
#  SKIP_PLOT=1, PY (.venv/bin/python), and every variable of
#  scripts/rate_complex.slurm.sh.
# ============================================================
set -euo pipefail

cd "$(dirname "$0")/.."               # repo root
PHASE="${PHASE:-cut}"
CUT_H="${CUT_H:-0.4}"
case "$PHASE" in
    cut)   export P2_ONLY="$CUT_H" ;;
    panel) export P2_ONLY="" ;;
    *)     echo "[model14x] ERROR: PHASE=${PHASE} (cut | panel)"; exit 1 ;;
esac
export MODELS=model14x
export STRIDE="${STRIDE:-2}"
export OUT_ROOT="${OUT_ROOT:-results_rate_complex}"
export OLD_ROOTS="${OLD_ROOTS:-}"
TRACKS="${TRACKS:-real complex}"
JP="${JP:-m14x}"
SRC_MODEL14="${SRC_MODEL14:-${OUT_ROOT}/model14_s${STRIDE}}"
N_TASKS="${N_TASKS:-100}"
REFINE_DEXTS="${REFINE_DEXTS:-8 12}"
N_REF8="${N_REF8:-6}"
N_REF12="${N_REF12:-4}"
MIN_GAIN="${MIN_GAIN:-1e-3}"
PATIENCE="${PATIENCE:-2}"
PY="${PY:-.venv/bin/python}"
TAG="[model14x ${PHASE}]"
mkdir -p logs "$OUT_ROOT"

for tr in $TRACKS; do
    case "$tr" in real|complex) ;; *) echo "$TAG ERROR: unknown track ${tr}"; exit 1 ;; esac
done

# a second driver on the same jobs would write the same files
if squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -qE "^${JP}[rc]_"; then
    echo "$TAG ERROR: ${JP}r_* / ${JP}c_* jobs are already queued (another driver running?)"
    exit 1
fi

collect() { "$PY" scripts/rate_complex_collect.py --models model14x --stride "$STRIDE" \
                --out_root "$OUT_ROOT" --p2_only $P2_ONLY "$@"; }

count() {         # count <track> seed|d12 -> "done total" ("0 1" if the query fails)
    local out; out=$(collect --frames "$1" --count "$2" 2>/dev/null || true)
    [ -n "$out" ] && echo "$out" || echo "0 1"
}

jp_of() { if [ "$1" = real ]; then echo "${JP}r"; else echo "${JP}c"; fi; }

run_array() {     # run_array <track> <stage name> <time> VAR=value ...   (blocks)
    local tr="$1" name="$2" time="$3" nd total n
    shift 3
    read -r nd total < <(count "$tr" seed)
    n=$(( total < N_TASKS ? total : N_TASKS ))
    env FRAMES="$tr" N_CHUNKS="$n" "$@" sbatch --wait --job-name="$(jp_of "$tr")_${name}" \
        --time="$time" --array="0-$(( n - 1 ))" scripts/rate_complex.slurm.sh \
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

pending() {       # pending seed|d12 -> the tracks with points still missing
    local tr d t out=""
    for tr in $TRACKS; do
        read -r d t < <(count "$tr" "$1")
        if [ "$d" -lt "$t" ]; then out="$out $tr"; fi
    done
    echo $out
}

echo "$TAG tracks: ${TRACKS}; stride ${STRIDE}; out ${OUT_ROOT};" \
     "h: ${P2_ONLY:-all}; up to ${N_TASKS} tasks per track"

# ---- 0. import the complex model14 run (gamma_1 <= 2.8) ----------------------
DST="${OUT_ROOT}/model14x_s${STRIDE}"
if [[ " $TRACKS " == *" complex "* ]] && [ -d "$SRC_MODEL14" ]; then
    mkdir -p "$DST"
    n=0
    for f in "$SRC_MODEL14"/pt_*.npz; do
        [ -e "$f" ] || continue
        case "$f" in *.tmp.npz) continue ;; esac
        b=$(basename "$f")
        if [ ! -e "$DST/$b" ]; then cp -p "$f" "$DST/$b"; n=$(( n + 1 )); fi
    done
    echo "$TAG stage 0: ${n} new file(s) imported from ${SRC_MODEL14}"
else
    echo "$TAG stage 0: nothing imported (${SRC_MODEL14} missing or complex track off)"
fi

# ---- 1. seed: d_ext 4 / 8 ----------------------------------------------------
if [ "${SKIP_SEED:-0}" != "1" ]; then
    for attempt in 1 2; do
        todo=$(pending seed)
        [ -n "$todo" ] || break
        echo "$TAG stage 1 (pass ${attempt}): seed, tracks: ${todo}"
        run_tracks "$todo" seed "${SEED_TIME:-12:00:00}" STAGE=seed
    done
fi
for tr in $TRACKS; do
    read -r d t < <(count "$tr" seed)
    echo "$TAG stage 1: ${tr} track ${d}/${t} points seeded"
done

# ---- 1b. re-certify imported frames stored with rate inf ---------------------
if [[ " $TRACKS " == *" complex "* ]] && [ "${SKIP_RECERT:-0}" != "1" ]; then
    echo "$TAG stage 1b: re-certify complex-track frames stored with rate inf"
    run_array complex recert "${RECERT_TIME:-01:00:00}" STAGE=recert
fi

# ---- 2. d_ext 12 -------------------------------------------------------------
if [ "${SKIP_D12:-0}" != "1" ]; then
    for attempt in 1 2; do
        todo=$(pending d12)
        [ -n "$todo" ] || break
        echo "$TAG stage 2 (pass ${attempt}): d_ext=12, tracks: ${todo}"
        run_tracks "$todo" d12 "${D12_TIME:-08:00:00}" STAGE=d12
    done
fi
for tr in $TRACKS; do
    read -r d t < <(count "$tr" d12)
    echo "$TAG stage 2: ${tr} track ${d}/${t} d_ext=12 points"
done

# ---- 3. refine rounds per d_ext, both tracks per round -----------------------
declare -A NEXT QUIET
if [ "${SKIP_REF:-0}" != "1" ]; then
    for m in $REFINE_DEXTS; do
        if [ "$m" = 8 ]; then nref="$N_REF8"; else nref="$N_REF12"; fi
        active=""
        for tr in $TRACKS; do
            NEXT[$tr]=$(( $(collect --frames "$tr" --last_round "$m") + 1 ))
            QUIET[$tr]=0
            if [ "${NEXT[$tr]}" -le 99 ]; then active="$active $tr"; fi
        done
        for i in $(seq 1 "$nref"); do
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

# ---- 4. collect: cut plot / panels and the zero edges ------------------------
if [ "${SKIP_PLOT:-0}" != "1" ]; then
    echo "$TAG stage 4: collect"
    collect --edges || echo "$TAG warning: collect failed"
    if [ "$PHASE" = cut ]; then
        echo "$TAG done: ${OUT_ROOT}/model14x_cut_h*.png, ${OUT_ROOT}/model14x_cut_rate.npz"
    else
        echo "$TAG done: ${OUT_ROOT}/model14x_complex_rate_panels.{npz,png}"
    fi
fi

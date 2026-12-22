#!/bin/bash
# ============================================================
#  SLURM control job (one task) for the dependency-chained trace runs
#  (scripts/submit_rydberg_trace_rows.sh, scripts/submit_model17_trace.sh).
#  Everything that used to run in a driver loop on the login node runs here.
#
#    STAGE=gate D_EXT=m ROUND=r   after a refine round: largest drop of round r
#                                 at d_ext m (collect --round_gain); a drop
#                                 <= MIN_GAIN counts as quiet, else the count
#                                 resets; PATIENCE quiet rounds in a row write
#                                 $STATE/stop_d<m>, which makes the later
#                                 rounds of that d_ext exit at once
#    STAGE=count                  log the seeded / total points (collect --count)
#    STAGE=smoke_collect          the collect on $SMOKE_ROOT (must succeed: the
#                                 arrays depend on it with afterok)
#    STAGE=collect                final collect; first copies the previous
#                                 outputs listed in KEEP to before_<name>
#                                 (never overwriting an existing copy)
#
#  Env set by the submit script: COLLECT (collect script), CARGS (its grid
#  arguments), STATE (run folder: progress.log, quiet_d<m>, stop_d<m>),
#  SMOKE_ROOT, MIN_GAIN, PATIENCE, KEEP (optional), TAG.
# ============================================================

#SBATCH --job-name=trace_ctl
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/tracectl_%x_%j.out
#SBATCH --error=logs/tracectl_%x_%j.err

STAGE=${STAGE:?set STAGE (gate | count | smoke_collect | collect)}
COLLECT=${COLLECT:?set COLLECT (collect script)}
CARGS=${CARGS:-}
STATE=${STATE:?set STATE (run folder)}
MIN_GAIN=${MIN_GAIN:-1e-3}
PATIENCE=${PATIENCE:-2}
TAG=${TAG:-[trace]}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
mkdir -p "$STATE"
log() { echo "$TAG $*"; echo "$(date '+%F %T') $TAG $*" >> "${STATE}/progress.log"; }

case "$STAGE" in
gate)
    D_EXT=${D_EXT:?}; ROUND=${ROUND:?}
    if [ -f "${STATE}/stop_d${D_EXT}" ]; then
        log "d_ext=${D_EXT} round ${ROUND}: skipped (already stopped)"
        exit 0
    fi
    out=$(python "$COLLECT" $CARGS --round_gain "$D_EXT" "$ROUND") || { log "gate: collect failed"; exit 1; }
    read -r mx nf <<< "$(echo "$out" | tail -1)"
    q=$(cat "${STATE}/quiet_d${D_EXT}" 2> /dev/null || echo 0)
    if awk -v a="$mx" -v b="$MIN_GAIN" 'BEGIN { exit !(a > b) }'; then q=0; else q=$(( q + 1 )); fi
    echo "$q" > "${STATE}/quiet_d${D_EXT}"
    log "d_ext=${D_EXT} round ${ROUND}: ${nf} point(s) lowered, largest drop ${mx}; quiet rounds ${q}"
    if [ "$q" -ge "$PATIENCE" ]; then
        touch "${STATE}/stop_d${D_EXT}"
        log "d_ext=${D_EXT}: ${q} quiet round(s) in a row -- later rounds skipped"
    fi
    ;;
count)
    out=$(python "$COLLECT" $CARGS --count) || { log "count: collect failed"; exit 1; }
    log "seeded / total points: ${out}"
    ;;
smoke_collect)
    SMOKE_ROOT=${SMOKE_ROOT:?}
    python "$COLLECT" $CARGS --out_root "$SMOKE_ROOT" || { log "smoke collect FAILED"; exit 1; }
    log "smoke collect passed (${SMOKE_ROOT})"
    ;;
collect)
    for f in ${KEEP:-}; do
        if [ -f "$f" ]; then cp -pn "$f" "$(dirname "$f")/before_$(basename "$f")"; fi
    done
    python "$COLLECT" $CARGS || { log "final collect FAILED"; exit 1; }
    log "final collect done"
    ;;
*)
    echo "$TAG unknown STAGE ${STAGE}"; exit 1 ;;
esac

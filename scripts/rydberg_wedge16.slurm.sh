#!/bin/bash
# ============================================================
#  SLURM job array: wedge map of the Rydberg-chain rate
#  (scripts/rydberg_wedge_worker.py; sets V3, V1p5, V6, x = V - Delta = 0 .. 3).
#  d_ext 16 on 16 points (set V3, gamma_phi 0.9 .. 1.2, x = 0, 1, 2, 3), one per task: STAGE=seed (up to 4 h), STAGE=refine ROUND=r (up to 2 h; exits at once if $STATE/stop_d16 exists), STAGE=smoke (budgets of seconds into $SMOKE_ROOT, d8 + d12 + d16; submit with --array=0-0).
#  Starts: the earlier trace run $TRACE_ROOT/trace_V3/ (read only).
#  Submitted by scripts/submit_rydberg_wedge.sh (dependency chain, Sheldon gate).
#  Output: $OUT_ROOT/wedge_<set>/pt_<ix>_<ir>_{seed_d16,ref_d16_r<NN>}.npz
# ============================================================

#SBATCH --job-name=rydw
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=05:15:00
#SBATCH --array=0-15
#SBATCH --output=logs/rydw_%x_%A_%a.out
#SBATCH --error=logs/rydw_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (seed | refine | smoke)}
OUT_ROOT=${OUT_ROOT:-results_rate_rydberg}
TRACE_ROOT=${TRACE_ROOT:-results_rate_rydberg}
SMOKE_ROOT=${SMOKE_ROOT:-${OUT_ROOT}/_smoke_wedge}
N16=${N16:-16}                        # must match the --array size
SEED=${SEED:-0}
ROUND=${ROUND:-1}
STATE=${STATE:-}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="[rydberg wedge]"

if [ "$STAGE" = "smoke" ]; then
    echo "$TAG smoke test into ${SMOKE_ROOT}"
    python scripts/rydberg_wedge_worker.py --smoke --out_root "$SMOKE_ROOT" \
        --trace_root "$TRACE_ROOT" --seed "$SEED"
    rc=$?
    echo "$TAG smoke test: exit code ${rc}"
    exit "$rc"
fi

if [ "$STAGE" = "refine" ] && [ -n "$STATE" ] && [ -f "${STATE}/stop_d16" ]; then
    echo "$TAG d16 round ${ROUND}: stopped by the gate; nothing to do"
    exit 0
fi

echo "$TAG ${STAGE} d16 (round ${ROUND}), chunk ${TASK}/${N16}: starting"
python scripts/rydberg_wedge_worker.py --stage "$STAGE" --d_ext 16 --round "$ROUND" \
    --out_root "$OUT_ROOT" --trace_root "$TRACE_ROOT" \
    --task_id "$TASK" --n_chunks "$N16" --seed "$SEED"
echo "$TAG ${STAGE} d16 chunk ${TASK}: done"

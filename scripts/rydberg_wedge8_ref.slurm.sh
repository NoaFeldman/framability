#!/bin/bash
# ============================================================
#  SLURM job array: wedge map of the Rydberg-chain rate
#  (scripts/rydberg_wedge_worker.py; sets V3, V1p5, V6, x = V - Delta = 0 .. 3).
#  One d_ext 8 refine round (ROUND=r): 350 points, 2 per task, up to 20 min per point.  Exits at once if the gate job wrote $STATE/stop_d8.
#  Starts: the earlier trace run $TRACE_ROOT/trace_V3/ (read only).
#  Submitted by scripts/submit_rydberg_wedge.sh (dependency chain, Sheldon gate).
#  Output: $OUT_ROOT/wedge_<set>/pt_<ix>_<ir>_ref_d8_r<NN>.npz
# ============================================================

#SBATCH --job-name=rydw
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:15:00
#SBATCH --array=0-174
#SBATCH --output=logs/rydw_%x_%A_%a.out
#SBATCH --error=logs/rydw_%x_%A_%a.err

OUT_ROOT=${OUT_ROOT:-results_rate_rydberg}
TRACE_ROOT=${TRACE_ROOT:-results_rate_rydberg}
N8=${N8:-175}                         # must match the --array size
SEED=${SEED:-1}
ROUND=${ROUND:?set ROUND}
STATE=${STATE:-}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TAG="[rydberg wedge]"

if [ -n "$STATE" ] && [ -f "${STATE}/stop_d8" ]; then
    echo "$TAG d8 round ${ROUND}: stopped by the gate; nothing to do"
    exit 0
fi

echo "$TAG refine d8 round ${ROUND}, chunk ${TASK}/${N8}: starting"
python scripts/rydberg_wedge_worker.py --stage refine --d_ext 8 --round "$ROUND" \
    --out_root "$OUT_ROOT" --trace_root "$TRACE_ROOT" \
    --task_id "$TASK" --n_chunks "$N8" --seed "$SEED"
echo "$TAG refine d8 chunk ${TASK}: done"

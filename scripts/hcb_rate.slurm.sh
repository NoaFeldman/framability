#!/bin/bash
# ============================================================
#  SLURM job array: first framability-rate map of the driven-dissipative
#  Bose-Hubbard lattice in the hard-core limit (model hcb_g01: hopping J,
#  detuning Delta, drive Omega, loss gamma; axes d = Delta/zJ, w = Omega/zJ at
#  gamma/zJ = 0.1, any lattice) at d_ext 4 and 8, complex frames,
#  D = S (x) S.  Grid at stride 2: d in -1.6..1.6 step 0.1 (33) x w in 0..2
#  step 0.1 (21) = 693 points.  The worker is the model-generic
#  scripts/rydberg_rate_worker.py.
#
#    STAGE=cold    693 points over N_CHUNKS tasks (task t takes points t,
#                  t + N_CHUNKS, ...): fixed frames, d4 (DE), d8 (library
#                  starts + N_RANDOM random frames).  ~47 min per point
#                  (XYZ timings), <= 4 points per task at 200 tasks
#    STAGE=warm    one grid line per task (54 lines: 21 rows of 33 points +
#                  33 columns of 21 points), swept forward and backward with
#                  warm starts; killed sweeps resume
#    STAGE=smoke   two points and one sweep with budgets of seconds, into
#                  $SMOKE_ROOT (submit with --array=0-0)
#
#  Submitted by scripts/submit_hcb_rate.sh (dependency chain, Sheldon gate).
#  Output: $OUT_ROOT/<model>_s2/pt_<ix>_<iy>[_warm<p>_d<m>_<line>].npz
# ============================================================

#SBATCH --job-name=hcb_rate
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=12:00:00
#SBATCH --array=0-199
#SBATCH --output=logs/hcbrate_%x_%A_%a.out
#SBATCH --error=logs/hcbrate_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (cold | warm | smoke)}
OUT_ROOT=${OUT_ROOT:-results_rate_hcb}
SMOKE_ROOT=${SMOKE_ROOT:-${OUT_ROOT}/_smoke}
MODELS=${MODELS:-"hcb_g01"}
STRIDE=${STRIDE:-2}
N_CHUNKS=${N_CHUNKS:-200}             # must match the --array size
SEED=${SEED:-0}
WARM_PASS=${WARM_PASS:-1}
MAX_SECONDS8=${MAX_SECONDS8:-3000}
MAX_SECONDS_WARM=${MAX_SECONDS_WARM:-600}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

if [ "$STAGE" = "smoke" ]; then
    echo "[hcb] smoke test into ${SMOKE_ROOT}"
    python scripts/rydberg_rate_worker.py --smoke \
        --out_root "$SMOKE_ROOT" --models $MODELS --stride "$STRIDE" --seed "$SEED"
    rc=$?
    echo "[hcb] smoke test: exit code ${rc}"
    exit "$rc"
fi

echo "[hcb] stage ${STAGE} (pass ${WARM_PASS}), chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/rydberg_rate_worker.py \
    --stage            "$STAGE" \
    --out_root         "$OUT_ROOT" \
    --models           $MODELS \
    --stride           "$STRIDE" \
    --task_id          "$TASK" \
    --n_chunks         "$N_CHUNKS" \
    --seed             "$SEED" \
    --warm_pass        "$WARM_PASS" \
    --max_seconds8     "$MAX_SECONDS8" \
    --max_seconds_warm "$MAX_SECONDS_WARM"
echo "[hcb] stage ${STAGE} (pass ${WARM_PASS}), chunk ${TASK}: done"

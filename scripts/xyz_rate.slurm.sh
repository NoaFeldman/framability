#!/bin/bash
# ============================================================
#  SLURM job array: first framability-rate map of the dissipative XYZ model
#  (models xyz_g025, xyz_g1: H = sum Jx XX + Jy YY + Jz ZZ, decay gamma,
#  Jz = 1, g = gamma/z = 0.25 / 1, any lattice) at d_ext 4 and 8, complex
#  frames, D = S (x) S.  Grid at stride 2: Jx, Jy in 0..2 step 0.1 = 441
#  points per model, 882 in all.  The worker is the model-generic
#  scripts/rydberg_rate_worker.py.
#
#    STAGE=cold    882 points over N_CHUNKS tasks (task t takes points t,
#                  t + N_CHUNKS, ...): fixed frames, d4 (DE), d8 (library
#                  starts + N_RANDOM random frames).  ~47 min per point
#                  (Rydberg timings), <= 5 points per task at 200 tasks
#    STAGE=warm    one grid line per task (84 lines: 21 rows + 21 columns
#                  per model, 21 points each), swept forward and backward
#                  with warm starts; killed sweeps resume
#    STAGE=smoke   two points and one sweep with budgets of seconds, into
#                  $SMOKE_ROOT (submit with --array=0-0)
#
#  Submitted by scripts/submit_xyz_rate.sh (dependency chain, Sheldon gate).
#  Output: $OUT_ROOT/<model>_s2/pt_<ix>_<iy>[_warm<p>_d<m>_<line>].npz
# ============================================================

#SBATCH --job-name=xyz_rate
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-199
#SBATCH --output=logs/xyzrate_%x_%A_%a.out
#SBATCH --error=logs/xyzrate_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (cold | warm | smoke)}
OUT_ROOT=${OUT_ROOT:-results_rate_xyz}
SMOKE_ROOT=${SMOKE_ROOT:-${OUT_ROOT}/_smoke}
MODELS=${MODELS:-"xyz_g025 xyz_g1"}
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
    echo "[xyz] smoke test into ${SMOKE_ROOT}"
    python scripts/rydberg_rate_worker.py --smoke \
        --out_root "$SMOKE_ROOT" --models $MODELS --stride "$STRIDE" --seed "$SEED"
    rc=$?
    echo "[xyz] smoke test: exit code ${rc}"
    exit "$rc"
fi

echo "[xyz] stage ${STAGE} (pass ${WARM_PASS}), chunk ${TASK}/${N_CHUNKS}: starting"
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
echo "[xyz] stage ${STAGE} (pass ${WARM_PASS}), chunk ${TASK}: done"

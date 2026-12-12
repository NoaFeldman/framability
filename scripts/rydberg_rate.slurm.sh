#!/bin/bash
# ============================================================
#  SLURM job array: INITIAL framability rates of the Rydberg chain with Z
#  dephasing (models ryd_V3, ryd_V10) at d_ext 4 and 8, complex frames,
#  scripts/rydberg_rate_worker.py.  Grid at stride 2: Delta -2..8 step 0.5 x
#  gamma_phi 0..1.6 step 0.2 = 189 points per V, 378 in all.
#
#    STAGE=cold    one flat list of 378 points over N_CHUNKS tasks (task t
#                  takes points t, t + N_CHUNKS, ...): fixed frames, d4 (DE),
#                  d8 (library starts + N_RANDOM random frames)
#    STAGE=warm    one grid line per task (60 lines: 9 rows + 21 columns per
#                  V), swept forward and backward with warm starts;
#                  WARM_PASS=p names the pass
#    STAGE=smoke   two points and one sweep with budgets of seconds, into
#                  $OUT_ROOT/_smoke (submit with --array=0-0)
#
#  Driven by scripts/submit_rydberg_rate.sh; by hand, e.g.
#      mkdir -p logs
#      STAGE=cold sbatch scripts/rydberg_rate.slurm.sh
#      STAGE=warm N_CHUNKS=60 sbatch --array=0-59 scripts/rydberg_rate.slurm.sh
#
#  Output: $OUT_ROOT/<model>_s<stride>/pt_<ix>_<iy>[_warm<p>_d<m>_<line>].npz
#  Finished points and lines are skipped and killed sweeps resume, so
#  resubmitting a stage fills holes.
# ============================================================

#SBATCH --job-name=ryd_rate
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-199
#SBATCH --output=logs/rydrate_%x_%A_%a.out
#SBATCH --error=logs/rydrate_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (cold | warm | smoke)}
OUT_ROOT=${OUT_ROOT:-results_rate_rydberg}
MODELS=${MODELS:-"ryd_V3 ryd_V10"}
STRIDE=${STRIDE:-2}
N_CHUNKS=${N_CHUNKS:-200}             # must match the --array size
SEED=${SEED:-0}
# cold stage, d4
DE_POPSIZE4=${DE_POPSIZE4:-24}
DE_MAXITER4=${DE_MAXITER4:-300}
NM_MAXFEV4=${NM_MAXFEV4:-20000}
# cold stage, d8 (and the polishes of the warm stage)
N_STARTS=${N_STARTS:-3}
N_KICKS=${N_KICKS:-2}
KICK0=${KICK0:-0.05}
BUNDLE_ITERS=${BUNDLE_ITERS:-60}
NM_MAXFEV=${NM_MAXFEV:-400}
N_RANDOM=${N_RANDOM:-6}
BUNDLE_ITERS_RANDOM=${BUNDLE_ITERS_RANDOM:-80}
MAX_SECONDS8=${MAX_SECONDS8:-3000}
DET_SHARE=${DET_SHARE:-0.5}
# warm stage
WARM_PASS=${WARM_PASS:-1}
NM_MAXFEV_WARM4=${NM_MAXFEV_WARM4:-4000}
MAX_SECONDS_WARM=${MAX_SECONDS_WARM:-600}
MIN_GAIN=${MIN_GAIN:-1e-6}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

if [ "$STAGE" = "smoke" ]; then
    echo "[rydberg] smoke test into ${OUT_ROOT}/_smoke"
    python scripts/rydberg_rate_worker.py --smoke \
        --out_root "${OUT_ROOT}/_smoke" --models $MODELS --stride "$STRIDE" --seed "$SEED"
    rc=$?
    echo "[rydberg] smoke test: exit code ${rc}"
    exit "$rc"
fi

echo "[rydberg] stage ${STAGE} (pass ${WARM_PASS}), chunk ${TASK}/${N_CHUNKS}: starting"

python scripts/rydberg_rate_worker.py \
    --stage               "$STAGE" \
    --out_root            "$OUT_ROOT" \
    --models              $MODELS \
    --stride              "$STRIDE" \
    --task_id             "$TASK" \
    --n_chunks            "$N_CHUNKS" \
    --seed                "$SEED" \
    --de_popsize4         "$DE_POPSIZE4" \
    --de_maxiter4         "$DE_MAXITER4" \
    --nm_maxfev4          "$NM_MAXFEV4" \
    --n_starts            "$N_STARTS" \
    --n_kicks             "$N_KICKS" \
    --kick0               "$KICK0" \
    --bundle_iters        "$BUNDLE_ITERS" \
    --nm_maxfev           "$NM_MAXFEV" \
    --n_random            "$N_RANDOM" \
    --bundle_iters_random "$BUNDLE_ITERS_RANDOM" \
    --max_seconds8        "$MAX_SECONDS8" \
    --det_share           "$DET_SHARE" \
    --warm_pass           "$WARM_PASS" \
    --nm_maxfev_warm4     "$NM_MAXFEV_WARM4" \
    --max_seconds_warm    "$MAX_SECONDS_WARM" \
    --min_gain            "$MIN_GAIN"

echo "[rydberg] stage ${STAGE} (pass ${WARM_PASS}), chunk ${TASK}: done"

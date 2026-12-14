#!/bin/bash
# ============================================================
#  SLURM job array: d_ext 12 on cuts of the Rydberg-chain rate map, with
#  d_ext 4 and 8 converged on the same points
#  (scripts/rydberg_cuts_worker.py).  One cut point per task: 86 points for
#  the default cuts (ryd_V3:delta=1, ryd_V10:delta=1, ryd_V10:delta=6,
#  ryd_V3:gamma_phi=0, ryd_V10:gamma_phi=0, ryd_V3:gamma_phi=1.6); with more
#  than 200 points, task t takes points t, t + N_CHUNKS, ...
#
#    STAGE=refine D_EXT=m ROUND=r   one refine round at d_ext m (4, 8 or 12)
#    STAGE=seed12                   d_ext 12 from scratch at every cut point
#    STAGE=smoke                    two points, budgets of seconds, into
#                                   $OUT_ROOT/_smoke (submit with --array=0-0)
#
#  Driven by scripts/submit_rydberg_cuts.sh; by hand, e.g.
#      STAGE=refine D_EXT=8 ROUND=1 N_CHUNKS=86 sbatch --array=0-85 scripts/rydberg_cuts.slurm.sh
#      STAGE=seed12 N_CHUNKS=86 sbatch --array=0-85 scripts/rydberg_cuts.slurm.sh
#
#  Reads and writes $OUT_ROOT/<model>_s<stride>/ (the folders of the first
#  run, whose pt_*.npz files are the starts).
# ============================================================

#SBATCH --job-name=rydc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-85
#SBATCH --output=logs/rydcuts_%x_%A_%a.out
#SBATCH --error=logs/rydcuts_%x_%A_%a.err

STAGE=${STAGE:?set STAGE (refine | seed12 | smoke)}
OUT_ROOT=${OUT_ROOT:-results_rate_rydberg}
CUTS=${CUTS:-"ryd_V3:delta=1 ryd_V10:delta=1 ryd_V10:delta=6 ryd_V3:gamma_phi=0 ryd_V10:gamma_phi=0 ryd_V3:gamma_phi=1.6"}
STRIDE=${STRIDE:-2}
N_CHUNKS=${N_CHUNKS:-86}              # must match the --array size
SEED=${SEED:-0}
D_EXT=${D_EXT:-12}
ROUND=${ROUND:-1}
# seed12
N_STARTS12=${N_STARTS12:-3}
N_RANDOM12=${N_RANDOM12:-4}
BUNDLE_ITERS_RANDOM12=${BUNDLE_ITERS_RANDOM12:-50}
MAX_SECONDS_SEED12=${MAX_SECONDS_SEED12:-5400}
# refine
RADIUS=${RADIUS:-2}
N_POLISH=${N_POLISH:-2}
HOPS=${HOPS:-8}
SCALES=${SCALES:-"0.02 0.06 0.15"}
MAX_SECONDS4=${MAX_SECONDS4:-600}
MAX_SECONDS8=${MAX_SECONDS8:-1500}
MAX_SECONDS12=${MAX_SECONDS12:-3000}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

if [ "$STAGE" = "smoke" ]; then
    echo "[rydberg cuts] smoke test into ${OUT_ROOT}/_smoke"
    python scripts/rydberg_cuts_worker.py --smoke \
        --out_root "${OUT_ROOT}/_smoke" --stride "$STRIDE" --seed "$SEED"
    rc=$?
    echo "[rydberg cuts] smoke test: exit code ${rc}"
    exit "$rc"
fi

echo "[rydberg cuts] stage ${STAGE} d_ext ${D_EXT} round ${ROUND}, chunk ${TASK}/${N_CHUNKS}: starting"

python scripts/rydberg_cuts_worker.py \
    --stage                 "$STAGE" \
    --out_root              "$OUT_ROOT" \
    --cuts                  $CUTS \
    --stride                "$STRIDE" \
    --task_id               "$TASK" \
    --n_chunks              "$N_CHUNKS" \
    --seed                  "$SEED" \
    --d_ext                 "$D_EXT" \
    --round                 "$ROUND" \
    --n_starts12            "$N_STARTS12" \
    --n_random12            "$N_RANDOM12" \
    --bundle_iters_random12 "$BUNDLE_ITERS_RANDOM12" \
    --max_seconds_seed12    "$MAX_SECONDS_SEED12" \
    --radius                "$RADIUS" \
    --n_polish              "$N_POLISH" \
    --hops                  "$HOPS" \
    --scales                $SCALES \
    --max_seconds4          "$MAX_SECONDS4" \
    --max_seconds8          "$MAX_SECONDS8" \
    --max_seconds12         "$MAX_SECONDS12"

echo "[rydberg cuts] stage ${STAGE} d_ext ${D_EXT} round ${ROUND}, chunk ${TASK}: done"

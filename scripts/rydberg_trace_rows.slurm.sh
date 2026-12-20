#!/bin/bash
# ============================================================
#  SLURM job array: extra refine rounds of the Rydberg-chain trace (V = 3) on
#  the rows gamma_phi = 0.4 and 0.8 only (row indices 1 and 2 of the trace
#  grid), where only d12 shows a kink of the window edge and neither d_ext
#  had converged after 8 rounds.  66 points (2 rows x 33 Delta values), one
#  per task.  Heavier than the first run: longer budget, more polishes and
#  hops, neighbours +-ROW_RADIUS along the row and the same Delta (+-1) from
#  every other row.
#
#    D_EXT=m ROUND=r    one refine round at d_ext m (8 or 12)
#
#  Driven by scripts/submit_rydberg_trace_rows.sh; by hand, e.g.
#      D_EXT=12 ROUND=9 sbatch --array=0-65 scripts/rydberg_trace_rows.slurm.sh
#
#  Reads and writes $OUT_ROOT/trace_V3/ (the files of the first trace run;
#  new files are pt_<id>_<ir>_ref_d<m>_r<NN>.npz with NN after the last round).
# ============================================================

#SBATCH --job-name=rydr
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-65
#SBATCH --output=logs/rydrows_%x_%A_%a.out
#SBATCH --error=logs/rydrows_%x_%A_%a.err

OUT_ROOT=${OUT_ROOT:-results_rate_rydberg}
COARSE_ROOT=${COARSE_ROOT:-results_rate_rydberg}
V=${V:-3}
GAMMAS=${GAMMAS:-"0 0.4 0.8 1.2 1.6"}  # full row list of the trace: keeps the indices
ROWS=${ROWS:-"1 2"}                   # gamma_phi 0.4, 0.8
D_MIN=${D_MIN:--1}
D_STEP=${D_STEP:-0.125}
N_CHUNKS=${N_CHUNKS:-66}              # must match the --array size
SEED=${SEED:-1}
D_EXT=${D_EXT:?set D_EXT (8 or 12)}
ROUND=${ROUND:?set ROUND}
MAX_SECONDS_REF8=${MAX_SECONDS_REF8:-1800}
MAX_SECONDS_REF12=${MAX_SECONDS_REF12:-6000}
N_POLISH=${N_POLISH:-6}
HOPS=${HOPS:-20}
ROW_RADIUS=${ROW_RADIUS:-6}
CROSS_ROWS=${CROSS_ROWS:-0}           # 0 = every row

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

echo "[rydberg trace rows] d_ext ${D_EXT} round ${ROUND}, rows ${ROWS}, chunk ${TASK}/${N_CHUNKS}: starting"
python scripts/rydberg_trace_worker.py \
    --stage             refine \
    --V                 "$V" \
    --gammas            $GAMMAS \
    --rows              $ROWS \
    --d_min="$D_MIN" \
    --d_step            "$D_STEP" \
    --out_root          "$OUT_ROOT" \
    --coarse_root       "$COARSE_ROOT" \
    --seed              "$SEED" \
    --task_id           "$TASK" \
    --n_chunks          "$N_CHUNKS" \
    --d_ext             "$D_EXT" \
    --round             "$ROUND" \
    --max_seconds_ref8  "$MAX_SECONDS_REF8" \
    --max_seconds_ref12 "$MAX_SECONDS_REF12" \
    --n_polish          "$N_POLISH" \
    --hops              "$HOPS" \
    --row_radius        "$ROW_RADIUS" \
    --cross_rows        "$CROSS_ROWS"
echo "[rydberg trace rows] chunk ${TASK}: done"

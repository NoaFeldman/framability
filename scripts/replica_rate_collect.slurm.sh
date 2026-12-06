#!/bin/bash
# ============================================================
#  SLURM job: collect the two-replica rate run and draw its figures
#  (scripts/replica_rate_collect.py).  Submitted by
#  scripts/submit_replica_rate.sh with --dependency=afterok:<array id>;
#  by hand (any time, missing points are left blank), with the SAME plan
#  knobs as the array (MODEL, DIMS, STRIDE, LINE_VALS, LINE_FIXED, OUT_DIR):
#      sbatch scripts/replica_rate_collect.slurm.sh
#
#  Output: results_replica/<model>_dim<d>_replica.npz
#          results_replica/<model>_dim<d>_replica_grid.png
#          results_replica/<model>_dim<d>_replica_lines.png
#          and the check summary in logs/replica_collect_*.out
# ============================================================

#SBATCH --job-name=replica_collect
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/replica_collect_%x_%A.out
#SBATCH --error=logs/replica_collect_%x_%A.err

MODEL=${MODEL:-model10}
DIMS=${DIMS:-1 2}
STRIDE=${STRIDE:-5}
LINE_VALS=${LINE_VALS-3 4 5 6 8 10 12 16 20 24 32 40 64}
LINE_FIXED=${LINE_FIXED-0.25 1.0}
OUT_DIR=${OUT_DIR:-results_replica}

source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
export MPLCONFIGDIR="/tmp/matplotlib-${SLURM_JOB_ID}"

python scripts/replica_rate_collect.py \
    --model      "$MODEL" \
    --dims       $DIMS \
    --stride     "$STRIDE" \
    --line_vals  $LINE_VALS \
    --line_fixed $LINE_FIXED \
    --out_dir    "$OUT_DIR"

echo "[${MODEL} replica collect] done"

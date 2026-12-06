#!/bin/bash
# ============================================================
#  Submit the two-replica noise-average rate run: one worker array
#  (scripts/replica_rate.slurm.sh) and its collect / figure job chained with
#  --dependency=afterok:<array id>.
#
#  Default plan: model10 (H = -J ZZ - h X with white noise on both terms),
#  chain (dim 1) and square lattice (dim 2); per dim the 11 x 11 preview of
#  the panel grid (STRIDE=5) and five strong-noise lines of 13 values each
#  (Delta1 = Delta2; Delta1 at Delta2 = 0.25, 1; Delta2 at Delta1 = 0.25, 1):
#  2 x (121 + 65) = 372 points on min(N_TASKS, points) = 200 array tasks,
#  one or two points per task, ~5 min per point.
#
#  Usage (login node, repo root):
#      bash scripts/submit_replica_rate.sh
#      DIMS="1" LINE_VALS="" bash scripts/submit_replica_rate.sh    # grid only, chain
#      STRIDE=1 bash scripts/submit_replica_rate.sh                 # full 51 x 51 grids
#      MODEL=model4 DIMS="2" LINE_VALS="" bash scripts/submit_replica_rate.sh
#      INDEPENDENT=1 OUT_DIR=results_replica_independent bash scripts/submit_replica_rate.sh
#      FORCE=1 bash scripts/submit_replica_rate.sh     # recompute existing points
#  Every knob of replica_rate.slurm.sh (RW_MAXFEV, M_EXT, STAB3, NO_CERTIFY,
#  ...) passes through the environment.
#
#  afterok needs every array task to exit 0; the worker catches per-point
#  errors, so only a wall-time kill holds the collect back -- then resubmit
#  (finished points are skipped) or run the collect slurm script by hand.
# ============================================================
set -euo pipefail

export MODEL="${MODEL:-model10}"
export DIMS="${DIMS:-1 2}"
export STRIDE="${STRIDE:-5}"
export LINE_VALS="${LINE_VALS-3 4 5 6 8 10 12 16 20 24 32 40 64}"
export LINE_FIXED="${LINE_FIXED-0.25 1.0}"
export OUT_DIR="${OUT_DIR:-results_replica}"
N_TASKS="${N_TASKS:-200}"

cd "$(dirname "$0")/.."               # repo root
mkdir -p logs
source .venv/bin/activate

# number of points of the plan (the worker's own count)
n=$(python scripts/replica_rate_worker.py --model "$MODEL" --dims $DIMS \
        --stride "$STRIDE" --line_vals $LINE_VALS --line_fixed $LINE_FIXED \
        --out_dir "$OUT_DIR" --list | tail -1 | awk '{print $1}')
if ! [[ "$n" =~ ^[0-9]+$ ]] || (( n < 1 )); then
    echo "could not read the plan size (got '$n')" >&2
    exit 1
fi
tasks=$N_TASKS
if (( tasks > n )); then tasks=$n; fi

tag="${JOB_PREFIX:-}rep_${MODEL#model}"
# the same run (same job name -> same output folder) must not be queued twice
if command -v squeue >/dev/null 2>&1 && \
   squeue -u "$USER" -h -o '%j' | grep -Eqx "${tag}(_collect)?"; then
    echo "$tag is already queued or running: nothing submitted (scancel it first)" >&2
    exit 1
fi

jid=$(N_CHUNKS="$tasks" sbatch --parsable --array="0-$((tasks - 1))" \
          --job-name="$tag" scripts/replica_rate.slurm.sh)
jid="${jid%%;*}"                      # --parsable may print "<id>;<cluster>"
echo "[$MODEL replica] dims '$DIMS', stride $STRIDE: worker array $jid" \
     "(0-$((tasks - 1)), $n points, ~$(( (n + tasks - 1) / tasks )) per task)"
cid=$(sbatch --parsable --dependency=afterok:"$jid" \
          --job-name="${tag}_collect" scripts/replica_rate_collect.slurm.sh)
echo "[$MODEL replica] collect job ${cid%%;*} queued with --dependency=afterok:$jid"
echo "results: $OUT_DIR/${MODEL}_dim*_replica.npz, *_replica_grid.png," \
     "*_replica_lines.png; checks in logs/replica_collect_${tag}_collect_${cid%%;*}.out"

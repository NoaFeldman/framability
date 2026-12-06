#!/bin/bash
# ============================================================
#  Submit the cross-evaluation rounds of the two-replica rate run
#  (scripts/replica_rate_xeval.slurm.sh) and the collect / figure job, every
#  job chained to the one before with --dependency=afterok.
#
#  On results that already exist (the first run's point files):
#      bash scripts/submit_replica_xeval.sh
#  From scripts/submit_replica_rate.sh it is called with AFTER=<worker array
#  id>, so the first round waits for the workers.
#
#  Knobs (env): XEVAL_ROUNDS (2; 0 = only the collect job), AFTER (job id the
#  chain waits for), N_TASKS (200), the plan knobs MODEL, DIMS, STRIDE,
#  LINE_VALS, LINE_FIXED, OUT_DIR (they must be those of the worker run), and
#  every knob of replica_rate_xeval.slurm.sh (N_NEIGHBOURS, N_POLISH, MARGIN,
#  SMOOTH_ITERS, BUNDLE_ITERS, NO_CERTIFY, FORCE).
#      XEVAL_ROUNDS=3 bash scripts/submit_replica_xeval.sh
#      DIMS="1" LINE_VALS="" bash scripts/submit_replica_xeval.sh
#
#  An improvement travels one neighbour per round, hence two rounds by
#  default.  afterok needs every array task to exit 0; the stage catches
#  per-point errors, so only a wall-time kill holds the chain back -- then
#  resubmit (points that already carry the round are skipped).
# ============================================================
set -euo pipefail

export MODEL="${MODEL:-model10}"
export DIMS="${DIMS:-1 2}"
export STRIDE="${STRIDE:-5}"
export LINE_VALS="${LINE_VALS-3 4 5 6 8 10 12 16 20 24 32 40 64}"
export LINE_FIXED="${LINE_FIXED-0.25 1.0}"
export OUT_DIR="${OUT_DIR:-results_replica}"
XEVAL_ROUNDS="${XEVAL_ROUNDS:-2}"
N_TASKS="${N_TASKS:-200}"
AFTER="${AFTER:-}"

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
if ! [[ "$XEVAL_ROUNDS" =~ ^[0-9]+$ ]]; then
    echo "XEVAL_ROUNDS must be a whole number (got '$XEVAL_ROUNDS')" >&2
    exit 1
fi
tasks=$N_TASKS
if (( tasks > n )); then tasks=$n; fi

tag="${JOB_PREFIX:-}rep_${MODEL#model}"
# the same chain (same job names -> same point files) must not be queued twice
if command -v squeue >/dev/null 2>&1 && \
   squeue -u "$USER" -h -o '%j' | grep -Eqx "${tag}(_x[0-9]+|_collect)"; then
    echo "a cross-evaluation or collect job of $tag is already queued or" \
         "running: nothing submitted (scancel it first)" >&2
    exit 1
fi

prev="$AFTER"
for (( r = 1; r <= XEVAL_ROUNDS; r++ )); do
    jid=$(N_CHUNKS="$tasks" ROUND="$r" sbatch --parsable \
              ${prev:+--dependency=afterok:"$prev"} \
              --array="0-$((tasks - 1))" --job-name="${tag}_x${r}" \
              scripts/replica_rate_xeval.slurm.sh)
    jid="${jid%%;*}"                  # --parsable may print "<id>;<cluster>"
    echo "[$MODEL replica] cross-evaluation round $r: array $jid" \
         "(0-$((tasks - 1)), $n points)${prev:+, after $prev}"
    prev="$jid"
done
cid=$(sbatch --parsable ${prev:+--dependency=afterok:"$prev"} \
          --job-name="${tag}_collect" scripts/replica_rate_collect.slurm.sh)
echo "[$MODEL replica] collect job ${cid%%;*} queued${prev:+ with --dependency=afterok:$prev}"
echo "results: $OUT_DIR/${MODEL}_dim*_replica.npz, *_replica_grid.png," \
     "*_replica_lines.png; checks in logs/replica_collect_${tag}_collect_${cid%%;*}.out"

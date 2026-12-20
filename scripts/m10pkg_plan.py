"""
Plan one pass of the model10 package test (scripts/m10pkg_config.py): list
the jobs of a stage that are not finished on disk and split them over the
array tasks, so a resubmitted pass works only on what is left and spreads it
over all tasks (a plain resubmit keeps the original partition, so the few
tasks that timed out would redo their whole remainder alone).

    stage1    the stage-1 jobs (scripts/m10pkg_worker.py) with a missing
              point: a chain counts only its missing points (it resumes at
              its first missing point), a fixed-frame point counts once.
              Files with another fingerprint (an older search revision) stop
              the planner: delete them with scripts/m10pkg_stale.py --delete
    cross R   the jobs of cross-seeding round R
              (scripts/m10pkg_cross_worker.py) without a cross_*.json file

The split is greedy longest-processing-time on the measured cost model
(m10pkg_config.task_cost, seconds).  The plan is written once, before the
array starts, so every task reads the same partition although the others
are writing files meanwhile.  Output (JSON):
    {"stage", "round", "n_tasks", "bins": [[job key, ...], ...],
     "n_jobs", "n_points", "est_hours_max", "est_cpu_hours"}
An empty plan (nothing left) makes every task of the array exit at once.

Usage (normally from scripts/m10pkg_plan.slurm.sh, chained by
scripts/submit_m10pkg_cross.sh):
    python scripts/m10pkg_plan.py --stage stage1 --out results_m10pkg/plans/s1.json
    python scripts/m10pkg_plan.py --stage cross --round 1 --out results_m10pkg/plans/c1.json
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m10pkg_config as cfg                                              # noqa: E402
import m10pkg_worker as stage1                                           # noqa: E402
from framability_rate.sweep import _task_file                           # noqa: E402


def _stage1_state(od, t):
    """'done', 'missing' or 'stale' (a file of another search revision:
    the worker would skip it and the collect job refuse it)."""
    f = _task_file(od, t)
    if not f.exists():
        return 'missing'
    try:
        fp = json.loads(f.read_text()).get('fingerprint')
    except (OSError, json.JSONDecodeError):
        return 'stale'
    return 'done' if fp == t['fingerprint'] else 'stale'


def stage1_remaining():
    """([(cost of the missing points, key, n missing)] of the unfinished
    stage-1 jobs, number of stale files)."""
    out, n_stale = [], 0
    for cost, key, scan, kind, payload in stage1.stage1_jobs():
        od = cfg.out_dir(scan)
        ts = payload if kind == 'chain' else [payload]
        state = [_stage1_state(od, t) for t in ts]
        n_stale += state.count('stale')
        miss = [t for t, s in zip(ts, state) if s != 'done']
        if miss:
            out.append((sum(cfg.task_cost(t) for t in miss), key, len(miss)))
    return out, n_stale


def cross_key(scan, j):
    return f'{scan}/{j["i"]}/{j["k"]}'


@functools.lru_cache(maxsize=None)
def _series(scan):
    return {t['i']: t['series'] for t in cfg.scan_tasks(scan)}


def cross_cost(scan, j):
    """A cross job is one local search of its series at its point: the
    cost of a warm-started point of that series."""
    s = _series(scan)[j['i']]
    if s.frame == 'heisenberg':
        return cfg.heis_seconds(s.d_ext, False)
    return 90.0


def cross_remaining(rnd):
    import m10pkg_cross_worker as cross                                  # noqa: E402
    from framability_rate import cross_file                              # noqa: E402
    out = []
    for scan, j in cross.round_jobs(rnd):
        if not cross_file(cfg.out_dir(scan), j['i'], j['k']).exists():
            out.append((cross_cost(scan, j), cross_key(scan, j), 1))
    return out


def lpt(items, n_tasks):
    """items [(cost, key, n)] -> (bins of keys, loads)."""
    bins, loads = [[] for _ in range(n_tasks)], [0.0] * n_tasks
    for cost, key, _ in sorted(items, key=lambda x: (-x[0], x[1])):
        b = min(range(n_tasks), key=lambda i: (loads[i], i))
        bins[b].append(key)
        loads[b] += cost
    return bins, loads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('stage1', 'cross'), required=True)
    ap.add_argument('--round', type=int, default=None, help='cross round (0, 1, 2)')
    ap.add_argument('--n_tasks', type=int, default=200)
    ap.add_argument('--out', required=True, help='plan file to write')
    args = ap.parse_args()
    t0 = time.time()
    if args.stage == 'cross':
        if args.round is None:
            raise SystemExit('--stage cross needs --round')
        items = cross_remaining(args.round)
    else:
        items, n_stale = stage1_remaining()
        if n_stale:
            raise SystemExit(f'[m10pkg plan] {n_stale} stage-1 files of an older search '
                             f'revision: run  python scripts/m10pkg_stale.py --delete  first')
    bins, loads = lpt(items, args.n_tasks)
    plan = {'stage': args.stage, 'round': args.round, 'n_tasks': args.n_tasks,
            'bins': bins, 'n_jobs': len(items), 'n_points': sum(n for _, _, n in items),
            'est_hours_max': max(loads) / 3600, 'est_cpu_hours': sum(loads) / 3600,
            'written': time.strftime('%Y-%m-%d %H:%M:%S')}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(plan))
    tmp.replace(out)
    name = args.stage + (f' round {args.round}' if args.stage == 'cross' else '')
    print(f'[m10pkg plan] {name}: {plan["n_jobs"]} jobs, {plan["n_points"]} points left, '
          f'est. {plan["est_cpu_hours"]:.1f} CPU h, longest task {plan["est_hours_max"]:.1f} h '
          f'(built in {time.time() - t0:.0f}s) -> {out}', flush=True)


if __name__ == '__main__':
    main()

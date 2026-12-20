"""
Stage 1 of the model10 package test (scripts/m10pkg_config.py): one Slurm
array task.

All stage-1 jobs of all scans (a warm-started chain of an optimised series,
or one point of a fixed-frame series) form one list; the jobs are assigned
to the N_TASKS array tasks by greedy longest-processing-time on a rough cost
model.  The assignment uses the full list (not what is already on disk), so
every task computes the same partition.  Each job writes its points to
results_m10pkg/<scan>/task_<series>_<point>.json as soon as they are done;
finished points are skipped and an interrupted chain resumes at its first
missing point, so resubmitting the array fills holes.

Usage (normally from scripts/m10pkg.slurm.sh):
    python scripts/m10pkg_worker.py --task_id 0 --n_tasks 200
    python scripts/m10pkg_worker.py --plan --n_tasks 200    # list the partition only
    python scripts/m10pkg_worker.py --task_id 0 --plan_file results_m10pkg/plans/s1.json

With --plan_file (scripts/m10pkg_plan.py --stage stage1) the task runs the
jobs the plan gives it (only the unfinished ones, split by measured cost)
instead of its share of the full partition.
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m10pkg_config as cfg                                              # noqa: E402
from framability_rate.sweep import (_task_file, _write_json,             # noqa: E402
                                    evaluate_chain, evaluate_task)


def stage1_jobs():
    """[(cost, key, scan, kind, payload)] in a fixed order; kind 'chain'
    (payload: the chain's tasks in order) or 'point' (payload: one task)."""
    jobs = []
    for scan in cfg.SCANS:
        chains = {}
        for t in cfg.scan_tasks(scan):
            if t['chain'] is None:
                jobs.append((cfg.task_cost(t), f'{scan}/p{t["i"]:03d}_{t["k"]:05d}',
                             scan, 'point', t))
            else:
                chains.setdefault((t['i'], t['chain']), []).append(t)
        for (i, c), ts in sorted(chains.items()):
            ts = sorted(ts, key=lambda t: t['chain_pos'])
            jobs.append((sum(cfg.task_cost(t) for t in ts), f'{scan}/c{i:03d}_{c:05d}',
                         scan, 'chain', ts))
    return jobs


def partition(jobs, n_tasks):
    """Greedy LPT: jobs by decreasing cost, each to the least loaded bin."""
    order = sorted(range(len(jobs)), key=lambda j: (-jobs[j][0], jobs[j][1]))
    heap = [(0.0, b) for b in range(n_tasks)]
    bins = [[] for _ in range(n_tasks)]
    for j in order:
        load, b = heapq.heappop(heap)
        bins[b].append(j)
        heapq.heappush(heap, (load + jobs[j][0], b))
    return bins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task_id', type=int, default=0)
    ap.add_argument('--n_tasks', type=int, default=200)
    ap.add_argument('--plan', action='store_true',
                    help='print the partition and exit (computes nothing)')
    ap.add_argument('--plan_file', default=None,
                    help='plan of scripts/m10pkg_plan.py --stage stage1 (its n_tasks wins)')
    args = ap.parse_args()
    jobs = stage1_jobs()
    if args.plan_file:
        plan = json.loads(Path(args.plan_file).read_text())
        if plan['stage'] != 'stage1':
            raise SystemExit(f'{args.plan_file} is a {plan["stage"]} plan, not stage1')
        args.n_tasks = plan['n_tasks']
        index = {job[1]: j for j, job in enumerate(jobs)}
        bins = [[index[key] for key in b] for b in plan['bins']]
    else:
        bins = partition(jobs, args.n_tasks)
    if args.plan:
        loads = [sum(jobs[j][0] for j in b) for b in bins]
        per_scan = {}
        for cost, key, scan, kind, payload in jobs:
            n = len(payload) if kind == 'chain' else 1
            a = per_scan.setdefault(scan, [0, 0, 0.0])
            a[0] += 1
            a[1] += n
            a[2] += cost
        for scan, (nj, npt, c) in per_scan.items():
            print(f'{scan:6s}: {nj:5d} jobs, {npt:6d} points, cost {c:9.1f}')
        print(f'{len(jobs)} jobs over {args.n_tasks} tasks; load min {min(loads):.1f} '
              f'mean {sum(loads) / len(loads):.1f} max {max(loads):.1f}')
        return
    if not 0 <= args.task_id < args.n_tasks:
        raise SystemExit(f'task_id {args.task_id} not in 0..{args.n_tasks - 1}')
    mine = bins[args.task_id]
    print(f'[m10pkg] task {args.task_id}/{args.n_tasks}: {len(mine)} jobs', flush=True)
    for j in mine:
        cost, key, scan, kind, payload = jobs[j]
        od = cfg.out_dir(scan)
        od.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if kind == 'chain':
            if all(_task_file(od, t).exists() for t in payload):
                continue
            out = evaluate_chain({'tasks': payload, 'out_dir': str(od)})
            rates = ' '.join(f'{r["rate"]:.4g}' for r in out)
        else:
            f = _task_file(od, payload)
            if f.exists():
                continue
            r = evaluate_task(payload)
            _write_json(f, r)
            rates = f'{r["rate"]:.4g}'
        print(f'  {key} ({kind}, {time.time() - t0:.0f}s): {rates}', flush=True)
    print(f'[m10pkg] task {args.task_id}: done', flush=True)


if __name__ == '__main__':
    main()

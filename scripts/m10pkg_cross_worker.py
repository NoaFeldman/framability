"""
Cross seeding of the model10 package test (scripts/m10pkg_config.py): one
Slurm array task of one round.

Stage 1 of the panel and line scans ran every Heisenberg series on its own,
so the d_ext = 8 and 12 searches stayed near the Pauli frame where d_ext = 4
found a zero.  A round takes one series per scan (round 0: d_ext 4, round 1:
d_ext 8, round 2: d_ext 12; framability_rate.cross_order) and, at every
point where a smaller member of its family (Pauli, weighted Pauli, smaller
d_ext) is better, starts a local search from that frame
(framability_rate.cross_seed_jobs + evaluate_refine).  The full job list of
the round (the same in every task, built from stage 1 and the earlier
rounds on disk) is split round-robin over the array; every result goes to
results_m10pkg/<scan>/cross_<series>_<point>.json, existing files are
skipped, so resubmitting a round fills its holes.  Round r needs rounds
0..r-1 complete (submit with afterok, scripts/submit_m10pkg_cross.sh).

Usage (normally from scripts/m10pkg_cross.slurm.sh):
    python scripts/m10pkg_cross_worker.py --round 1 --task_id 0 --n_tasks 200
    python scripts/m10pkg_cross_worker.py --round 1 --plan   # count the jobs only
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m10pkg_config as cfg                                              # noqa: E402
from framability_rate import (cross_file, cross_order, cross_seed_jobs,  # noqa: E402
                              evaluate_refine)
from framability_rate.sweep import _series_of, _write_json              # noqa: E402

CROSS_SCANS = ('panel', 'line')
REFINE_TOL = 1e-6                # must equal the collect job's --refine_tol


def round_jobs(rnd):
    """[(scan, job)] of round rnd over the cross scans, in a fixed order."""
    out = []
    for scan in CROSS_SCANS:
        tasks = cfg.scan_tasks(scan)
        order = cross_order(_series_of(tasks))
        if rnd >= len(order):
            continue
        for j in cross_seed_jobs(tasks, cfg.out_dir(scan), rnd, tol=REFINE_TOL,
                                 missing_only=False):
            out.append((scan, j))
        print(f'[m10pkg cross] round {rnd} {scan}: '
              f'{_series_of(tasks)[order[rnd]].label}', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', type=int, required=True)
    ap.add_argument('--task_id', type=int, default=0)
    ap.add_argument('--n_tasks', type=int, default=200)
    ap.add_argument('--plan', action='store_true',
                    help='count the jobs of the round and exit (computes nothing)')
    args = ap.parse_args()
    t0 = time.time()
    jobs = round_jobs(args.round)
    print(f'[m10pkg cross] round {args.round}: {len(jobs)} jobs '
          f'(list built in {time.time() - t0:.0f}s)', flush=True)
    if args.plan:
        for scan in CROSS_SCANS:
            n = sum(1 for s, _ in jobs if s == scan)
            done = sum(1 for s, j in jobs if s == scan
                       and cross_file(cfg.out_dir(s), j['i'], j['k']).exists())
            print(f'  {scan}: {n} jobs, {done} done', flush=True)
        return
    if not 0 <= args.task_id < args.n_tasks:
        raise SystemExit(f'task_id {args.task_id} not in 0..{args.n_tasks - 1}')
    mine = jobs[args.task_id::args.n_tasks]
    print(f'[m10pkg cross] task {args.task_id}/{args.n_tasks}: {len(mine)} jobs', flush=True)
    for scan, j in mine:
        f = cross_file(cfg.out_dir(scan), j['i'], j['k'])
        if f.exists():
            continue
        t1 = time.time()
        r = evaluate_refine(j)
        _write_json(f, r)
        print(f'  {scan} series {j["i"]} point {j["k"]} ({time.time() - t1:.0f}s): '
              f'{j["rate"]:.4g} -> {r["rate"]:.4g}'
              f'{"  from " + str(r["from"]) if r["improved"] else ""}', flush=True)
    print(f'[m10pkg cross] task {args.task_id}: done', flush=True)


if __name__ == '__main__':
    main()

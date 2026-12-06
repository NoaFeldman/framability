"""
Two-replica noise-average framability rate of a model, one point per call
(framability_rate_replica.minimize_replica_rate).

Hermitian jump operators are read as classical white noise shared by two
copies of the system, so the object is E[rho (x) rho] and the generator is
L (x) 1 + 1 (x) L + (collective cross terms).  A 2-qubit frame S sits on every
replica pair and the bond patch is certified with S (x) S; all rates are per
bond.  See framability_rate_replica.py for what the rate is compared with.

The plan (build_plan) is a flat list of points, the same for the worker and
the collect:
    for every dim in --dims:
        grid   the model's grid, every --stride-th value (default 5: for
               model10 the 11 x 11 values 0, 0.25, .., 2.5 of the panels)
        diag   p1 = p2 = v            for v in --line_vals  (strong noise)
        p1     p1 = v, p2 = c         for every c in --line_fixed
        p2     p2 = v, p1 = c         for every c in --line_fixed
With the defaults (model10, dims 1 and 2, 13 line values, c = 0.25 and 1):
2 x (121 + 13 + 4 x 13) = 372 points; --n_chunks 200 gives every array task
one or two of them.  For model10 the p1 lines (strong field noise at fixed
bond noise) are where the two-replica rate is expected to fall as 1/p1.

Per point the worker stores
    two replicas   rate_replica_16 (best frame, m = 16), S_replica_16, label_16,
                   mu_plain (Pauli (x) Pauli), mu_bell, mu_noise, mu_field,
                   mu_prod (best product over the replicas of a single-replica
                   frame), mu_w_pauli / mu_w_bell / mu_w_noise / mu_w_field /
                   mu_w_prod (exact weights on each basis), mu_rw (rotate +
                   weight), mu_seed,
                   mu_polish, mu_reference (per-column LP of the best frame)
    mean           mean_pauli, mean_w4, mean_d4 (Hermitian, 4 columns),
                   mean_stab3 (--stab3), stored_mean_<k> (best stored rate of
                   the existing panels at that grid point, when on disk),
                   mean_marginal_16 (the mean in the marginal frame of
                   S_replica_16: <= rate_replica_16 when chk_lemma = 0),
                   marginal_status_16 ('ok' or why there is no value),
                   marginal_cols_16 (extreme columns of the marginal frame)
    one realisation, lower bound   real_pauli, real_w4, real_d4 (no jumps);
                   two copies cost 2 x these
    checks         chk_independent, chk_embedding, chk_trace, chk_lemma
Output: <out_dir>/<model>_dim<d>/grid/pt_<ix:03d>_<iy:03d>.npz  (full-grid indices)
        <out_dir>/<model>_dim<d>/line_<kind>/v_<p1>_<p2>.npz

Usage (nothing is run by default):
    python scripts/replica_rate_worker.py --task_id 0 --n_chunks 200
    python scripts/replica_rate_worker.py --list            # print the plan
    python scripts/replica_rate_worker.py --task_id 65      # one point (plan id)
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trotter_lindbladian_scan import MODELS                              # noqa: E402
from framability_rate import RATE_VERSION                               # noqa: E402
from framability_rate_frames import stabilizer_3_rate                   # noqa: E402
from framability_rate_dimer import (NQ, stored_product_frames,           # noqa: E402
                                    default_seed_dirs)
from framability_rate_replica import (                                   # noqa: E402
    REPLICA_RATE_VERSION, ReplicaProblem, consistency_checks,
    minimize_replica_rate, reference_rates, marginal_mean_rate)

MODEL_DEFAULT = 'model10'
DIMS_DEFAULT = (1.0, 2.0)
STRIDE_DEFAULT = 5
LINE_VALS_DEFAULT = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0,
                     32.0, 40.0, 64.0)
LINE_FIXED_DEFAULT = (0.25, 1.0)
OUT_DIR_DEFAULT = 'results_replica'
LINE_KINDS = ('diag', 'p1', 'p2')


def dim_tag(dim) -> str:
    return f'dim{float(dim):g}'


def line_specs(line_fixed):
    """[(kind, fixed)]: the diagonal, then a p1 and a p2 line per fixed value."""
    fixed = [float(c) for c in line_fixed]
    return [('diag', None)] + [('p1', c) for c in fixed] + [('p2', c) for c in fixed]


def build_plan(model: str, dims, stride: int, line_vals, line_fixed):
    """Flat list of points (dicts: dim, kind, p1, p2 and ix, iy for grid
    points); identical in the worker and the collect."""
    spec = MODELS[model]
    plan = []
    for dim in dims:
        dim = float(dim)
        for ix in range(0, spec.N_X, stride):
            for iy in range(0, spec.N_Y, stride):
                plan.append(dict(dim=dim, kind='grid', ix=ix, iy=iy,
                                 p1=float(spec.p1_vals[ix]),
                                 p2=float(spec.p2_vals[iy])))
        for kind, c in line_specs(line_fixed):
            for v in line_vals:
                v = float(v)
                if kind == 'diag':
                    plan.append(dict(dim=dim, kind=kind, p1=v, p2=v))
                elif kind == 'p1':
                    plan.append(dict(dim=dim, kind=kind, p1=v, p2=c))
                else:
                    plan.append(dict(dim=dim, kind=kind, p1=c, p2=v))
    return plan


def point_file(out_dir, model: str, pt: dict) -> Path:
    d = Path(out_dir) / f'{model}_{dim_tag(pt["dim"])}'
    if pt['kind'] == 'grid':
        return d / 'grid' / f'pt_{pt["ix"]:03d}_{pt["iy"]:03d}.npz'
    return d / f'line_{pt["kind"]}' / f'v_{pt["p1"]:.4f}_{pt["p2"]:.4f}.npz'


def compute_point(model: str, pt: dict, args) -> dict:
    spec = MODELS[model]
    dim = pt['dim']
    H1, H2, j1, j2 = spec.build(pt['p1'], pt['p2'])
    prob = ReplicaProblem(H1, H2, j1, j2, dim, collective=not args.independent)
    out: dict = {spec.p1_name: pt['p1'], spec.p2_name: pt['p2'],
                 'p1': pt['p1'], 'p2': pt['p2'], 'dim': dim, 'kind': pt['kind'],
                 'collective': prob.collective, 'n_collective': prob.n_collective}
    out.update(consistency_checks(prob, H1, H2, j1, j2))

    # ---- single-replica references -----------------------------------------
    t0 = time.perf_counter()
    ref = reference_rates(prob, seed=args.seed, optimise=not args.no_ref_opt)
    S_mean = ref.pop('S_mean_d4', None)
    ref.pop('S_real_d4', None)
    out.update(ref)
    if S_mean is not None:
        out['S_mean_d4'] = S_mean
    if args.stab3:
        out['mean_stab3'] = stabilizer_3_rate(prob.B)
    prod_seeds = [S_mean] if S_mean is not None else []
    if pt['kind'] == 'grid' and not args.no_stored:
        # frames and best rates the existing pipelines stored for this point
        try:
            dirs = args.seed_dirs if args.seed_dirs is not None else \
                default_seed_dirs(model, int(dim) if float(dim).is_integer() else dim,
                                  spec.dim)
            frames, stored = stored_product_frames(dirs, pt['ix'], pt['iy'])
            for k, v in stored.items():
                out[f'stored_mean_{k}'] = v
            prod_seeds += frames.get(4, [])
        except Exception as e:                              # noqa: BLE001
            print(f'  stored frames skipped: {type(e).__name__}: {e}', flush=True)
    out['t_ref'] = time.perf_counter() - t0

    # ---- two replicas -------------------------------------------------------
    S, F, info = minimize_replica_rate(
        prob, product_seeds=prod_seeds, rw_random=args.rw_random,
        rw_maxfev=args.rw_maxfev, n_polish=args.n_polish,
        smooth_iters=args.smooth_iters, n_kicks=args.n_kicks,
        bundle_iters=args.bundle_iters, m_ext=args.m_ext,
        ext_iters=args.ext_iters, certify=not args.no_certify, seed=args.seed,
        verbose=args.verbose)
    out[f'rate_replica_{NQ}'] = F
    out[f'S_replica_{NQ}'] = S
    out[f'label_{NQ}'] = str(info['label'])
    out['seed_name'] = str(info['seed_name'])
    out['prod_name'] = str(info['prod_name'])
    for key in ('mu_plain', 'mu_bell', 'mu_noise', 'mu_field', 'mu_prod',
                'mu_w_pauli', 'mu_w_bell', 'mu_w_noise', 'mu_w_field',
                'mu_w_prod', 'mu_rw', 'mu_seed', 'mu_polish', 'mu_reference',
                'op_norm_max', 'n_seeds'):
        if key in info:
            out[key] = info[key]
    if 'ext' in info:
        e = info['ext']
        out[f'rate_replica_{e["m"]}'] = e['value']
        out[f'S_replica_{e["m"]}'] = e['S']
        out[f'mu_padded_{e["m"]}'] = e['padded']
    if not args.no_marginal:
        mm, status, ncol = marginal_mean_rate(S, prob, return_status=True)
        out[f'mean_marginal_{NQ}'] = mm
        out[f'marginal_status_{NQ}'] = str(status)
        out[f'marginal_cols_{NQ}'] = int(ncol)
    out['t_replica'] = info['time']
    return out


def run_point(model: str, pid: int, pt: dict, args) -> None:
    out_f = point_file(args.out_dir, model, pt)
    if out_f.exists() and not args.force:
        print(f'[skip] {out_f}', flush=True)
        return
    spec = MODELS[model]
    t0 = time.perf_counter()
    print(f'[{model} {dim_tag(pt["dim"])} {pt["kind"]}] plan id {pid}: '
          f'{spec.p1_name}={pt["p1"]:.4f} {spec.p2_name}={pt["p2"]:.4f}',
          flush=True)
    try:
        res = compute_point(model, pt, args)
    except Exception as e:                                  # noqa: BLE001
        print(f'  ERROR: {type(e).__name__}: {e}', flush=True)
        return
    out_f.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_f.with_suffix('.tmp.npz')
    extra = dict(ix=pt['ix'], iy=pt['iy']) if pt['kind'] == 'grid' else {}
    np.savez(tmp, model=model, plan_id=pid, rate_version=RATE_VERSION,
             replica_rate_version=REPLICA_RATE_VERSION, **extra, **res)
    os.replace(tmp, out_f)                      # never leave a half-written file
    real2 = 2.0 * res.get('real_d4', res['real_pauli'])
    print(f'  saved {out_f.name}  two-replica {res[f"rate_replica_{NQ}"]:.5f} '
          f'[{res[f"label_{NQ}"]}]  (plain {res["mu_plain"]:.5f}, weighted Pauli '
          f'{res.get("mu_w_pauli", np.nan):.5f}; mean d4 '
          f'{res.get("mean_d4", res["mean_pauli"]):.5f}; 2 x noise-free '
          f'{real2:.5f})  ({time.perf_counter() - t0:.0f}s)', flush=True)


def add_plan_args(p: argparse.ArgumentParser) -> None:
    """Arguments that define the plan (shared with the collect)."""
    p.add_argument('--model', type=str, default=MODEL_DEFAULT, choices=list(MODELS))
    p.add_argument('--dims', type=float, nargs='+', default=list(DIMS_DEFAULT),
                   help='lattice dimensions (one-site share 1/(2 dim))')
    p.add_argument('--stride', type=int, default=STRIDE_DEFAULT,
                   help="every stride-th value of the model's grid")
    p.add_argument('--line_vals', type=float, nargs='*',
                   default=list(LINE_VALS_DEFAULT),
                   help='values of the three lines beyond the grid (none: no lines)')
    p.add_argument('--line_fixed', type=float, nargs='*',
                   default=list(LINE_FIXED_DEFAULT),
                   help='fixed parameter values of the p1 / p2 lines')
    p.add_argument('--out_dir', type=str, default=OUT_DIR_DEFAULT)


def main() -> None:
    p = argparse.ArgumentParser()
    add_plan_args(p)
    p.add_argument('--task_id', type=int, default=None)
    p.add_argument('--n_chunks', type=int, default=1,
                   help='<=1: task_id is a plan id; otherwise the plan is '
                        'strided over n_chunks array tasks')
    p.add_argument('--list', action='store_true', help='print the plan and exit')
    p.add_argument('--independent', action='store_true',
                   help='no collective coupling (two independent copies: control)')
    p.add_argument('--stab3', action='store_true',
                   help='also store the stabilizer-3 rate of the mean')
    p.add_argument('--no_ref_opt', action='store_true',
                   help='skip the optimised single-replica d4 references')
    p.add_argument('--no_stored', action='store_true',
                   help='do not look for stored single-replica frames / rates')
    p.add_argument('--seed_dirs', nargs='*', default=None,
                   help='folders of stored single-replica frames (pt_<ix>_<iy>*.npz)')
    p.add_argument('--no_marginal', action='store_true')
    p.add_argument('--no_certify', action='store_true',
                   help='skip the per-column LP confirmation (~1 min)')
    p.add_argument('--m_ext', type=int, default=None,
                   help='also polish an m_ext > 16 frame (per-column LPs, slow)')
    p.add_argument('--ext_iters', type=int, default=20)
    p.add_argument('--rw_random', type=int, default=1)
    p.add_argument('--rw_maxfev', type=int, default=200,
                   help='rotate+weight Nelder-Mead budget per start (0 disables)')
    p.add_argument('--n_polish', type=int, default=3)
    p.add_argument('--smooth_iters', type=int, default=300)
    p.add_argument('--n_kicks', type=int, default=2)
    p.add_argument('--bundle_iters', type=int, default=40)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--force', action='store_true')
    p.add_argument('--verbose', action='store_true')
    args = p.parse_args()

    plan = build_plan(args.model, args.dims, args.stride, args.line_vals,
                      args.line_fixed)
    n_total = len(plan)
    if args.list:
        for pid, pt in enumerate(plan):
            print(pid, dim_tag(pt['dim']), pt['kind'], pt['p1'], pt['p2'],
                  point_file(args.out_dir, args.model, pt))
        print(f'{n_total} points')
        return
    if args.task_id is None:
        sys.exit('--task_id is required (or --list)')
    if args.n_chunks <= 1:
        if not (0 <= args.task_id < n_total):
            sys.exit(f'task_id must be in [0, {n_total})')
        run_point(args.model, args.task_id, plan[args.task_id], args)
        return
    if not (0 <= args.task_id < args.n_chunks):
        sys.exit(f'chunk id must be in [0, {args.n_chunks})')
    ids = list(range(args.task_id, n_total, args.n_chunks))
    print(f'[chunk {args.task_id}/{args.n_chunks}] {args.model}: {len(ids)} of '
          f'{n_total} points', flush=True)
    for pid in ids:
        run_point(args.model, pid, plan[pid], args)


if __name__ == '__main__':
    main()

"""
Cross-evaluation stage of the two-replica rate run
(files of scripts/replica_rate_worker.py; nothing is recomputed from seeds).

The worker optimises every point from its own seeds, so neighbouring points
can end in different local minima (the last points of the chain line
Delta2 = 0.25 of the first run: 2.47, 2.43, 2.61 next to 2.31).  For every
point of the plan this stage

  1. evaluates, at this point, the best frames S_replica_16 of its
     neighbours: the --n_neighbours nearest points of the same lattice
     dimension (distance |asinh p1 - asinh p1'| + |asinh p2 - asinh p2'|, so
     grid and line points mix), and the same parameters at the other
     dimensions;
  2. polishes (smoothed L-BFGS + bundle, as the worker) the best --n_polish
     of them whose rate here is below (1 + --margin) x the stored rate, and
     takes a polished frame that is lower than the stored rate by more than
     --min_gain (confirmed by the per-column LP unless --no_certify);
  3. recomputes the lemma check (the mean in the marginal frame, now on the
     extreme columns, with a status text) when the frame changed or the
     file has no status yet.

The point file is rewritten atomically with every earlier field kept.  New
or updated fields:
    rate_replica_16, S_replica_16, label_16 ('xeval', 'xeval+smooth', ...),
    mu_reference, op_norm_max        when the frame was replaced
    rate_first_16                    the worker's rate (written once)
    mu_xeval                         best neighbour frame here, before the polish
    xeval_src                        where the adopted frame came from
    xeval_rounds                     the last round that handled the point
    mean_marginal_16, marginal_status_16, marginal_cols_16, t_xeval
Rounds: an improvement travels one neighbour per round, so the submit script
chains --round 1, 2, ...; a point whose file already carries that round is
skipped (resubmitting after a wall-time kill continues).  Tasks of one round
only read their neighbours' files, and every write is an atomic replace, so
array tasks never collide.

Usage (nothing is run by default):
    python scripts/replica_rate_xeval.py --task_id 0 --n_chunks 200 --round 1
    python scripts/replica_rate_xeval.py --task_id 65 --round 1   # one plan id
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import MODELS                              # noqa: E402
from framability_rate_dimer import NQ, evaluate, operator_norms          # noqa: E402
from framability_rate_replica import (ReplicaProblem, marginal_mean_rate,  # noqa: E402
                                      polish_frame)
from replica_rate_worker import (add_plan_args, build_plan, point_file,  # noqa: E402
                                 dim_tag)

RATE_KEY = f'rate_replica_{NQ}'
FRAME_KEY = f'S_replica_{NQ}'


def point_tag(pt: dict) -> str:
    return f'{dim_tag(pt["dim"])}:{pt["kind"]}:{pt["p1"]:g},{pt["p2"]:g}'


def neighbours(plan, pid: int, k: int) -> list:
    """Plan ids whose frames are tried at plan[pid]: the k nearest points of
    the same dim (a point with the same parameters, e.g. a grid point that is
    also on a line, included) and the same parameters at every other dim."""
    pt = plan[pid]
    a = np.arcsinh([pt['p1'], pt['p2']])
    same, other = [], []
    for q, o in enumerate(plan):
        if q == pid:
            continue
        dist = float(np.abs(a - np.arcsinh([o['p1'], o['p2']])).sum())
        if o['dim'] == pt['dim']:
            same.append((dist, q))
        elif dist < 1e-9:
            other.append(q)
    same.sort()
    return [q for _, q in same[:max(int(k), 0)]] + other


def load_frame(f: Path):
    """(frame, rate) stored in a point file, or None."""
    try:
        with np.load(f, allow_pickle=True) as z:
            if FRAME_KEY not in z.files:
                return None
            S = np.asarray(z[FRAME_KEY], float)
            F = float(z[RATE_KEY]) if RATE_KEY in z.files else float('nan')
    except Exception:                                       # noqa: BLE001
        return None
    if S.ndim != 2 or S.shape != (NQ, NQ) or not np.all(np.isfinite(S)):
        return None
    return S, F


def xeval_point(model: str, pid: int, pt: dict, plan, args) -> None:
    out_f = point_file(args.out_dir, model, pt)
    if not out_f.exists():
        print(f'[missing] {out_f}', flush=True)
        return
    with np.load(out_f, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    if FRAME_KEY not in d or RATE_KEY not in d:
        print(f'[no frame] {out_f}', flush=True)
        return
    done_round = int(d['xeval_rounds']) if 'xeval_rounds' in d else 0
    if done_round >= args.round and not args.force:
        print(f'[skip] {out_f} (round {done_round} done)', flush=True)
        return

    t0 = time.perf_counter()
    spec = MODELS[model]
    H1, H2, j1, j2 = spec.build(pt['p1'], pt['p2'])
    collective = bool(d['collective']) if 'collective' in d else True
    prob = ReplicaProblem(H1, H2, j1, j2, pt['dim'], collective=collective)
    S0 = np.asarray(d[FRAME_KEY], float)
    F0 = float(d[RATE_KEY])

    # ---- 1. the neighbours' frames at this point ---------------------------
    cands = []
    for q in neighbours(plan, pid, args.n_neighbours):
        got = load_frame(point_file(args.out_dir, model, plan[q]))
        if got is None:
            continue
        try:
            v, _ = evaluate(got[0], prob)
        except Exception:                                   # noqa: BLE001
            continue
        if np.isfinite(v):
            cands.append((float(v), q, got[0]))
    cands.sort(key=lambda t: t[0])
    mu_xeval = cands[0][0] if cands else float('nan')

    # ---- 2. polish the promising ones --------------------------------------
    best_F, best_S, best_label, best_src = F0, S0, None, None
    limit = F0 + args.margin * abs(F0) + args.min_gain
    for v, q, Sq in cands[:max(args.n_polish, 0)]:
        if v > limit:
            break
        vp, Sp, tag = polish_frame(Sq, prob, smooth_iters=args.smooth_iters,
                                   bundle_iters=args.bundle_iters,
                                   verbose=args.verbose)
        if args.verbose:
            print(f'  from {point_tag(plan[q])}: {v:.6e} -> {vp:.6e}', flush=True)
        if vp < best_F - args.min_gain:
            best_F, best_S = float(vp), Sp
            best_label, best_src = 'xeval' + tag, point_tag(plan[q])
    changed = best_label is not None
    if changed and not args.no_certify:
        F_ref, _ = evaluate(best_S, prob, None, method='lp')
        if np.isfinite(F_ref) and F_ref > best_F + 1e-7:
            best_F = float(F_ref)
        if not (best_F < F0 - args.min_gain):
            changed = False                     # the LP did not confirm the gain
        else:
            d['mu_reference'] = float(F_ref)

    # ---- 3. write ------------------------------------------------------------
    if changed:
        if f'rate_first_{NQ}' not in d:
            d[f'rate_first_{NQ}'] = F0
            d[f'label_first_{NQ}'] = str(d[f'label_{NQ}']) if f'label_{NQ}' in d else ''
        d[RATE_KEY] = float(best_F)
        d[FRAME_KEY] = np.asarray(best_S, float)
        d[f'label_{NQ}'] = str(best_label)
        d['xeval_src'] = str(best_src)
        d['mu_polish'] = float(best_F)
        d['op_norm_max'] = float(operator_norms(best_S)[1:].max())
    if not args.no_marginal and (changed or f'marginal_status_{NQ}' not in d
                                 or args.force):
        mm, status, ncol = marginal_mean_rate(np.asarray(d[FRAME_KEY], float),
                                              prob, return_status=True)
        d[f'mean_marginal_{NQ}'] = mm
        d[f'marginal_status_{NQ}'] = str(status)
        d[f'marginal_cols_{NQ}'] = int(ncol)
    d['mu_xeval'] = float(mu_xeval)
    d['xeval_rounds'] = int(args.round)
    d['t_xeval'] = (float(d['t_xeval']) if 't_xeval' in d else 0.0) \
        + (time.perf_counter() - t0)
    tmp = out_f.with_suffix('.tmp.npz')
    np.savez(tmp, **d)
    os.replace(tmp, out_f)                      # never leave a half-written file
    status = str(d[f'marginal_status_{NQ}']) if f'marginal_status_{NQ}' in d else '-'
    print(f'  {point_tag(pt)}: stored {F0:.5f}, best neighbour frame '
          f'{mu_xeval:.5f}, now {float(d[RATE_KEY]):.5f}'
          + (f' [{best_label} from {best_src}]' if changed else ' [kept]')
          + f'; lemma check: {status}  ({time.perf_counter() - t0:.0f}s)',
          flush=True)


def run_point(model: str, pid: int, pt: dict, plan, args) -> None:
    try:
        xeval_point(model, pid, pt, plan, args)
    except Exception as e:                                  # noqa: BLE001
        print(f'  ERROR at plan id {pid} ({point_tag(pt)}): '
              f'{type(e).__name__}: {e}', flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    add_plan_args(p)
    p.add_argument('--task_id', type=int, default=None)
    p.add_argument('--n_chunks', type=int, default=1,
                   help='<=1: task_id is a plan id; otherwise the plan is '
                        'strided over n_chunks array tasks')
    p.add_argument('--round', type=int, default=1,
                   help='round number; points already at this round are skipped')
    p.add_argument('--n_neighbours', type=int, default=8)
    p.add_argument('--n_polish', type=int, default=2,
                   help='neighbour frames polished per point (best first)')
    p.add_argument('--margin', type=float, default=0.02,
                   help='polish a neighbour frame whose rate here is below '
                        '(1 + margin) x the stored rate')
    p.add_argument('--min_gain', type=float, default=1e-6,
                   help='smallest improvement that replaces the stored frame')
    p.add_argument('--smooth_iters', type=int, default=300)
    p.add_argument('--bundle_iters', type=int, default=40)
    p.add_argument('--no_certify', action='store_true',
                   help='skip the per-column LP confirmation of a new frame')
    p.add_argument('--no_marginal', action='store_true')
    p.add_argument('--force', action='store_true',
                   help='handle points that already carry this round')
    p.add_argument('--verbose', action='store_true')
    args = p.parse_args()

    plan = build_plan(args.model, args.dims, args.stride, args.line_vals,
                      args.line_fixed)
    n_total = len(plan)
    if args.task_id is None:
        sys.exit('--task_id is required')
    if args.n_chunks <= 1:
        if not (0 <= args.task_id < n_total):
            sys.exit(f'task_id must be in [0, {n_total})')
        run_point(args.model, args.task_id, plan[args.task_id], plan, args)
        return
    if not (0 <= args.task_id < args.n_chunks):
        sys.exit(f'chunk id must be in [0, {args.n_chunks})')
    ids = list(range(args.task_id, n_total, args.n_chunks))
    print(f'[xeval round {args.round}, chunk {args.task_id}/{args.n_chunks}] '
          f'{args.model}: {len(ids)} of {n_total} points', flush=True)
    for pid in ids:
        run_point(args.model, pid, plan[pid], plan, args)


if __name__ == '__main__':
    main()

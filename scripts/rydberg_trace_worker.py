"""
Trace two sharp features of the Rydberg-chain rate (V = 3) across the
dephasing rate, at d_ext 8 and 12:
  - the EDGE of the flat window near Delta = 0 (and, by the exact mirror
    symmetry Delta <-> 2V - Delta, near 2V);
  - the WEDGE, the V-shaped dip of the rate around Delta = V.

Fine grid (one point per task): rows gamma_phi = 0, 0.4, 0.8, 1.2, 1.6;
Delta = -1 .. V in steps of 0.125 (33 points per row, 165 in all).  Delta > V
is not computed: the model at Delta and 2V - Delta is the same up to a flip
of every spin, which maps a frame S to diag(1, 1, -1, -1) S at the same rate.

Starts come from the coarse map of the earlier runs (rydberg_rate_worker,
rydberg_cuts_worker, rydberg_heavy12_worker; folder
<coarse_root>/ryd_V3_s<stride>/, read only): the stored d8 and d12 frames of
the coarse points next to the fine point and of their mirror points.

Stages (--stage), each one array over the 165 points:
  seed    d8, then d12 at every point.  d8 starts: coarse d8 and d12 frames
          (trimmed), the seed library.  d12 starts: coarse d12 frames, this
          point's d8 frame extended by kicked copies of its columns (never a
          plain padding: repeated columns stay repeated under the polish),
          the d8 frame plus clock phases, the library.  The best --n_polish
          are polished, then --hops kicks, each followed by a polish.
          -> pt_<id>_<ir>_seed_d<m>.npz
  refine  one round (--round) at --d_ext: starts = own frame, the frames of
          the fine neighbours (+-1, +-2 along the row, +-1 in the rows above
          and below), at d12 also the own d8 frame split; polish + hops.
          Written only if the certified rate drops by more than --min_gain.
          -> pt_<id>_<ir>_ref_d<m>_r<NN>.npz  (rate_<m>_prev = before)
          --row_radius widens the along-row neighbours (default 2), --cross_rows
          takes the neighbours (Delta index +-1, 0) from that many rows above and
          below (default 1; 0 = every row).
--rows <ir ...> restricts the points worked on to those rows (row indices of
--gammas, which must stay the full list so the indices and file names match);
the other rows are still read as neighbours.  Used by the row-refine run
(scripts/submit_rydberg_trace_rows.sh).
--tag <suffix> writes to <out_root>/trace_V<V><suffix>/ instead (a separate
set of rows, e.g. _lo for gamma_phi 0.1, 0.2, 0.3), and the collect then
writes rydberg_trace_V<V><suffix>*.  --seed_trace <folder> adds, at seed and
refine, the frames of an existing trace folder at the SAME Delta index (rows
--seed_trace_rows), e.g. the gamma_phi = 0 and 0.4 rows of trace_V3; the two
traces must share --d_min and --d_step.
Output: <out_root>/trace_V<V>/  (ix = Delta index, iy = row index in every
file name and header, so rate_complex_worker.best_in reads it).

Usage:
    python scripts/rydberg_trace_worker.py --stage seed --task_id 0 --n_chunks 165
    python scripts/rydberg_trace_worker.py --stage refine --d_ext 12 --round 1 --task_id 0 --n_chunks 165
    python scripts/rydberg_trace_worker.py --dry_run
    python scripts/rydberg_trace_worker.py --smoke --out_root results_rate_rydberg/_smoke_trace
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
from trotter_lindbladian_scan import MODEL_RYDC_Z                           # noqa: E402
from framability_rate import RATE_VERSION                                  # noqa: E402
from framability_rate_global import bundle_rate_polish, RATE_GLOBAL_VERSION  # noqa: E402
import rate_complex_worker as rcw                                          # noqa: E402
import rydberg_rate_worker as rw                                           # noqa: E402
import rydberg_cuts_worker as cw                                           # noqa: E402
import rydberg_heavy12_worker as hw                                        # noqa: E402

#   1.0 : first version (seed + refine on the fine (Delta, gamma_phi) rows)
#   1.1 : --rows, --row_radius, --cross_rows (row-refine run on gamma_phi 0.4, 0.8)
#   1.2 : --tag (separate folder), --seed_trace / --seed_trace_rows (starts from
#         another trace folder at the same Delta)
PIPELINE_VERSION = '1.2'
D_EXTS = (8, 12)
TOL = rcw.TOL
RATE_TOL = rcw.RATE_TOL


# ---------------------------------------------------------------------------
#  Grid
# ---------------------------------------------------------------------------
def fine_grid(args):
    deltas = np.round(np.arange(args.d_min, args.V + 1e-9, args.d_step), 9)
    return deltas, np.round(np.asarray(args.gammas, float), 9)


def point_list(args) -> list:
    """(id, ir) row by row; with fewer tasks than points, task t takes
    points t, t + n_chunks, ..."""
    deltas, gammas = fine_grid(args)
    rows = range(len(gammas)) if not getattr(args, 'rows', None) else args.rows
    bad = [r for r in rows if not 0 <= r < len(gammas)]
    if bad:
        sys.exit(f'--rows {bad} outside 0 .. {len(gammas) - 1} (rows of --gammas)')
    return [(i, r) for r in rows for i in range(len(deltas))]


def folder(args) -> Path:
    return Path(args.out_root) / f'trace_V{args.V:g}{getattr(args, "tag", "")}'


def coarse_folder(args) -> Path:
    return rw.model_dir(args.coarse_root, args.coarse_model, args.stride)


def header(i: int, r: int, args) -> dict:
    deltas, gammas = fine_grid(args)
    d, g = float(deltas[i]), float(gammas[r])
    return {'model': f'ryd_trace_V{args.V:g}', 'ix': i, 'iy': r, 'p1': d, 'p2': g,
            'delta': d, 'gamma_phi': g, 'V': args.V, 'dim': MODEL_RYDC_Z // 2,
            'd_step': args.d_step}


def generator(i: int, r: int, args) -> np.ndarray:
    deltas, gammas = fine_grid(args)
    return hw.ryd_generator(args.V, float(deltas[i]), float(gammas[r]))


def save(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + '.tmp.npz')
    np.savez(tmp, rate_version=RATE_VERSION, rate_global_version=RATE_GLOBAL_VERSION,
             trace_pipeline_version=PIPELINE_VERSION, **kw)
    os.replace(tmp, path)                      # never leave a half-written file


# ---------------------------------------------------------------------------
#  Starts
# ---------------------------------------------------------------------------
def coarse_seeds(i: int, r: int, m: int, args) -> list:
    """Stored d_ext-k frames (k = m and the other size) of the coarse points
    that bracket this point in Delta (same gamma_phi), and of the coarse
    points bracketing its mirror 2V - Delta (mapped back)."""
    deltas, gammas = fine_grid(args)
    p1, p2 = rw.grid(args.coarse_model, args.stride)
    jy = np.flatnonzero(np.isclose(p2, gammas[r]))
    if not len(jy):
        return []
    jy = int(jy[0])
    cf = coarse_folder(args)
    out = []
    for target, mirror in ((deltas[i], False), (MODEL_RYDC_Z * args.V - deltas[i], True)):
        for jx in sorted({int(np.searchsorted(p1, target - 1e-9)) - 1,
                          int(np.searchsorted(p1, target - 1e-9))}):
            if not 0 <= jx < len(p1):
                continue
            for k in (m,) + tuple(x for x in D_EXTS if x != m):
                # own row; d12 frames exist only on the coarse cuts, so the
                # d12 frames of every other row at this Delta are starts too
                rows = [jy] + ([y for y in range(len(p2)) if y != jy] if k == 12 else [])
                for y in rows:
                    S = rcw.best_in(cf, jx, y, k)[1]
                    if S is not None:
                        out.append((f'coarse{" mirror" if mirror else ""} ({jx},{y}) d{k}',
                                    cw.MIRROR @ np.asarray(S) if mirror else S))
    return out


def trace_seeds(i: int, m: int, args) -> list:
    """Frames (d_ext m and the other size) of another trace folder at the same
    Delta index, rows --seed_trace_rows (read only)."""
    src = getattr(args, 'seed_trace', None)
    if not src:
        return []
    out = []
    for y in args.seed_trace_rows:
        for k in (m,) + tuple(x for x in D_EXTS if x != m):
            S = rcw.best_in(Path(src), i, y, k)[1]
            if S is not None:
                out.append((f'trace ({i},{y}) d{k}', S))
    return out


def run_search(A, m: int, seeds, args, rng, t_end: float, best=(np.inf, None, '')):
    cands = rcw.evaluate_seeds(A, m, seeds)
    if not cands and best[1] is None:
        return np.inf, None, 'none', 0
    if cands and cands[0][0] < best[0]:
        best = (cands[0][0], cands[0][2], cands[0][1])
    v, S, lab = hw.polish_and_hop(A, cands, args.n_polish, args.polish_iters, args.hops,
                                  args.scales, rng, t_end, best)
    return v, S, lab, len(cands)


# ---------------------------------------------------------------------------
#  Stages
# ---------------------------------------------------------------------------
def stage_seed(i: int, r: int, args) -> None:
    fold = folder(args)
    A = generator(i, r, args)
    hdr = header(i, r, args)
    for m in args.d_exts:
        out_f = fold / f'pt_{i:03d}_{r:03d}_seed_d{m}.npz'
        if out_f.exists() and not args.force:
            continue
        t0 = time.perf_counter()
        t_end = time.time() + getattr(args, f'max_seconds{m}')
        rng = np.random.default_rng([args.seed, i, r, m])
        seeds = coarse_seeds(i, r, m, args) + trace_seeds(i, m, args)
        smaller = [k for k in D_EXTS if k < m]
        for k in smaller:
            v_k, S_k, _ = rcw.best_in(fold, i, r, k)
            if S_k is not None:
                seeds += hw.split_seeds(None, S_k, args.split_eps, args.split_draws, rng)
                seeds += [(lab, S) for lab, S in hw.augment_seeds(S_k, None)
                          if S.shape[1] == m]
        seeds += rcw.library_seeds(A, m, True)
        v, S, lab, n_c = run_search(A, m, seeds, args, rng, t_end)
        mu = rcw.certify(S, A) if S is not None else np.inf
        mu = max(mu, v) if np.isfinite(mu) else mu
        save(out_f, **hdr, **{f'rate_{m}': mu, f'S_{m}': S, f'label_{m}': f'seed: {lab}',
                              f'imag_{m}': rcw.imag_fraction(S) if S is not None else np.nan,
                              'n_candidates': n_c, 't': time.perf_counter() - t0})
        print(f'  saved {out_f.name} (Delta {hdr["delta"]:g}, gamma_phi {hdr["gamma_phi"]:g}): '
              f'd{m}={mu:.5f} [{lab}] ({n_c} starts, {time.perf_counter() - t0:.0f}s)', flush=True)


def neighbours(i: int, r: int, args) -> list:
    deltas, gammas = fine_grid(args)
    rr = getattr(args, 'row_radius', 2)
    cr = getattr(args, 'cross_rows', 1)
    cr = len(gammas) if cr <= 0 else cr
    cand = [(i + di, r) for di in range(-rr, rr + 1) if di] + \
           [(i + di, r + dr) for dr in range(-cr, cr + 1) if dr for di in (-1, 0, 1)]
    return [(a, b) for a, b in cand if 0 <= a < len(deltas) and 0 <= b < len(gammas)]


def stage_refine(i: int, r: int, args) -> None:
    m, rd = args.d_ext, args.round
    fold = folder(args)
    out_f = fold / f'pt_{i:03d}_{r:03d}_ref_d{m}_r{rd:02d}.npz'
    if out_f.exists() and not args.force:
        return
    own_v, own_S, own_lab = rcw.best_in(fold, i, r, m)
    if own_v <= RATE_TOL:
        return
    t0 = time.perf_counter()
    t_end = time.time() + getattr(args, f'max_seconds_ref{m}')
    A = generator(i, r, args)
    rng = np.random.default_rng([args.seed, i, r, m, rd, 7])
    seeds = [(own_lab, own_S)] if own_S is not None else []
    for a, b in neighbours(i, r, args):
        S = rcw.best_in(fold, a, b, m)[1]
        if S is not None:
            seeds.append((f'nb ({a},{b})', S))
    seeds += trace_seeds(i, m, args)
    for k in D_EXTS:
        if k < m:
            S_k = rcw.best_in(fold, i, r, k)[1]
            if S_k is not None:
                seeds += hw.split_seeds(None, S_k, args.split_eps[:2], 1, rng)
    v, S, lab, _ = run_search(A, m, seeds, args, rng, t_end)
    if S is None or v >= own_v - args.min_gain:
        return
    mu = rcw.certify(S, A)
    if not np.isfinite(mu) or max(mu, v) >= own_v - args.min_gain:
        return
    mu = max(mu, v)
    save(out_f, **header(i, r, args),
         **{f'rate_{m}': mu, f'rate_{m}_prev': own_v, f'S_{m}': S, f'label_{m}': lab,
            f'imag_{m}': rcw.imag_fraction(S), 'round': rd, 't': time.perf_counter() - t0})
    print(f'  saved {out_f.name}: d{m} {own_v:.5f} -> {mu:.5f} [{lab}] '
          f'({time.perf_counter() - t0:.0f}s)', flush=True)


STAGES = {'seed': stage_seed, 'refine': stage_refine}


# ---------------------------------------------------------------------------
#  Smoke test
# ---------------------------------------------------------------------------
def smoke(args) -> None:
    """Two neighbouring points of the first row with budgets of seconds:
    seed at d8 and d12, one refine round at each; reads the real coarse
    folder, writes only under --out_root.  Also checks the mirror map on the
    fine generator."""
    cf = coarse_folder(args)
    if not any(cf.glob('pt_*.npz')):
        raise RuntimeError(f'smoke: no coarse frames in {cf}')
    args.force = True
    args.split_draws, args.n_polish, args.polish_iters, args.hops = 1, 1, 2, 1
    args.max_seconds8 = args.max_seconds12 = 600.0
    args.max_seconds_ref8 = args.max_seconds_ref12 = 300.0
    for i in (0, 1):
        stage_seed(i, 0, args)
    for m in D_EXTS:
        args.d_ext, args.round = m, 1
        for i in (0, 1):
            stage_refine(i, 0, args)
    for i in (0, 1):
        for m in D_EXTS:
            v = rcw.best_in(folder(args), i, 0, m)[0]
            if not np.isfinite(v):
                raise RuntimeError(f'smoke: no finite d{m} rate at point {i}')
            print(f'smoke: point {i} d{m} = {v:.5f}', flush=True)
    deltas, gammas = fine_grid(args)
    S = rcw.best_in(folder(args), 0, 0, 8)[1]
    from framability_rate_global import frame_rate_value
    a = frame_rate_value(S, generator(0, 0, args))
    b = frame_rate_value(cw.MIRROR @ S, hw.ryd_generator(args.V, MODEL_RYDC_Z * args.V - deltas[0],
                                                          gammas[0]))
    print(f'smoke: mirror check {a:.6f} vs {b:.6f}', flush=True)
    if abs(a - b) > 1e-4 * max(1.0, abs(a)):
        raise RuntimeError('smoke: the mirror map changed the rate')
    print('smoke: OK', flush=True)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=sorted(STAGES), default='seed')
    p.add_argument('--V', type=float, default=3.0)
    p.add_argument('--gammas', type=float, nargs='+', default=[0.0, 0.4, 0.8, 1.2, 1.6])
    p.add_argument('--d_min', type=float, default=-1.0)
    p.add_argument('--d_step', type=float, default=0.125)
    p.add_argument('--d_exts', type=int, nargs='+', default=list(D_EXTS))
    p.add_argument('--out_root', default='results_rate_rydberg')
    p.add_argument('--coarse_root', default='results_rate_rydberg')
    p.add_argument('--coarse_model', default='ryd_V3')
    p.add_argument('--stride', type=int, default=2, help='stride of the coarse map')
    p.add_argument('--task_id', type=int, default=0)
    p.add_argument('--n_chunks', type=int, default=1)
    p.add_argument('--point', default=None, help='id:ir (Delta index, row index)')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--force', action='store_true')
    p.add_argument('--split_eps', type=float, nargs='+', default=[0.02, 0.05, 0.1, 0.2])
    p.add_argument('--split_draws', type=int, default=2)
    p.add_argument('--n_polish', type=int, default=4)
    p.add_argument('--polish_iters', type=int, default=120)
    p.add_argument('--hops', type=int, default=12)
    p.add_argument('--scales', type=float, nargs='+', default=[0.02, 0.06, 0.15, 0.3])
    p.add_argument('--max_seconds8', type=float, default=1800.0)
    p.add_argument('--max_seconds12', type=float, default=7200.0)
    p.add_argument('--d_ext', type=int, choices=D_EXTS, default=12)
    p.add_argument('--round', type=int, default=1)
    p.add_argument('--max_seconds_ref8', type=float, default=1200.0)
    p.add_argument('--max_seconds_ref12', type=float, default=3600.0)
    p.add_argument('--min_gain', type=float, default=1e-6)
    p.add_argument('--tag', default='', help='folder suffix: <out_root>/trace_V<V><tag>/')
    p.add_argument('--seed_trace', default=None,
                   help='another trace folder whose frames at the same Delta are starts')
    p.add_argument('--seed_trace_rows', type=int, nargs='+', default=[0, 1, 2, 3, 4],
                   help='row indices of --seed_trace to take')
    p.add_argument('--rows', type=int, nargs='+', default=None,
                   help='work only on these row indices (of --gammas)')
    p.add_argument('--row_radius', type=int, default=2,
                   help='refine: neighbours +-1 .. +-row_radius along the row')
    p.add_argument('--cross_rows', type=int, default=1,
                   help='refine: neighbours from this many rows above/below (0 = all)')
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.smoke:
        smoke(args)
        return
    pts = point_list(args)
    n = max(args.n_chunks, 1)
    if args.dry_run:
        deltas, gammas = fine_grid(args)
        sizes = [len(pts[t::n]) for t in range(n)]
        print(f'[dry run] {len(pts)} points ({len(gammas)} rows x {len(deltas)} Delta values, '
              f'Delta {deltas[0]:g} .. {deltas[-1]:g} step {args.d_step:g}; rows gamma_phi '
              f'{", ".join(f"{g:g}" for g in gammas)}) over {n} tasks '
              f'({min(sizes)} to {max(sizes)} per task)')
        print(f'  coarse frames from {coarse_folder(args)}')
        for t in list(range(min(n, 3))) + ([n - 1] if n > 3 else []):
            print(f'  task {t}: ' + ', '.join(f'(Delta {deltas[i]:g}, gamma_phi {gammas[r]:g})'
                                             for i, r in pts[t::n]))
        i, r = 8, 2
        print(f'  starts of (Delta {deltas[i]:g}, gamma_phi {gammas[r]:g}) at d12 from the coarse map: '
              + ', '.join(lab for lab, _ in coarse_seeds(i, r, 12, args)))
        return
    run = STAGES[args.stage]
    if args.point:
        i, r = (int(x) for x in args.point.split(':'))
        run(i, r, args)
        return
    if not (0 <= args.task_id < n):
        sys.exit(f'task_id must be in [0, {n})')
    mine = pts[args.task_id::n]
    print(f'[rydberg trace {args.stage}'
          + (f' d{args.d_ext} r{args.round}' if args.stage == 'refine' else '')
          + f'] chunk {args.task_id}/{n}: {len(mine)} of {len(pts)} points', flush=True)
    for i, r in mine:
        try:
            run(i, r, args)
        except Exception as e:                              # noqa: BLE001
            print(f'  ERROR point ({i},{r}): {type(e).__name__}: {e}', flush=True)


if __name__ == '__main__':
    main()

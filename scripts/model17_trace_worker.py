"""
Positive test of the "kinks of the rate" method on model17, the dissipative
Ising model of arXiv:1606.08863 (H = -Delta Z - J XX, decay S^-; axes
g = gamma/zJ, d = Delta/zJ).  Mean field has a ferromagnetic dome
g_MF(d) = 4 sqrt(d (1 - d)) (top g = 2 at d = 1/2).  The question: does the
rate, at d_ext 8 and 12, change slope where a row at fixed d crosses the dome?

The coarse run (model17_rate_worker, d4/6/8, g step 0.2) is too noisy to say
(slope changes of +-0.3 scattered along every row at d6 and d8).  This
pipeline computes fine rows instead:
  rows d = 0.1, 0.25, 0.5, 0.75, 0.9 (g_MF = 1.2, 1.73, 2, 1.73, 1.2),
  g = 0 .. 4 in steps of 0.125 (33 points per row, 165 in all; the zero edge
  of the coarse d8 rate lies between g = 3.2 and 4.8 on these rows).

Starts come from the coarse run (read only): <coarse_root>/model17,
model17_real and model17_d12, every stored d_ext, at the coarse points that
bracket the fine point in g on the same d column and on the columns d +- 0.05.
A smaller frame is grown to d_ext m by copies of its own columns that are
kicked apart (never plain padding: repeated columns stay repeated under the
polish); at d12 also the d8 frame plus clock phases (rydberg_heavy12_worker).

Stages (--stage), each one array over the 165 points:
  seed    d8, then d12 at every point; best --n_polish starts polished, then
          --hops kicks each followed by a polish; certified.
          -> pt_<ig>_<ir>_seed_d<m>.npz
  refine  one round (--round) at --d_ext: starts = own frame, the fine
          neighbours (+-1, +-2 along the row, +-1 row), at d12 the own d8
          frame grown; written only if the certified rate drops by more than
          --min_gain.  -> pt_<ig>_<ir>_ref_d<m>_r<NN>.npz (rate_<m>_prev)
Output: <out_root>/model17_trace/ (ix = g index, iy = row index in the file
names and headers, so rate_complex_worker.best_in reads it).

Usage:
    python scripts/model17_trace_worker.py --stage seed --task_id 0 --n_chunks 165
    python scripts/model17_trace_worker.py --stage refine --d_ext 12 --round 1 --task_id 0 --n_chunks 165
    python scripts/model17_trace_worker.py --dry_run
    python scripts/model17_trace_worker.py --smoke --out_root results_rate_model17/_smoke_trace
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
from framability_rate import RATE_VERSION                                  # noqa: E402
from framability_rate_global import RATE_GLOBAL_VERSION                    # noqa: E402
import rate_complex_worker as rcw                                          # noqa: E402
import rydberg_heavy12_worker as hw                                        # noqa: E402
import model17_rate_worker as m17                                          # noqa: E402

#   1.0 : first version (seed + refine on fine rows at fixed d)
PIPELINE_VERSION = '1.0'
D_EXTS = (8, 12)
COARSE_DEXTS = (4, 6, 8, 12)
COARSE_TRACKS = ('model17', 'model17_real', 'model17_d12')
TOL = rcw.TOL
RATE_TOL = rcw.RATE_TOL


def g_mf(d):
    """Mean-field ferromagnetic boundary g^2 = 16 d (1 - d); nan outside 0 < d < 1."""
    d = np.asarray(d, float)
    with np.errstate(invalid='ignore'):
        return np.where((d > 0) & (d < 1), 4.0 * np.sqrt(d * (1.0 - d)), np.nan)


# ---------------------------------------------------------------------------
#  Grid, folders
# ---------------------------------------------------------------------------
def fine_grid(args):
    gs = np.round(np.arange(args.g_min, args.g_max + 1e-9, args.g_step), 9)
    return gs, np.round(np.asarray(args.ds, float), 9)


def point_list(args) -> list:
    """(ig, ir) row by row; with fewer tasks than points, task t takes
    points t, t + n_chunks, ..."""
    gs, ds = fine_grid(args)
    return [(i, r) for r in range(len(ds)) for i in range(len(gs))]


def folder(args) -> Path:
    return Path(args.out_root) / 'model17_trace'


def header(i: int, r: int, args) -> dict:
    gs, ds = fine_grid(args)
    g, d = float(gs[i]), float(ds[r])
    return {'model': 'model17_trace', 'ix': i, 'iy': r, 'p1': g, 'p2': d,
            'g': g, 'd': d, 'g_mf': float(g_mf(d)), 'g_step': args.g_step}


def generator(i: int, r: int, args) -> np.ndarray:
    gs, ds = fine_grid(args)
    return m17.generator(float(gs[i]), float(ds[r]))


def save(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + '.tmp.npz')
    np.savez(tmp, rate_version=RATE_VERSION, rate_global_version=RATE_GLOBAL_VERSION,
             trace_pipeline_version=PIPELINE_VERSION, **kw)
    os.replace(tmp, path)                      # never leave a half-written file


# ---------------------------------------------------------------------------
#  Starts
# ---------------------------------------------------------------------------
def grow(S, m: int, eps_list, n_draws: int, rng, label: str) -> list:
    """S (k <= m columns) grown to m columns by kicked copies of its own free
    columns; k == m returns S once; k > m returns [] (trimming is done by
    evaluate_seeds)."""
    S = np.asarray(S, complex)
    k = S.shape[1]
    if k == m:
        return [(label, S)]
    if k > m:
        return [(label, S)]                    # evaluate_seeds trims
    free = np.arange(1, k)
    out = []
    for eps in eps_list:
        for j in range(n_draws):
            pick = rng.choice(free, size=m - k, replace=len(free) < m - k)
            T = hw.kick_columns(np.hstack([S, S[:, pick]]), list(range(k, m)), eps, rng)
            out.append((f'{label} grown eps{eps:g} #{j}', T))
    return out


def coarse_seeds(i: int, r: int, m: int, args, rng) -> list:
    gs, ds = fine_grid(args)
    p1, p2 = m17.grid()
    jd = int(np.argmin(np.abs(p2 - ds[r])))
    cols = [y for y in (jd - 1, jd, jd + 1) if 0 <= y < len(p2)]
    jg = int(np.searchsorted(p1, gs[i] - 1e-9))
    xs = sorted({x for x in (jg - 1, jg) if 0 <= x < len(p1)})
    out = []
    for trk in COARSE_TRACKS:
        cf = Path(args.coarse_root) / trk
        if not cf.is_dir():
            continue
        for x in xs:
            for y in cols:
                for k in COARSE_DEXTS:
                    S = rcw.best_in(cf, x, y, k)[1]
                    if S is None:
                        continue
                    lab = f'coarse {trk} ({x},{y}) d{k}'
                    out += grow(S, m, args.split_eps[:2], 1, rng, lab)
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
        seeds = coarse_seeds(i, r, m, args, rng)
        for k in D_EXTS:
            if k < m:
                S_k = rcw.best_in(fold, i, r, k)[1]
                if S_k is not None:
                    seeds += grow(S_k, m, args.split_eps, args.split_draws, rng, f'own d{k}')
                    if m == hw.M:
                        seeds += hw.augment_seeds(S_k, None)
        seeds += rcw.library_seeds(A, m, True)
        v, S, lab, n_c = run_search(A, m, seeds, args, rng, t_end)
        mu = rcw.certify(S, A) if S is not None else np.inf
        mu = max(mu, v) if np.isfinite(mu) else mu
        save(out_f, **hdr, **{f'rate_{m}': mu, f'S_{m}': S, f'label_{m}': f'seed: {lab}',
                              f'imag_{m}': rcw.imag_fraction(S) if S is not None else np.nan,
                              'n_candidates': n_c, 't': time.perf_counter() - t0})
        print(f'  saved {out_f.name} (g {hdr["g"]:g}, d {hdr["d"]:g}): d{m}={mu:.5f} [{lab}] '
              f'({n_c} starts, {time.perf_counter() - t0:.0f}s)', flush=True)


def neighbours(i: int, r: int, args) -> list:
    gs, ds = fine_grid(args)
    cand = [(i + di, r) for di in (-2, -1, 1, 2)] + \
           [(i + di, r + dr) for dr in (-1, 1) for di in (-1, 0, 1)]
    return [(a, b) for a, b in cand if 0 <= a < len(gs) and 0 <= b < len(ds)]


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
    for k in D_EXTS:
        if k < m:
            S_k = rcw.best_in(fold, i, r, k)[1]
            if S_k is not None:
                seeds += grow(S_k, m, args.split_eps[:2], 1, rng, f'own d{k}')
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
    """Two neighbouring points of the first row with budgets of minutes:
    seed at d8 and d12, one refine round at each; reads the real coarse
    folders, writes only under --out_root.  Also checks that a fine point on
    the coarse grid gets the coarse generator, and that the stored coarse d8
    rate there is reproduced by its frame."""
    cf = Path(args.coarse_root) / 'model17'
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
    gs, ds = fine_grid(args)
    p1, p2 = m17.grid()
    i = int(np.argmin(np.abs(gs - p1[5])))     # g = 1.0 is on both grids (fine step 0.125, coarse 0.2)
    x, y = int(np.argmin(np.abs(p1 - gs[i]))), int(np.argmin(np.abs(p2 - ds[0])))
    if not (np.isclose(gs[i], p1[x]) and np.isclose(ds[0], p2[y])):
        raise RuntimeError('smoke: test point is not on the coarse grid')
    if not np.allclose(generator(i, 0, args), m17.generator(p1[x], p2[y])):
        raise RuntimeError('smoke: fine and coarse generators differ')
    from framability_rate_global import frame_rate_value
    v8, S8, _ = rcw.best_in(cf, x, y, 8)
    if S8 is not None:
        a = frame_rate_value(S8, generator(i, 0, args))
        print(f'smoke: coarse d8 at (g {p1[x]:g}, d {p2[y]:g}) stored {v8:.5f}, '
              f're-evaluated {a:.5f}', flush=True)
        if a > v8 + 1e-4 * max(1.0, abs(v8)):
            raise RuntimeError('smoke: stored coarse rate not reproduced')
    print('smoke: OK', flush=True)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=sorted(STAGES), default='seed')
    p.add_argument('--ds', type=float, nargs='+', default=[0.1, 0.25, 0.5, 0.75, 0.9])
    p.add_argument('--g_min', type=float, default=0.0)
    p.add_argument('--g_max', type=float, default=4.0)
    p.add_argument('--g_step', type=float, default=0.125)
    p.add_argument('--d_exts', type=int, nargs='+', default=list(D_EXTS))
    p.add_argument('--out_root', default='results_rate_model17')
    p.add_argument('--coarse_root', default='results_rate_model17')
    p.add_argument('--task_id', type=int, default=0)
    p.add_argument('--n_chunks', type=int, default=1)
    p.add_argument('--point', default=None, help='ig:ir (g index, row index)')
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
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.smoke:
        smoke(args)
        return
    pts = point_list(args)
    n = max(args.n_chunks, 1)
    if args.dry_run:
        gs, ds = fine_grid(args)
        sizes = [len(pts[t::n]) for t in range(n)]
        print(f'[dry run] {len(pts)} points ({len(ds)} rows x {len(gs)} g values, g {gs[0]:g} .. '
              f'{gs[-1]:g} step {args.g_step:g}; rows d {", ".join(f"{d:g}" for d in ds)}; '
              f'g_MF {", ".join(f"{x:.3f}" for x in g_mf(ds))}) over {n} tasks '
              f'({min(sizes)} to {max(sizes)} per task)')
        for t in list(range(min(n, 3))) + ([n - 1] if n > 3 else []):
            print(f'  task {t}: ' + ', '.join(f'(g {gs[i]:g}, d {ds[r]:g})' for i, r in pts[t::n]))
        i, r = 13, 2
        rng = np.random.default_rng(0)
        labs = [lab for lab, _ in coarse_seeds(i, r, 12, args, rng)]
        print(f'  {len(labs)} coarse starts of (g {gs[i]:g}, d {ds[r]:g}) at d12, e.g.: '
              + ', '.join(labs[:6]))
        return
    run = STAGES[args.stage]
    if args.point:
        i, r = (int(x) for x in args.point.split(':'))
        run(i, r, args)
        return
    if not (0 <= args.task_id < n):
        sys.exit(f'task_id must be in [0, {n})')
    mine = pts[args.task_id::n]
    print(f'[model17 trace {args.stage}'
          + (f' d{args.d_ext} r{args.round}' if args.stage == 'refine' else '')
          + f'] chunk {args.task_id}/{n}: {len(mine)} of {len(pts)} points', flush=True)
    for i, r in mine:
        try:
            run(i, r, args)
        except Exception as e:                              # noqa: BLE001
            print(f'  ERROR point ({i},{r}): {type(e).__name__}: {e}', flush=True)


if __name__ == '__main__':
    main()

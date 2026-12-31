"""
Map of the wedge at Delta = V of the Rydberg-chain rate (steps 1 and 2 of
rydberg_kink_solid_plan.md).

Step 0 (scripts/rydberg_step0.py) found that the wedge edge is where the
optimal frame switches from a real, Pauli-type frame (inside, pays the
detuning) to a coherence frame (plateau, absorbs it), that the inside frame
is saturated at six elements, and that the plateau still drops with d_ext
near the opening of the wedge.  This run maps the wedge region and its
dependence on d_ext and on V.

Grid: x = V - Delta = 0 .. 3 in steps of 0.125 (25 values; Delta > V follows
from the exact mirror symmetry), on three sets of rows:
    V3    V = 3    gamma_phi = 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0, 2.4
    V1p5  V = 1.5  gamma_phi = 0.6, 0.8, 1.6
    V6    V = 6    gamma_phi = 1.6, 2.4, 3.2
(the same gamma_phi = 1.6 at all three V, and the same gamma_phi / V = 0.4
and 0.533 at all three V).  350 points.
    d_ext  8   every point (350)
    d_ext 12   every second x (x = 0, 0.25, ..; 182 points): the inside frame
               does not use more than six elements, d12 is for the plateau
    d_ext 16   set V3, gamma_phi = 0.9 .. 1.2, x = 0, 1, 2, 3 (16 points):
               how far the plateau still drops near the opening

Starts (read only): the stored frames of the earlier trace run
<trace_root>/trace_V3/ (Delta = -1 .. 3 step 0.125, gamma_phi = 0, 0.4, 0.8,
1.2, 1.6) at the same x, on its two rows nearest in gamma_phi, for every set
(for V != 3 they are starts only: same x, different model).

Stages (--stage), with --d_ext m; each is one array over the points of m:
  seed    starts: old trace frames, at m > 8 this point's smaller frames
          (exact padding, kicked copies, extra clock phases), the seed
          library; the best --n_polish polished, then --hops kicks, each
          followed by a polish.  Seeds are evaluated in that order until
          --eval_frac of the budget is used.
          -> pt_<ix>_<ir>_seed_d<m>.npz
  refine  one round (--round): starts = own frame, the frames of the
          neighbours along the row (+- --row_radius steps of the d_ext's own
          x spacing), of the rows next to it in the same set (same x and
          +-1 step), of the other sets at the same x (every row), and the
          own smaller frame split; polish + hops.  Written only if the
          certified rate drops by more than --min_gain.
          -> pt_<ix>_<ir>_ref_d<m>_r<NN>.npz  (rate_<m>_prev = before)
Output: <out_root>/wedge_<set>/  (ix = x index, iy = row index in the file
names and headers, so rate_complex_worker.best_in reads it).

Usage:
    python scripts/rydberg_wedge_worker.py --stage seed --d_ext 8 --task_id 0 --n_chunks 175
    python scripts/rydberg_wedge_worker.py --stage refine --d_ext 12 --round 1 --task_id 0 --n_chunks 91
    python scripts/rydberg_wedge_worker.py --dry_run
    python scripts/rydberg_wedge_worker.py --smoke --out_root results_rate_rydberg/_smoke_wedge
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
from framability_rate_global import (RATE_GLOBAL_VERSION, clock_ladder_frame,  # noqa: E402
                                     fit_columns, frame_rate_value)
import rate_complex_worker as rcw                                          # noqa: E402
import rydberg_heavy12_worker as hw                                        # noqa: E402

#   1.0 : first version (wedge map: sets V3, V1p5, V6; d8, d12 on every second x, d16 subset)
PIPELINE_VERSION = '1.0'
D_EXTS = (8, 12, 16)
TOL = rcw.TOL
RATE_TOL = rcw.RATE_TOL

SETS = {
    'V3':   dict(V=3.0, gammas=[0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0, 2.4]),
    'V1p5': dict(V=1.5, gammas=[0.6, 0.8, 1.6]),
    'V6':   dict(V=6.0, gammas=[1.6, 2.4, 3.2]),
}
SET_NAMES = tuple(SETS)
X_MAX, X_STEP = 3.0, 0.125
XS = np.round(np.arange(0.0, X_MAX + 1e-9, X_STEP), 9)
D12_STRIDE = 2
D16_SET, D16_GAMMAS, D16_X = 'V3', (0.9, 1.0, 1.1, 1.2), (0.0, 1.0, 2.0, 3.0)

# the earlier trace run (starts)
OLD_V, OLD_D_MIN, OLD_STEP = 3.0, -1.0, 0.125
OLD_GAMMAS = np.array([0.0, 0.4, 0.8, 1.2, 1.6])


# ---------------------------------------------------------------------------
#  Grid
# ---------------------------------------------------------------------------
def has_dext(s: str, r: int, i: int, m: int) -> bool:
    """Is point (set s, row r, x index i) computed at d_ext m?"""
    if m == 8:
        return True
    if m == 12:
        return i % D12_STRIDE == 0
    g = SETS[s]['gammas'][r]
    return (s == D16_SET and any(abs(g - a) < 1e-9 for a in D16_GAMMAS)
            and any(abs(XS[i] - a) < 1e-9 for a in D16_X))


def point_list(m: int) -> list:
    """(set, row, x index) of every point computed at d_ext m, set by set, row
    by row; with fewer tasks than points, task t takes points t, t + n, ..."""
    return [(s, r, i) for s in SET_NAMES for r in range(len(SETS[s]['gammas']))
            for i in range(len(XS)) if has_dext(s, r, i, m)]


def folder(args, s: str) -> Path:
    return Path(args.out_root) / f'wedge_{s}'


def params(s: str, r: int, i: int) -> tuple:
    V = SETS[s]['V']
    return V, float(V - XS[i]), float(SETS[s]['gammas'][r])


def generator(s: str, r: int, i: int) -> np.ndarray:
    return hw.ryd_generator(*params(s, r, i))


def header(s: str, r: int, i: int) -> dict:
    V, d, g = params(s, r, i)
    return {'model': f'ryd_wedge_{s}', 'set': s, 'ix': i, 'iy': r, 'p1': d, 'p2': g,
            'x': float(XS[i]), 'delta': d, 'gamma_phi': g, 'V': V, 'dim': MODEL_RYDC_Z // 2,
            'x_step': X_STEP}


def save(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + '.tmp.npz')
    np.savez(tmp, rate_version=RATE_VERSION, rate_global_version=RATE_GLOBAL_VERSION,
             wedge_pipeline_version=PIPELINE_VERSION, **kw)
    os.replace(tmp, path)                      # never leave a half-written file


# ---------------------------------------------------------------------------
#  Starts
# ---------------------------------------------------------------------------
def old_folder(args) -> Path:
    return Path(args.trace_root) / 'trace_V3'


def old_seeds(s: str, r: int, i: int, m: int, args) -> list:
    """Frames of the earlier V = 3 trace run at the same x = V - Delta, on its
    two rows nearest in gamma_phi (d_ext m if stored, and the other sizes)."""
    fold = old_folder(args)
    if not fold.is_dir():
        return []
    j = int(round((OLD_V - XS[i] - OLD_D_MIN) / OLD_STEP))
    if j < 0:
        return []
    g = SETS[s]['gammas'][r]
    out = []
    for y in np.argsort(np.abs(OLD_GAMMAS - g))[:2]:
        for k in (12, 8):
            S = rcw.best_in(fold, j, int(y), k)[1]
            if S is not None:
                out.append((f'old trace (x {XS[i]:g}, gamma {OLD_GAMMAS[y]:g}) d{k}', np.asarray(S)))
    return out


def grown(S_k, m: int, eps_list, n_draws: int, rng) -> list:
    """Starts with m columns from a smaller frame: kicked copies of its own
    columns (a plain padding keeps repeated columns repeated under the
    polish) and extra clock phases about z and x."""
    S_k = np.asarray(S_k, complex)
    k = S_k.shape[1]
    if k >= m:
        return []
    out = []
    free = np.arange(1, k)
    for eps in eps_list:
        for n in range(n_draws):
            pick = rng.choice(free, size=m - k, replace=len(free) < m - k)
            S = np.hstack([S_k, S_k[:, pick]])
            out.append((f'split d{k} eps{eps:g} #{n}',
                        hw.kick_columns(S, list(range(k, m)), eps, rng)))
    for axis in ('z', 'x'):
        clk = clock_ladder_frame(m, axis)[:, 3:]
        idx = np.linspace(0, clk.shape[1] - 1, m - k).round().astype(int)
        out.append((f'd{k} + clock_{axis}', np.hstack([S_k, clk[:, idx]])))
    return out


def evaluate(A, m: int, seeds, t_stop: float) -> list:
    """[(value, label, frame)] ascending, of the seeds fitted to m columns, in
    the given order until t_stop (wall clock); at least one is evaluated."""
    out = []
    for lab, S in seeds:
        if S is None:
            continue
        if out and time.time() > t_stop:
            break
        S = fit_columns(S, m)
        v = frame_rate_value(S, A)
        if np.isfinite(v):
            out.append((float(v), lab, S))
    out.sort(key=lambda t: t[0])
    return out


def run_search(A, m: int, seeds, args, rng, budget: float, best=(np.inf, None, '')):
    t0 = time.time()
    cands = evaluate(A, m, seeds, t0 + args.eval_frac * budget)
    if not cands and best[1] is None:
        return np.inf, None, 'none', 0
    if cands and cands[0][0] < best[0]:
        best = (cands[0][0], cands[0][2], cands[0][1])
    v, S, lab = hw.polish_and_hop(A, cands, args.n_polish, args.polish_iters, args.hops,
                                  args.scales, rng, t0 + budget, best)
    return v, S, lab, len(cands)


# ---------------------------------------------------------------------------
#  Stages
# ---------------------------------------------------------------------------
def stage_seed(s: str, r: int, i: int, args) -> None:
    m = args.d_ext
    fold = folder(args, s)
    out_f = fold / f'pt_{i:03d}_{r:03d}_seed_d{m}.npz'
    if out_f.exists() and not args.force:
        return
    t0 = time.perf_counter()
    A = generator(s, r, i)
    rng = np.random.default_rng([args.seed, SET_NAMES.index(s), r, i, m])
    seeds = []
    for k in sorted((k for k in D_EXTS if k < m), reverse=True):   # own smaller frames first
        S_k = rcw.best_in(fold, i, r, k)[1]
        if S_k is not None:
            seeds.append((f'own d{k} padded', S_k))
            seeds += grown(S_k, m, args.split_eps, args.split_draws, rng)
    seeds += old_seeds(s, r, i, m, args)
    seeds += rcw.library_seeds(A, m, True)
    v, S, lab, n_c = run_search(A, m, seeds, args, rng, getattr(args, f'max_seconds{m}'))
    mu = rcw.certify(S, A) if S is not None else np.inf
    mu = max(mu, v) if np.isfinite(mu) else mu
    hdr = header(s, r, i)
    save(out_f, **hdr, **{f'rate_{m}': mu, f'S_{m}': S, f'label_{m}': f'seed: {lab}',
                          f'imag_{m}': rcw.imag_fraction(S) if S is not None else np.nan,
                          'n_candidates': n_c, 't': time.perf_counter() - t0})
    print(f'  saved {s}/{out_f.name} (V {hdr["V"]:g}, x {hdr["x"]:g}, gamma_phi {hdr["gamma_phi"]:g}): '
          f'd{m}={mu:.5f} [{lab}] ({n_c} starts, {time.perf_counter() - t0:.0f}s)', flush=True)


def neighbours(s: str, r: int, i: int, m: int, args) -> list:
    """(set, row, x index) whose d_ext-m frames are starts of a refine round."""
    step = D12_STRIDE if m == 12 else (8 if m == 16 else 1)
    n_rows = len(SETS[s]['gammas'])
    cand = [(s, r, i + k * step) for k in range(-args.row_radius, args.row_radius + 1) if k]
    cand += [(s, r + dr, i + k * step) for dr in (-1, 1) for k in (-1, 0, 1)]
    cand = [(a, b, c) for a, b, c in cand if 0 <= b < n_rows and 0 <= c < len(XS)]
    if args.cross_sets:
        cand += [(o, b, i) for o in SET_NAMES if o != s for b in range(len(SETS[o]['gammas']))]
    return [(a, b, c) for a, b, c in cand if has_dext(a, b, c, m)]


def stage_refine(s: str, r: int, i: int, args) -> None:
    m, rd = args.d_ext, args.round
    fold = folder(args, s)
    out_f = fold / f'pt_{i:03d}_{r:03d}_ref_d{m}_r{rd:02d}.npz'
    if out_f.exists() and not args.force:
        return
    own_v, own_S, own_lab = rcw.best_in(fold, i, r, m)
    if own_S is None or own_v <= RATE_TOL:
        return
    t0 = time.perf_counter()
    A = generator(s, r, i)
    rng = np.random.default_rng([args.seed, SET_NAMES.index(s), r, i, m, rd, 7])
    seeds = [(own_lab, own_S)]
    for a, b, c in neighbours(s, r, i, m, args):
        S = rcw.best_in(folder(args, a), c, b, m)[1]
        if S is not None:
            seeds.append((f'nb ({a},{b},{c})', S))
    for k in sorted((k for k in D_EXTS if k < m), reverse=True):
        S_k = rcw.best_in(fold, i, r, k)[1]
        if S_k is not None:
            seeds.append((f'own d{k} padded', S_k))
            seeds += grown(S_k, m, args.split_eps[:2], 1, rng)
    v, S, lab, _ = run_search(A, m, seeds, args, rng, getattr(args, f'max_seconds_ref{m}'),
                              best=(own_v, own_S, own_lab))
    if S is None or v >= own_v - args.min_gain:
        return
    mu = rcw.certify(S, A)
    if not np.isfinite(mu) or max(mu, v) >= own_v - args.min_gain:
        return
    mu = max(mu, v)
    save(out_f, **header(s, r, i),
         **{f'rate_{m}': mu, f'rate_{m}_prev': own_v, f'S_{m}': S, f'label_{m}': lab,
            f'imag_{m}': rcw.imag_fraction(S), 'round': rd, 't': time.perf_counter() - t0})
    print(f'  saved {s}/{out_f.name}: d{m} {own_v:.5f} -> {mu:.5f} [{lab}] '
          f'({time.perf_counter() - t0:.0f}s)', flush=True)


STAGES = {'seed': stage_seed, 'refine': stage_refine}


# ---------------------------------------------------------------------------
#  Smoke test
# ---------------------------------------------------------------------------
def smoke(args) -> None:
    """Budgets of seconds, real old-trace folder read, writes only under
    --out_root: set V3, row gamma_phi = 1.2, x = 0 and 0.25 at d8 and d12,
    x = 0 at d16 (seed and one refine round each); one d8 point of each
    other set.  Checks that the old trace frames are found and that every
    rate is finite."""
    if not any(old_folder(args).glob('pt_*.npz')):
        raise RuntimeError(f'smoke: no frames in {old_folder(args)}')
    r = SETS['V3']['gammas'].index(1.2)
    n_old = len(old_seeds('V3', r, 0, 8, args))
    print(f'smoke: {n_old} start(s) from the old trace at (V3, gamma_phi 1.2, x 0)', flush=True)
    if not n_old:
        raise RuntimeError('smoke: no starts from the old trace')
    if not (has_dext('V3', r, 0, 16) and has_dext('V3', r, 2, 12)):
        raise RuntimeError('smoke: the d12 / d16 point lists do not hold the smoke points')
    args.force = True
    args.split_draws, args.n_polish, args.polish_iters, args.hops = 1, 1, 2, 1
    args.max_seconds8 = args.max_seconds12 = args.max_seconds16 = 120.0
    args.max_seconds_ref8 = args.max_seconds_ref12 = args.max_seconds_ref16 = 60.0
    todo = {8: [('V3', r, 0), ('V3', r, 2), ('V1p5', 0, 0), ('V6', 0, 0)],
            12: [('V3', r, 0), ('V3', r, 2)], 16: [('V3', r, 0)]}
    for m in D_EXTS:
        args.d_ext = m
        for pt in todo[m]:
            t0 = time.perf_counter()
            stage_seed(*pt, args)
            print(f'smoke: seed d{m} of {pt} took {time.perf_counter() - t0:.0f}s', flush=True)
        args.round = 1
        for pt in todo[m]:
            stage_refine(*pt, args)
        for s, rr, i in todo[m]:
            v = rcw.best_in(folder(args, s), i, rr, m)[0]
            if not np.isfinite(v):
                raise RuntimeError(f'smoke: no finite d{m} rate at {(s, rr, i)}')
            print(f'smoke: {(s, rr, i)} d{m} = {v:.5f}', flush=True)
    v8 = rcw.best_in(folder(args, 'V3'), 0, r, 8)[0]
    for m in (12, 16):
        vm = rcw.best_in(folder(args, 'V3'), 0, r, m)[0]
        if vm > v8 + 1e-6:
            raise RuntimeError(f'smoke: d{m} rate {vm:.6f} above the d8 rate {v8:.6f} '
                               '(the padded d8 frame must be a start)')
    t0 = time.perf_counter()
    S16 = rcw.best_in(folder(args, 'V3'), 0, r, 16)[1]
    frame_rate_value(S16, generator('V3', r, 0))
    print(f'smoke: one d16 evaluation takes {time.perf_counter() - t0:.0f}s', flush=True)
    print('smoke: OK', flush=True)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=sorted(STAGES), default='seed')
    p.add_argument('--d_ext', type=int, choices=D_EXTS, default=8)
    p.add_argument('--round', type=int, default=1)
    p.add_argument('--out_root', default='results_rate_rydberg')
    p.add_argument('--trace_root', default='results_rate_rydberg',
                   help='folder holding trace_V3/ of the earlier run (starts, read only)')
    p.add_argument('--task_id', type=int, default=0)
    p.add_argument('--n_chunks', type=int, default=1)
    p.add_argument('--point', default=None, help='set:row:ix')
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
    p.add_argument('--eval_frac', type=float, default=0.4,
                   help='largest share of the budget spent on evaluating starts')
    p.add_argument('--max_seconds8', type=float, default=1800.0)
    p.add_argument('--max_seconds12', type=float, default=5400.0)
    p.add_argument('--max_seconds16', type=float, default=14400.0)
    p.add_argument('--max_seconds_ref8', type=float, default=1200.0)
    p.add_argument('--max_seconds_ref12', type=float, default=3600.0)
    p.add_argument('--max_seconds_ref16', type=float, default=7200.0)
    p.add_argument('--min_gain', type=float, default=1e-6)
    p.add_argument('--row_radius', type=int, default=3,
                   help='refine: neighbours +-1 .. +-row_radius steps along the row')
    p.add_argument('--no_cross_sets', dest='cross_sets', action='store_false',
                   help='refine: do not take the frames of the other sets at the same x')
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.smoke:
        smoke(args)
        return
    pts = point_list(args.d_ext)
    n = max(args.n_chunks, 1)
    if args.dry_run:
        for m in D_EXTS:
            pm = point_list(m)
            print(f'[dry run] d{m}: {len(pm)} points '
                  + ', '.join(f'{s} {sum(1 for p in pm if p[0] == s)}' for s in SET_NAMES))
        sizes = [len(pts[t::n]) for t in range(n)]
        print(f'[dry run] d{args.d_ext} over {n} tasks ({min(sizes)} to {max(sizes)} per task); '
              f'x = 0 .. {X_MAX:g} step {X_STEP:g}')
        for s in SET_NAMES:
            print(f'  {s}: V = {SETS[s]["V"]:g}, gamma_phi ' + ', '.join(f'{g:g}' for g in SETS[s]['gammas']))
        for t in list(range(min(n, 3))) + ([n - 1] if n > 3 else []):
            print(f'  task {t}: ' + ', '.join(f'({s}, gamma_phi {SETS[s]["gammas"][r]:g}, x {XS[i]:g})'
                                             for s, r, i in pts[t::n]))
        s, r, i = 'V3', 3, 8
        print(f'  old trace folder {old_folder(args)}: starts of (V3, gamma_phi 1.2, x 1) at d8: '
              + (', '.join(lab for lab, _ in old_seeds(s, r, i, 8, args)) or 'none'))
        for m in D_EXTS:
            if has_dext(s, r, i, m):
                print(f'  refine neighbours of (V3, row {r}, ix {i}) at d{m}: {neighbours(s, r, i, m, args)}')
        return
    run = STAGES[args.stage]
    if args.point:
        s, r, i = args.point.split(':')
        run(s, int(r), int(i), args)
        return
    if not (0 <= args.task_id < n):
        sys.exit(f'task_id must be in [0, {n})')
    mine = pts[args.task_id::n]
    print(f'[rydberg wedge {args.stage} d{args.d_ext}'
          + (f' r{args.round}' if args.stage == 'refine' else '')
          + f'] chunk {args.task_id}/{n}: {len(mine)} of {len(pts)} points', flush=True)
    for s, r, i in mine:
        try:
            run(s, r, i, args)
        except Exception as e:                              # noqa: BLE001
            print(f'  FAILED ({s},{r},{i}): {type(e).__name__}: {e}', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()

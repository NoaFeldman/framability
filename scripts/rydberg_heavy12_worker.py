"""
Heavier d_ext = 12 search on the cut points of the Rydberg-chain rate map
(scripts/rydberg_cuts_worker.py), to decide whether "d12 = d8" there is a
property of the rate or a failure of the search.

Why the earlier d12 search may have stalled: a d8 frame padded to 12 columns
repeats its last column, and duplicate columns get identical gradients, so a
deterministic polish keeps them together for ever -- the padded frame stays a
d8 frame.  At ryd_V3 most stored d12 frames are exactly such padded d8 frames.

One task = one (cut point, strategy); two strategies per point (172 tasks for
the default 86 points):

  struct  structured starts, then a long polish and basin hopping:
          - split seeds: the stored d12 frame (and the d8 frame extended by
            copies of 4 of its columns) with every duplicate column kicked
            apart, at several kick sizes;
          - augment seeds: the d8 frame plus 4 clock phases e^{iaZ}, and the
            d8 frame plus the d4 frame's columns;
          - transfer: the best d12 frame of every cut point of every model;
          - homotopy: from the --n_sources nearest cut points where d12 is
            clearly below d8 (any V), the frame is carried along the straight
            path in (V, Delta, gamma_phi) to this point in --h_steps steps,
            polished at every step (the Rydberg chain is built at the
            intermediate V);
          the --n_polish best are polished (--polish_iters), then --hops kicks
          at --scales, each followed by a polish.
  random  --n_random random complex frames, each polished (--random_iters);
          the --n_keep best get a long polish and --hops_random kicks.

Every result is certified (independent per-column LP) and written, also when
it does not beat the stored value (the file then records the attempt):
    <out_root>/<model>_s<stride>/pt_<ix>_<iy>_heavy12_<strategy>.npz
    (rate_12, S_12, label_12, rate_12_prev = best stored d12 at the start,
     rate_8_ref = best stored d8)
Stored frames are read with rate_complex_worker.best_in, so the refine stage
of rydberg_cuts_worker and its collect pick the new frames up automatically.

Usage:
    python scripts/rydberg_heavy12_worker.py --task_id 0 --n_chunks 172
    python scripts/rydberg_heavy12_worker.py --dry_run --n_chunks 172
    python scripts/rydberg_heavy12_worker.py --item ryd_V3:6:0:struct
    python scripts/rydberg_heavy12_worker.py --smoke --out_root results_rate_rydberg/_smoke_heavy
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import (MODEL_RYDC_V, MODEL_RYDC_Z,          # noqa: E402
                                      _make_model_ryd_chain, build_bond_lindbladian)
from framability_rate import RATE_VERSION, project_frame_columns           # noqa: E402
from framability_rate_global import (bundle_rate_polish, frame_rate_value, # noqa: E402
                                     clock_ladder_frame, RATE_GLOBAL_VERSION)
import rate_complex_worker as rcw                                          # noqa: E402
import rydberg_rate_worker as rw                                           # noqa: E402
import rydberg_cuts_worker as cw                                           # noqa: E402

#   1.0 : first version (struct / random strategies, homotopy in V)
PIPELINE_VERSION = '1.0'
STRATEGIES = ('struct', 'random')
M = 12
TOL = rcw.TOL
GAIN_SOURCE = 1e-3        # a cut point is a homotopy source if d12 < d8 - this


# ---------------------------------------------------------------------------
#  Model at any V
# ---------------------------------------------------------------------------
def ryd_generator(V: float, delta: float, gamma_phi: float) -> np.ndarray:
    """A = L^T of the Rydberg-chain bond generator at any V (chain, dim 1)."""
    return build_bond_lindbladian(*_make_model_ryd_chain(V)(delta, gamma_phi),
                                  MODEL_RYDC_Z // 2).real.T


def params(model: str, ix: int, iy: int, stride: int) -> np.ndarray:
    p1, p2 = rw.grid(model, stride)
    return np.array([MODEL_RYDC_V[model], float(p1[ix]), float(p2[iy])])


# ---------------------------------------------------------------------------
#  Items
# ---------------------------------------------------------------------------
def item_list(cuts, stride: int) -> list:
    """(model, ix, iy, strategy); strategies of a point are N_points apart,
    so with fewer tasks than items every task mixes strategies."""
    pts = cw.cut_points(cuts, stride)
    return [(m, ix, iy, s) for s in STRATEGIES for m, ix, iy in pts]


def out_file(args, model: str, ix: int, iy: int, strategy: str) -> Path:
    return rw.model_dir(args.out_root, model, args.stride) / \
        f'pt_{ix:03d}_{iy:03d}_heavy12_{strategy}.npz'


def save(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + '.tmp.npz')
    np.savez(tmp, rate_version=RATE_VERSION, rate_global_version=RATE_GLOBAL_VERSION,
             heavy12_pipeline_version=PIPELINE_VERSION, **kw)
    os.replace(tmp, path)                      # never leave a half-written file


# ---------------------------------------------------------------------------
#  Seeds
# ---------------------------------------------------------------------------
def kick_columns(S, cols, eps: float, rng) -> np.ndarray:
    """Complex Gaussian kick of the given columns only, then projection."""
    S = np.array(S, complex)
    z = eps * (rng.standard_normal((4, len(cols))) + 1j * rng.standard_normal((4, len(cols))))
    S[:, cols] = project_frame_columns(S[:, cols] + z)
    return S


def duplicate_columns(S, atol: float = 1e-6) -> list:
    """Indices of free columns equal to an earlier column."""
    S = np.asarray(S)
    dup = []
    for j in range(2, S.shape[1]):
        if any(np.allclose(S[:, j], S[:, k], atol=atol) for k in range(1, j)):
            dup.append(j)
    return dup


def split_seeds(S12, S8, eps_list, n_draws: int, rng) -> list:
    out = []
    if S12 is not None:
        dup = duplicate_columns(S12)
        if dup:
            for eps in eps_list:
                for k in range(n_draws):
                    out.append((f'split d12 eps{eps:g} #{k}', kick_columns(S12, dup, eps, rng)))
    if S8 is not None:
        S8 = np.asarray(S8, complex)
        free = np.arange(1, S8.shape[1])
        for eps in eps_list:
            for k in range(n_draws):
                pick = rng.choice(free, size=M - S8.shape[1], replace=len(free) < M - S8.shape[1])
                S = np.hstack([S8, S8[:, pick]])
                out.append((f'split d8 eps{eps:g} #{k}',
                            kick_columns(S, list(range(S8.shape[1], M)), eps, rng)))
    return out


def augment_seeds(S8, S4) -> list:
    out = []
    if S8 is None:
        return out
    S8 = np.asarray(S8, complex)
    n_new = M - S8.shape[1]
    for axis in ('z', 'x'):
        clk = clock_ladder_frame(M, axis)[:, 3:]                  # the clock phases
        idx = np.linspace(0, clk.shape[1] - 1, n_new).round().astype(int)
        out.append((f'd8 + clock_{axis}', np.hstack([S8, clk[:, idx]])))
    if S4 is not None:
        extra = np.asarray(S4, complex)[:, 1:]
        clk = clock_ladder_frame(M, 'z')[:, 3:]
        cols = np.hstack([extra, clk])[:, :n_new]
        out.append(('d8 + d4 cols', np.hstack([S8, cols])))
    return out


def gain_points(args, cut_pts) -> list:
    """[(model, ix, iy, params, d12 frame)] of the cut points where the
    stored d12 rate is clearly below the stored d8 rate."""
    out = []
    for m, ix, iy in cut_pts:
        folder = rw.model_dir(args.out_root, m, args.stride)
        v12, S12, _ = rcw.best_in(folder, ix, iy, 12)
        v8 = rcw.best_in(folder, ix, iy, 8)[0]
        if S12 is not None and np.isfinite(v8) and v12 < v8 - GAIN_SOURCE:
            out.append((m, ix, iy, params(m, ix, iy, args.stride), S12))
    return out


def homotopy(S, src, tgt, args, t_end: float):
    """Carry S from parameters src to tgt (V, Delta, gamma_phi) along the
    straight path, polishing at every step; returns the frame at tgt."""
    for t in np.linspace(0.0, 1.0, args.h_steps + 1)[1:]:
        if time.time() > t_end:
            break
        V, d, g = (1 - t) * src + t * tgt
        vb, Sb = bundle_rate_polish(S, ryd_generator(V, d, g), n_iter=args.h_iters,
                                    deadline=t_end)
        if np.isfinite(vb):
            S = Sb
    return S


def transfer_seeds(args, cut_pts, me) -> list:
    out = []
    for m, ix, iy in cut_pts:
        if (m, ix, iy) == me:
            continue
        S = rcw.best_in(rw.model_dir(args.out_root, m, args.stride), ix, iy, 12)[1]
        if S is not None:
            out.append((f'transfer {m} ({ix},{iy})', S))
    return out


# ---------------------------------------------------------------------------
#  Search
# ---------------------------------------------------------------------------
def polish_and_hop(A, cands, n_polish: int, polish_iters: int, hops: int, scales,
                   rng, t_end: float, best):
    """cands = [(value, label, frame)] ascending; best = (value, frame, label)."""
    best_v, best_S, best_lab = best
    for v0, lab, S0 in cands[:n_polish]:
        if time.time() > t_end or best_v <= TOL:
            break
        vb, Sb = bundle_rate_polish(S0, A, n_iter=polish_iters, deadline=t_end)
        if np.isfinite(vb) and vb < best_v - TOL:
            best_v, best_S, best_lab = float(vb), Sb, cw.tagged(lab, '+polish')
    for h in range(hops):
        if time.time() > t_end or best_v <= TOL or best_S is None:
            break
        sigma = scales[h % len(scales)]
        vb, Sb = bundle_rate_polish(rcw.kick(best_S, sigma, rng, True), A,
                                    n_iter=polish_iters, deadline=t_end)
        if np.isfinite(vb) and vb < best_v - TOL:
            best_v, best_S, best_lab = float(vb), Sb, cw.tagged(best_lab, '+hop')
    return best_v, best_S, best_lab


def run_struct(model, ix, iy, A, own, S8, S4, args, rng, t_end) -> tuple:
    seeds = [('own d12', own[1])] if own[1] is not None else []
    seeds += split_seeds(own[1], S8, args.split_eps, args.split_draws, rng)
    seeds += augment_seeds(S8, S4)
    seeds += transfer_seeds(args, args.cut_pts, (model, ix, iy))
    # homotopy from the nearest cut points with a real d12 gain
    tgt = params(model, ix, iy, args.stride)
    srcs = [s for s in gain_points(args, args.cut_pts) if s[:3] != (model, ix, iy)]
    w = np.array([args.v_weight, 1.0, 1.0])
    srcs.sort(key=lambda s: float(np.linalg.norm(w * (s[3] - tgt))))
    t_h = time.time() + args.h_share * max(t_end - time.time(), 0.0)
    for m, jx, jy, p, S in srcs[:args.n_sources]:
        if time.time() > t_h:
            break
        seeds.append((f'homotopy from {m} ({jx},{jy})', homotopy(S, p, tgt, args, t_h)))
    cands = rcw.evaluate_seeds(A, M, seeds)
    if not cands:
        return np.inf, None, 'none', 0
    best = (cands[0][0], cands[0][2], cands[0][1])
    return (*polish_and_hop(A, cands, args.n_polish, args.polish_iters, args.hops,
                            args.scales, rng, t_end, best), len(cands))


def run_random(A, own, args, rng, t_end) -> tuple:
    cands = []
    for i in range(args.n_random):
        if time.time() > t_end:
            break
        vb, Sb = bundle_rate_polish(rw.random_frame(M, rng), A, n_iter=args.random_iters,
                                    deadline=t_end)
        if np.isfinite(vb):
            cands.append((float(vb), f'random {i}', Sb))
    cands.sort(key=lambda c: c[0])
    if not cands:
        return own[0], own[1], 'none', 0
    best = (cands[0][0], cands[0][2], cands[0][1] + ' +bundle')
    return (*polish_and_hop(A, cands, args.n_keep, args.polish_iters, args.hops_random,
                            args.scales, rng, t_end, best), len(cands))


def run_item(model: str, ix: int, iy: int, strategy: str, args) -> None:
    out_f = out_file(args, model, ix, iy, strategy)
    if out_f.exists() and not args.force:
        print(f'[skip] {model} {out_f.name}', flush=True)
        return
    t0 = time.perf_counter()
    t_end = time.time() + args.max_seconds
    folder = rw.model_dir(args.out_root, model, args.stride)
    own = rcw.best_in(folder, ix, iy, 12)
    v8, S8, _ = rcw.best_in(folder, ix, iy, 8)
    S4 = rcw.best_in(folder, ix, iy, 4)[1]
    hdr = rcw.point_header(model, ix, iy, args)
    A = rcw.generator(model, hdr['p1'], hdr['p2'])
    rng = np.random.default_rng([args.seed, ix, iy, len(model), STRATEGIES.index(strategy)])
    if strategy == 'struct':
        v, S, lab, n_c = run_struct(model, ix, iy, A, own, S8, S4, args, rng, t_end)
    else:
        v, S, lab, n_c = run_random(A, own, args, rng, t_end)
    mu = rcw.certify(S, A) if S is not None else np.inf
    mu = max(mu, v) if np.isfinite(mu) else mu
    save(out_f, **hdr, rate_12=mu, S_12=S, label_12=f'heavy {strategy}: {lab}',
         imag_12=rcw.imag_fraction(S) if S is not None else np.nan,
         rate_12_prev=own[0], rate_8_ref=v8, strategy=strategy, n_candidates=n_c,
         distinct_cols=(M - 1 - len(duplicate_columns(S))) if S is not None else 0,
         t=time.perf_counter() - t0)
    print(f'  saved {model} {out_f.name}: d12 {own[0]:.5f} -> {mu:.5f} (d8 {v8:.5f}) '
          f'[{lab}] ({n_c} candidates, {time.perf_counter() - t0:.0f}s)', flush=True)


# ---------------------------------------------------------------------------
#  Smoke test
# ---------------------------------------------------------------------------
def smoke(args) -> None:
    """Base files from the cuts smoke test (two ryd_V3 points), then both
    strategies at one point with budgets of seconds, a homotopy path, and a
    check that the any-V generator reproduces the registry model."""
    r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'rydberg_cuts_worker.py'),
                        '--smoke', '--out_root', args.out_root, '--stride', str(args.stride),
                        '--seed', str(args.seed)])
    if r.returncode:
        raise RuntimeError('smoke: the cuts smoke test failed')
    p1, p2 = rw.grid('ryd_V3', args.stride)
    err = np.abs(ryd_generator(3.0, p1[1], p2[1]) - rcw.generator('ryd_V3', p1[1], p2[1])).max()
    print(f'smoke: any-V generator vs registry: max diff {err:.2e}', flush=True)
    if err > 1e-12:
        raise RuntimeError('smoke: ryd_generator does not match the registry model')
    args.cut_pts = [('ryd_V3', 0, 0), ('ryd_V3', 1, 0)]
    args.force = True
    args.split_draws, args.n_polish, args.polish_iters, args.hops = 1, 1, 2, 1
    args.h_steps, args.h_iters, args.n_random, args.random_iters = 2, 2, 2, 2
    args.n_keep, args.hops_random, args.max_seconds = 1, 1, 900.0
    folder = rw.model_dir(args.out_root, 'ryd_V3', args.stride)
    S = rcw.best_in(folder, 1, 0, 12)[1]
    Sh = homotopy(S, params('ryd_V3', 1, 0, args.stride) + [7.0, 0, 0],
                  params('ryd_V3', 0, 0, args.stride), args, time.time() + 600)
    print(f'smoke: homotopy V 10 -> 3 gives {frame_rate_value(Sh, rcw.generator("ryd_V3", p1[0], p2[0])):.5f}',
          flush=True)
    for s in STRATEGIES:
        run_item('ryd_V3', 0, 0, s, args)
        d = np.load(out_file(args, 'ryd_V3', 0, 0, s), allow_pickle=True)
        if not np.isfinite(float(d['rate_12'])):
            raise RuntimeError(f'smoke: strategy {s} gave no finite rate')
    print('smoke: OK', flush=True)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--cuts', nargs='+', default=list(cw.DEFAULT_CUTS))
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--out_root', default='results_rate_rydberg')
    p.add_argument('--task_id', type=int, default=0)
    p.add_argument('--n_chunks', type=int, default=1)
    p.add_argument('--item', default=None, help='model:ix:iy:strategy')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--force', action='store_true')
    p.add_argument('--max_seconds', type=float, default=18000.0, help='per item')
    # struct
    p.add_argument('--split_eps', type=float, nargs='+', default=[0.02, 0.05, 0.1, 0.2])
    p.add_argument('--split_draws', type=int, default=3)
    p.add_argument('--n_sources', type=int, default=3, help='homotopy sources')
    p.add_argument('--v_weight', type=float, default=0.5, help='weight of V in the distance')
    p.add_argument('--h_steps', type=int, default=10)
    p.add_argument('--h_iters', type=int, default=30)
    p.add_argument('--h_share', type=float, default=0.3, help='budget share of the homotopies')
    p.add_argument('--n_polish', type=int, default=6)
    p.add_argument('--polish_iters', type=int, default=150)
    p.add_argument('--hops', type=int, default=24)
    p.add_argument('--scales', type=float, nargs='+', default=[0.02, 0.06, 0.15, 0.3])
    # random
    p.add_argument('--n_random', type=int, default=40)
    p.add_argument('--random_iters', type=int, default=100)
    p.add_argument('--n_keep', type=int, default=3)
    p.add_argument('--hops_random', type=int, default=12)
    args = p.parse_args()

    if args.smoke:
        smoke(args)
        return
    args.cut_pts = cw.cut_points(args.cuts, args.stride)
    items = item_list(args.cuts, args.stride)
    n = max(args.n_chunks, 1)
    if args.dry_run:
        sizes = [len(items[t::n]) for t in range(n)]
        print(f'[dry run] {len(items)} items ({len(args.cut_pts)} points x {len(STRATEGIES)} '
              f'strategies) over {n} tasks ({min(sizes)} to {max(sizes)} per task)')
        for t in list(range(min(n, 3))) + ([n - 1] if n > 3 else []):
            print(f'  task {t}: ' + ', '.join(f'{m}:{ix}:{iy}:{s}' for m, ix, iy, s in items[t::n]))
        return
    if args.item:
        m, ix, iy, s = args.item.split(':')
        run_item(m, int(ix), int(iy), s, args)
        return
    if not (0 <= args.task_id < n):
        sys.exit(f'task_id must be in [0, {n})')
    mine = items[args.task_id::n]
    print(f'[rydberg heavy12] chunk {args.task_id}/{n}: {len(mine)} of {len(items)} items',
          flush=True)
    for m, ix, iy, s in mine:
        try:
            run_item(m, ix, iy, s, args)
        except Exception as e:                              # noqa: BLE001
            print(f'  ERROR {m} ({ix},{iy}) {s}: {type(e).__name__}: {e}', flush=True)


if __name__ == '__main__':
    main()

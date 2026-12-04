"""
Framability RATES of model17, the dissipative Ising model of arXiv:1606.08863
(H = Delta sum sigma_z - J sum sigma_x sigma_x, decay sqrt(gamma) sigma_-),
at d_ext = 4, 6 and 8, on its full grid g = gamma/zJ in [0, 8] x d = Delta/zJ
in [0, 1.2] (41 x 25 = 1025 points; the bond generator depends on these two
ratios only, so the panels hold for every lattice).  The frame is D = S (x) S
(the same S on both sites).

The search pieces are those of scripts/rate_complex_worker.py (multistart =
seeds -> bundle polish -> Nelder-Mead -> per-column LP certificate, with a
fallback to the next candidate; neighbour transfer + basin hopping in refine).

Stages (--stage):
  seed    per point: floor (spectral abscissa), Pauli, stabilizer-3, the exact
          rescaled-Pauli optimum diag(1, sX, sY, sZ) (convex, closed); then
            d4  minimize_rate_global (closed form + DE + Nelder-Mead), seeded
                with the real track's d4 at the point (complex track)
            d6  multistart: d4 padded, the seed library (complex track: clock
                and projector ladders) and the real track's d6
            d8  multistart: d6 padded, d4 padded, library, real track's d8
          -> <out_root>/model17[_real]/pt_<ix>_<iy>.npz
  refine  one round (--round) at --d_ext (4, 6 or 8): every point with a
          positive rate takes the best of its own frame, its neighbours'
          frames (Chebyshev radius --radius), its own smaller frames padded
          and (complex track) the real track's frames, then basin hopping;
          written only if the certified rate drops
          -> pt_<ix>_<iy>_refine_d<m>_r<NN>.npz  (rate_<m>, rate_<m>_prev)

Tracks (--frames): 'complex' (default, non-Hermitian frames, folder model17)
or 'real' (Hermitian frames, folder model17_real).  The complex track reads
the real track's frames as seeds wherever they exist, so it ends at or below.

Every stored rate is certified (independent per-column LP), a rigorous upper
bound of the optimum over frames of that size; padding makes the panels
monotone in d_ext (the collect takes the running minimum over d_ext).

Keys of pt_<ix>_<iy>.npz: model, ix, iy, p1, p2, g, d, dim, floor,
rate_pauli, rate_stab3, rate_weights, rate_<m>, S_<m>, label_<m>, imag_<m>,
t_<m> (m = 4, 6, 8), versions.

Usage:
    python scripts/model17_rate_worker.py --stage seed --task_id 0 --n_chunks 200
    python scripts/model17_rate_worker.py --stage seed --point 10:4
    python scripts/model17_rate_worker.py --stage refine --d_ext 6 --round 1 \\
        --task_id 0 --n_chunks 200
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
from trotter_lindbladian_scan import MODELS, build_bond_lindbladian        # noqa: E402
from framability_rate import RATE_VERSION, spectral_abscissa               # noqa: E402
from framability_rate_global import (minimize_rate_global,                 # noqa: E402
                                     product_weight_optimum,
                                     bundle_rate_polish, RATE_GLOBAL_VERSION)
from framability_rate_frames import pauli_rate, stabilizer_3_rate         # noqa: E402
import rate_complex_worker as rcw                                          # noqa: E402

#   1.0 : first version (d_ext 4 / 6 / 8, real and complex tracks)
PIPELINE_VERSION = '1.0'
MODEL = 'model17'
D_EXTS = (4, 6, 8)
FRAMES = ('complex', 'real')
TOL = rcw.TOL
RATE_TOL = rcw.RATE_TOL


# ---------------------------------------------------------------------------
#  Grid, folders, generator
# ---------------------------------------------------------------------------
def grid():
    spec = MODELS[MODEL]
    return np.asarray(spec.p1_vals, float), np.asarray(spec.p2_vals, float)


def point_list() -> list:
    p1, p2 = grid()
    return [(ix, iy) for ix in range(len(p1)) for iy in range(len(p2))]


def track_dir(out_root, frames: str) -> Path:
    if frames not in FRAMES:
        raise ValueError(f'frames must be one of {FRAMES}, not {frames!r}')
    return Path(out_root) / (MODEL + ('_real' if frames == 'real' else ''))


def generator(g: float, d: float) -> np.ndarray:
    """A = L^T of the bond generator."""
    spec = MODELS[MODEL]
    return build_bond_lindbladian(*spec.build(g, d), spec.dim).real.T


def best_own(args, ix: int, iy: int, m: int):
    return rcw.best_in(track_dir(args.out_root, args.frames), ix, iy, m)


def best_track_real(args, ix: int, iy: int, m: int):
    """The real track's best frame (complex track only; (inf, None, '') else)."""
    if args.frames != 'complex':
        return np.inf, None, ''
    return rcw.best_in(track_dir(args.out_root, 'real'), ix, iy, m)


def save(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + '.tmp.npz')
    np.savez(tmp, rate_version=RATE_VERSION, rate_global_version=RATE_GLOBAL_VERSION,
             pipeline_version=PIPELINE_VERSION, **kw)
    os.replace(tmp, path)                      # never leave a half-written file


def point_header(ix: int, iy: int) -> dict:
    spec = MODELS[MODEL]
    p1, p2 = grid()
    v1, v2 = float(p1[ix]), float(p2[iy])
    return {'model': MODEL, 'ix': ix, 'iy': iy, 'p1': v1, 'p2': v2,
            spec.p1_name: v1, spec.p2_name: v2, 'dim': spec.dim}


def search_args(args, m: int) -> argparse.Namespace:
    """The multistart knobs of rate_complex_worker for d_ext = m."""
    return argparse.Namespace(frames=args.frames, n_starts=args.n_starts,
                              n_kicks=args.n_kicks, kick0=args.kick0,
                              bundle_iters=args.bundle_iters, nm_maxfev=args.nm_maxfev)


# ---------------------------------------------------------------------------
#  Stages
# ---------------------------------------------------------------------------
def stage_seed(ix: int, iy: int, args) -> None:
    out_f = track_dir(args.out_root, args.frames) / f'pt_{ix:03d}_{iy:03d}.npz'
    if out_f.exists() and not args.force:
        print(f'[skip] {out_f.name}', flush=True)
        return
    cplx = args.frames == 'complex'
    t_pt = time.perf_counter()
    out = point_header(ix, iy)
    A = generator(out['p1'], out['p2'])
    rng = np.random.default_rng([args.seed, ix, iy, 17])
    out['floor'] = spectral_abscissa(A)
    out['rate_pauli'] = pauli_rate(A.T)
    out['rate_stab3'] = stabilizer_3_rate(A.T)
    out['rate_weights'] = float(product_weight_optimum(A)[0])
    real = {m: best_track_real(args, ix, iy, m) for m in D_EXTS}
    trk = 'complex' if cplx else 'hermitian'

    # ---- d_ext = 4: closed form + DE --------------------------------------
    t0 = time.perf_counter()
    seeds4 = [real[4][1]] if real[4][1] is not None else []
    S4, mu4, info = minimize_rate_global(
        A, 4, seeds=seeds4, seed=args.seed + 4, de_popsize=args.de_popsize4,
        de_maxiter=args.de_maxiter4, nm_maxfev=args.nm_maxfev4, complex_frames=cplx)
    name = str(info['seed_name'])
    lab4 = 'hermitian track d4' if name.startswith('seed') else f'library {name}'
    if mu4 < info['mu_seed'] - TOL:
        lab4 += ' +opt'
    out.update({'rate_4': mu4, 'S_4': S4, 'label_4': lab4,
                'imag_4': rcw.imag_fraction(S4), 't_4': time.perf_counter() - t0})
    frames = {4: (mu4, S4, lab4)}

    # ---- d_ext = 6, 8: multistart, each seeded with the smaller ones padded -
    for m, budget in ((6, args.max_seconds6), (8, args.max_seconds8)):
        t0 = time.perf_counter()
        seeds = [(f'{trk} d{k} ({frames[k][2]})', frames[k][1])
                 for k in sorted(frames, reverse=True) if frames[k][1] is not None]
        if real[m][1] is not None:
            seeds.append((f'hermitian track d{m} ({real[m][2]})', real[m][1]))
        seeds += rcw.library_seeds(A, m, cplx)
        mu, S, lab, inf = rcw.multistart(A, m, seeds, search_args(args, m), rng,
                                         time.time() + budget)
        out.update({f'rate_{m}': mu, f'S_{m}': S, f'label_{m}': lab,
                    f'imag_{m}': rcw.imag_fraction(S) if S is not None else np.nan,
                    f'mu_seed_{m}': inf['mu_seed'], f't_{m}': time.perf_counter() - t0})
        frames[m] = (mu, S, lab)
    save(out_f, **out)
    print(f'  saved {out_f.name} (g {out["p1"]:g}, d {out["p2"]:g}): '
          + ' '.join(f'd{m}={frames[m][0]:.5f} [{frames[m][2]}]' for m in D_EXTS)
          + f' (Pauli {out["rate_pauli"]:.4f}, weights {out["rate_weights"]:.4f}) '
          f'({time.perf_counter() - t_pt:.0f}s)', flush=True)


def neighbours(ix: int, iy: int, radius: int) -> list:
    p1, p2 = grid()
    return [(ix + dx, iy + dy) for dx in range(-radius, radius + 1)
            for dy in range(-radius, radius + 1)
            if (dx or dy) and 0 <= ix + dx < len(p1) and 0 <= iy + dy < len(p2)]


def stage_refine(ix: int, iy: int, args) -> None:
    m, r = args.d_ext, args.round
    cplx = args.frames == 'complex'
    out_f = (track_dir(args.out_root, args.frames)
             / f'pt_{ix:03d}_{iy:03d}_refine_d{m}_r{r:02d}.npz')
    if out_f.exists():
        return
    own_v, own_S, own_lab = best_own(args, ix, iy, m)
    if own_v <= RATE_TOL:
        return                                   # already rate 0
    lower = {k: best_own(args, ix, iy, k) for k in D_EXTS if k < m}
    if own_S is None and all(v[1] is None for v in lower.values()):
        return                                   # not seeded yet
    t0 = time.perf_counter()
    t_end = time.time() + args.max_seconds
    hdr = point_header(ix, iy)
    A = generator(hdr['p1'], hdr['p2'])
    rng = np.random.default_rng([args.seed, ix, iy, 17, m, r])
    seeds = [(own_lab, own_S)] if own_S is not None else []
    for jx, jy in neighbours(ix, iy, args.radius):
        _, Sn, labn = best_own(args, jx, jy, m)
        if Sn is not None:
            seeds.append((f'nb ({jx},{jy}) {labn}', Sn))
    for k, (_, Sk, _) in lower.items():
        if Sk is not None:
            seeds.append((f'own d{k} padded', Sk))
    for k in D_EXTS:
        if k <= m:
            _, Sk, labk = best_track_real(args, ix, iy, k)
            if Sk is not None:
                seeds.append((f'hermitian track d{k} ({labk})', Sk))
    cands = rcw.evaluate_seeds(A, m, seeds)
    if not cands and own_S is None:
        return
    best_v, best_lab, best_S = cands[0] if cands else (own_v, own_lab, own_S)
    mode = 'transfer' if best_v < own_v - TOL else 'own'
    hop = 0
    for hop in range(1, args.hops + 1):
        if time.time() > t_end or best_v <= TOL:
            break
        sigma = args.scales[(hop - 1) % len(args.scales)]
        vb, Sb = bundle_rate_polish(rcw.kick(best_S, sigma, rng, cplx), A,
                                    n_iter=args.polish_iters, deadline=t_end)
        if np.isfinite(vb) and vb < best_v - TOL:
            best_v, best_S = float(vb), Sb
            best_lab, mode = f'{best_lab} +hop', 'hop'
    if best_v >= own_v - TOL:
        return
    mu = rcw.certify(best_S, A)
    if not (np.isfinite(mu) and mu < own_v - TOL):
        return
    save(out_f, **hdr, **{f'rate_{m}': mu, f'rate_{m}_prev': own_v, f'S_{m}': best_S,
                          f'label_{m}': best_lab, f'imag_{m}': rcw.imag_fraction(best_S),
                          'mode': mode, 'round': r, 'hops': hop,
                          't': time.perf_counter() - t0})
    print(f'  saved {out_f.name}: d{m} {own_v:.5f} -> {mu:.5f} [{mode}] '
          f'({time.perf_counter() - t0:.0f}s)', flush=True)


STAGES = {'seed': stage_seed, 'refine': stage_refine}


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=sorted(STAGES), required=True)
    p.add_argument('--out_root', default='results_rate_model17')
    p.add_argument('--frames', choices=FRAMES, default='complex',
                   help="track: 'complex' (non-Hermitian frames) or 'real' (Hermitian)")
    p.add_argument('--task_id', type=int, default=0)
    p.add_argument('--n_chunks', type=int, default=1)
    p.add_argument('--point', default=None, help='one point, ix:iy')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--force', action='store_true')
    # seed stage
    p.add_argument('--de_popsize4', type=int, default=24)
    p.add_argument('--de_maxiter4', type=int, default=300)
    p.add_argument('--nm_maxfev4', type=int, default=20000)
    p.add_argument('--n_starts', type=int, default=3, help='d6 / d8: seeds polished')
    p.add_argument('--n_kicks', type=int, default=2,
                   help='complex kicks per real seed (complex track)')
    p.add_argument('--kick0', type=float, default=0.05)
    p.add_argument('--bundle_iters', type=int, default=60)
    p.add_argument('--nm_maxfev', type=int, default=400)
    p.add_argument('--max_seconds6', type=float, default=1200.0,
                   help='d6 search budget per point (checked between polishes)')
    p.add_argument('--max_seconds8', type=float, default=1800.0,
                   help='d8 search budget per point')
    # refine stage
    p.add_argument('--d_ext', type=int, choices=D_EXTS, default=6)
    p.add_argument('--round', type=int, default=1)
    p.add_argument('--radius', type=int, default=1)
    p.add_argument('--hops', type=int, default=12)
    p.add_argument('--scales', type=float, nargs='+', default=[0.02, 0.06, 0.15])
    p.add_argument('--polish_iters', type=int, default=40)
    p.add_argument('--max_seconds', type=float, default=900.0)
    args = p.parse_args()

    run = STAGES[args.stage]
    if args.point:
        ix, iy = args.point.split(':')
        run(int(ix), int(iy), args)
        return
    pts = point_list()
    if not (0 <= args.task_id < max(args.n_chunks, 1)):
        sys.exit(f'task_id must be in [0, {args.n_chunks})')
    mine = pts[args.task_id::max(args.n_chunks, 1)]
    if args.stage == 'refine' and mine:
        # each round starts one point later, so a wall-time kill never cuts
        # the same points off in every round
        k = (args.round - 1) % len(mine)
        mine = mine[k:] + mine[:k]
    print(f'[model17 {args.frames} {args.stage}'
          + (f' d{args.d_ext} r{args.round}' if args.stage == 'refine' else '')
          + f'] chunk {args.task_id}/{args.n_chunks}: {len(mine)} of {len(pts)} points',
          flush=True)
    for i, (ix, iy) in enumerate(mine, 1):
        t_pt = time.perf_counter()
        try:
            run(ix, iy, args)
        except Exception as e:                              # noqa: BLE001
            print(f'  ERROR ({ix},{iy}): {type(e).__name__}: {e}', flush=True)
        print(f'  [point {i}/{len(mine)}] ({ix},{iy}): '
              f'{time.perf_counter() - t_pt:.0f}s', flush=True)


if __name__ == '__main__':
    main()

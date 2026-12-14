"""
d_ext = 12 on CUTS of the Rydberg-chain rate map (models ryd_V3, ryd_V10 of
scripts/rydberg_rate_worker.py), converged at d_ext 4, 8 and 12, to decide
which sharp changes of the rate survive a larger frame.

A cut is a grid line, written <model>:<parameter>=<value>:
    ryd_V3:delta=1         the column Delta = 1 (gamma_phi swept)
    ryd_V3:gamma_phi=1.6   the row gamma_phi = 1.6 (Delta swept)
Default cuts (86 points at stride 2):
    ryd_V3:delta=1, ryd_V10:delta=1, ryd_V10:delta=6   rate against dephasing
        (where does the one-for-one credit of the dephasing end?)
    ryd_V3:gamma_phi=0, ryd_V10:gamma_phi=0            rate against detuning,
        no noise (flat region, its edges, how V enters)
    ryd_V3:gamma_phi=1.6                               the wedge around Delta = V

The first run left d_ext 8 unconverged (its warm stage lowered every point),
so a comparison of d_ext 8 and 12 needs both converged.  Unlike the first
run, this one therefore has refine rounds, on the cut points only.

Stages (--stage); every stage is one array over the cut points (one point per
task up to 200 tasks):
  refine  one round (--round) at --d_ext (4, 8 or 12): the point takes the
          best of its own frame, the frames of its grid neighbours (radius 1)
          and of the cut points within --radius, its own smaller frames
          padded, and the mirror point's frame (ryd_V3: the model is the same
          at Delta and 2V - Delta up to a flip of every spin, which maps a
          frame S to diag(1, 1, -1, -1) S); the best --n_polish are
          bundle-polished, then basin hopping (kicks at --scales, each
          followed by a polish).  Written only if the certified rate drops by
          more than --min_gain.
          -> pt_<ix>_<iy>_cut_d<m>_r<NN>.npz  (rate_<m>, rate_<m>_prev)
  seed12  d_ext 12 from scratch at every cut point: its d8 and d4 frames
          padded, the mirror point's d8 frame, the seed library at 12 columns
          (clock ladders with 10 phases, projector ladders), then --n_random12
          random frames; bundle polishes, certification.
          -> pt_<ix>_<iy>_d12.npz  (rate_12, S_12)

All files go into the folders of the first run
(<out_root>/<model>_s<stride>/), which must still hold its pt_*.npz files:
they are the starts.  Every stored rate is certified (independent per-column
LP).

Usage:
    python scripts/rydberg_cuts_worker.py --stage refine --d_ext 8 --round 1 \\
        --task_id 0 --n_chunks 86
    python scripts/rydberg_cuts_worker.py --stage seed12 --task_id 0 --n_chunks 86
    python scripts/rydberg_cuts_worker.py --stage seed12 --dry_run --n_chunks 86
    python scripts/rydberg_cuts_worker.py --smoke --out_root results_rate_rydberg/_smoke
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
from trotter_lindbladian_scan import MODELS, MODEL_RYDC_V, MODEL_RYDC_Z    # noqa: E402
from framability_rate import RATE_VERSION                                  # noqa: E402
from framability_rate_global import (bundle_rate_polish, frame_rate_value, # noqa: E402
                                     frame_from_x, x_from_frame,
                                     RATE_GLOBAL_VERSION)
import rate_complex_worker as rcw                                          # noqa: E402
import rydberg_rate_worker as rw                                           # noqa: E402

#   1.0 : first version (refine at d_ext 4 / 8 / 12 and seed12 on cuts)
PIPELINE_VERSION = '1.0'
D_ALL = (4, 8, 12)
DEFAULT_CUTS = ('ryd_V3:delta=1', 'ryd_V10:delta=1', 'ryd_V10:delta=6',
                'ryd_V3:gamma_phi=0', 'ryd_V10:gamma_phi=0', 'ryd_V3:gamma_phi=1.6')
TOL = rcw.TOL
RATE_TOL = rcw.RATE_TOL
# conjugation by X on the Pauli coefficients (c_I, c_X, c_Y, c_Z): Y, Z -> -Y, -Z
MIRROR = np.diag([1.0, 1.0, -1.0, -1.0])


# ---------------------------------------------------------------------------
#  Cuts
# ---------------------------------------------------------------------------
def parse_cut(spec: str, stride: int) -> tuple:
    """'<model>:<parameter>=<value>' -> (model, axis, index) in the line
    convention of rydberg_rate_worker: axis 'y' = the column ix = index
    (first parameter fixed), axis 'x' = the row iy = index."""
    try:
        model, rest = spec.split(':', 1)
        name, value = rest.split('=', 1)
        value = float(value)
    except ValueError:
        raise SystemExit(f'cut {spec!r}: expected <model>:<parameter>=<value>')
    if model not in MODELS:
        raise SystemExit(f'cut {spec!r}: unknown model {model!r}')
    m = MODELS[model]
    p1, p2 = rw.grid(model, stride)
    if name == m.p1_name:
        vals, axis = p1, 'y'
    elif name == m.p2_name:
        vals, axis = p2, 'x'
    else:
        raise SystemExit(f'cut {spec!r}: parameter must be {m.p1_name} or {m.p2_name}')
    k = int(np.argmin(np.abs(vals - value)))
    if abs(vals[k] - value) > 1e-9:
        raise SystemExit(f'cut {spec!r}: {value:g} is not on the grid at stride {stride} '
                         f'(nearest {vals[k]:g})')
    return model, axis, k


def cut_lines(cuts, stride: int) -> list:
    return [parse_cut(c, stride) for c in cuts]


def cut_points(cuts, stride: int) -> list:
    """Every point of every cut once, (model, ix, iy), in cut order."""
    out, seen = [], set()
    for model, axis, idx in cut_lines(cuts, stride):
        for ix, iy in rw.line_points(model, axis, idx, stride):
            if (model, ix, iy) not in seen:
                seen.add((model, ix, iy))
                out.append((model, ix, iy))
    return out


def neighbours(model: str, ix: int, iy: int, args) -> list:
    """Grid points within Chebyshev radius 1, and cut points of the same
    model within --radius."""
    p1, p2 = rw.grid(model, args.stride)
    out = [(ix + dx, iy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
           if (dx or dy) and 0 <= ix + dx < len(p1) and 0 <= iy + dy < len(p2)]
    for mdl, jx, jy in args.cut_pts:
        if mdl == model and (jx, jy) != (ix, iy) and (jx, jy) not in out \
                and max(abs(jx - ix), abs(jy - iy)) <= args.radius:
            out.append((jx, jy))
    return out


def mirror_index(model: str, ix: int, stride: int):
    """Index of Delta' = z V - Delta (the point with the opposite
    longitudinal field) if it is on the grid, else None."""
    V = MODEL_RYDC_V.get(model)
    if V is None:
        return None
    p1, _ = rw.grid(model, stride)
    target = MODEL_RYDC_Z * V - p1[ix]
    k = int(np.argmin(np.abs(p1 - target)))
    return k if abs(p1[k] - target) < 1e-9 else None


def mirror_seed(folder: Path, model: str, ix: int, iy: int, m: int, stride: int):
    """[(label, frame)] of the mirror point's best d_ext-m frame, mapped to
    this point (same rate here as there), or []."""
    jx = mirror_index(model, ix, stride)
    if jx is None or jx == ix:
        return []
    S = rcw.best_in(folder, jx, iy, m)[1]
    if S is None:
        return []
    return [(f'mirror ({jx},{iy}) d{m}', MIRROR @ np.asarray(S))]


def save(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + '.tmp.npz')
    np.savez(tmp, rate_version=RATE_VERSION, rate_global_version=RATE_GLOBAL_VERSION,
             cuts_pipeline_version=PIPELINE_VERSION, **kw)
    os.replace(tmp, path)                      # never leave a half-written file


def tagged(label: str, suffix: str) -> str:
    """label + suffix, once (labels are carried from round to round)."""
    return label if label.endswith(suffix) else f'{label} {suffix}'


def per_dext(args, name: str, m: int):
    """The knob <name><m> of the frame size m (e.g. max_seconds12)."""
    return getattr(args, f'{name}{m}')


# ---------------------------------------------------------------------------
#  Stage seed12
# ---------------------------------------------------------------------------
def stage_seed12(model: str, ix: int, iy: int, args) -> None:
    folder = rw.model_dir(args.out_root, model, args.stride)
    out_f = folder / f'pt_{ix:03d}_{iy:03d}_d12.npz'
    if out_f.exists() and not args.force:
        print(f'[skip] {model} {out_f.name}', flush=True)
        return
    t0 = time.perf_counter()
    hdr = rcw.point_header(model, ix, iy, args)
    A = rcw.generator(model, hdr['p1'], hdr['p2'])
    t_det = time.time() + args.det_share * args.max_seconds_seed12
    t_end = time.time() + args.max_seconds_seed12
    # the same kicks and random frames at every point (common random numbers)
    rng_kick = np.random.default_rng([args.seed, 12, 0])
    rng_rand = np.random.default_rng([args.seed, 12, 1])
    seeds = []
    for k in (8, 4):
        Sk = rcw.best_in(folder, ix, iy, k)[1]
        if Sk is not None:
            seeds.append((f'own d{k} padded', Sk))
    seeds += mirror_seed(folder, model, ix, iy, 8, args.stride)
    seeds += rcw.library_seeds(A, 12, True)
    sa = argparse.Namespace(frames='complex', n_starts=args.n_starts12, n_kicks=args.n_kicks,
                            kick0=args.kick0, bundle_iters=args.polish_iters12,
                            nm_maxfev=args.nm_maxfev12)
    mu, S, lab, info = rcw.multistart(A, 12, seeds, sa, rng_kick, t_det)
    mu_det, n_done, n_better = mu, 0, 0
    if S is not None and args.n_random12 > 0:
        ra = argparse.Namespace(bundle_iters_random=args.bundle_iters_random12,
                                nm_maxfev=args.nm_maxfev12)
        mu, S, lab, n_done, n_better = rw.random_restarts(
            A, 12, (mu, S, lab), args.n_random12, rng_rand, ra, t_end)
    save(out_f, **hdr, rate_12=mu, S_12=S, label_12=lab,
         imag_12=rcw.imag_fraction(S) if S is not None else np.nan,
         mu_seed_12=info['mu_seed'], mu_det_12=mu_det, n_random_12=n_done,
         n_random_better_12=n_better, t_12=time.perf_counter() - t0)
    print(f'  saved {model} {out_f.name} (p1 {hdr["p1"]:g}, p2 {hdr["p2"]:g}): '
          f'd12={mu:.5f} [{lab}] (best start {info["mu_seed"]:.5f}) '
          f'({time.perf_counter() - t0:.0f}s)', flush=True)


# ---------------------------------------------------------------------------
#  Stage refine
# ---------------------------------------------------------------------------
def stage_refine(model: str, ix: int, iy: int, args) -> None:
    m, r = args.d_ext, args.round
    folder = rw.model_dir(args.out_root, model, args.stride)
    out_f = folder / f'pt_{ix:03d}_{iy:03d}_cut_d{m}_r{r:02d}.npz'
    if out_f.exists() and not args.force:
        return
    own_v, own_S, own_lab = rcw.best_in(folder, ix, iy, m)
    if own_v <= RATE_TOL:
        return                                   # already rate 0
    t0 = time.perf_counter()
    t_end = time.time() + per_dext(args, 'max_seconds', m)
    hdr = rcw.point_header(model, ix, iy, args)
    A = rcw.generator(model, hdr['p1'], hdr['p2'])
    rng = np.random.default_rng([args.seed, ix, iy, len(model), m, r])
    seeds = [(own_lab, own_S)] if own_S is not None else []
    for jx, jy in neighbours(model, ix, iy, args):
        Sn = rcw.best_in(folder, jx, jy, m)[1]
        if Sn is not None:
            seeds.append((f'nb ({jx},{jy})', Sn))
    seeds += mirror_seed(folder, model, ix, iy, m, args.stride)
    for k in D_ALL:
        if k < m:
            Sk = rcw.best_in(folder, ix, iy, k)[1]
            if Sk is not None:
                seeds.append((f'own d{k} padded', Sk))
    cands = rcw.evaluate_seeds(A, m, seeds)
    if not cands:
        print(f'  [{model} ({ix},{iy}) d{m}] nothing to start from', flush=True)
        return
    best_v, best_lab, best_S = cands[0]
    mode = 'transfer' if best_v < own_v - TOL else 'own'
    n_it = per_dext(args, 'polish_iters', m)
    # ---- polish the best candidates ---------------------------------------
    for v0, lab, S0 in cands[:args.n_polish]:
        if time.time() > t_end or best_v <= TOL:
            break
        vb, Sb = bundle_rate_polish(S0, A, n_iter=n_it, deadline=t_end)
        if np.isfinite(vb) and vb < best_v - TOL:
            best_v, best_S, best_lab, mode = float(vb), Sb, tagged(lab, '+bundle'), 'polish'
    # ---- basin hopping -----------------------------------------------------
    hop = 0
    for hop in range(1, args.hops + 1):
        if time.time() > t_end or best_v <= TOL:
            break
        sigma = args.scales[(hop - 1) % len(args.scales)]
        vb, Sb = bundle_rate_polish(rcw.kick(best_S, sigma, rng, True), A,
                                    n_iter=n_it, deadline=t_end)
        if np.isfinite(vb) and vb < best_v - TOL:
            best_v, best_S = float(vb), Sb
            best_lab, mode = tagged(best_lab, '+hop'), 'hop'
    # ---- Nelder-Mead touch-up (closed form at d4; off at d12) ---------------
    nm = per_dext(args, 'nm_maxfev', m)
    if nm > 0 and best_v > TOL and time.time() < t_end:
        obj = lambda x: frame_rate_value(frame_from_x(x, m), A)   # noqa: E731
        v_nm, x_nm = rcw.nelder_mead(obj, x_from_frame(best_S, True), nm, t_end)
        if np.isfinite(v_nm) and v_nm < best_v - TOL:
            best_v, best_S, best_lab = float(v_nm), frame_from_x(x_nm, m), tagged(best_lab, '+nm')
    if best_v >= own_v - args.min_gain:
        print(f'  [{model} ({ix},{iy}) d{m} r{r}] no gain ({own_v:.5f}) '
              f'({time.perf_counter() - t0:.0f}s)', flush=True)
        return
    mu = rcw.certify(best_S, A)
    if not np.isfinite(mu) or max(mu, best_v) >= own_v - args.min_gain:
        print(f'  [{model} ({ix},{iy}) d{m} r{r}] gain lost in certification', flush=True)
        return
    mu = max(mu, best_v)
    save(out_f, **hdr, **{f'rate_{m}': mu, f'rate_{m}_prev': own_v, f'S_{m}': best_S,
                          f'label_{m}': best_lab, f'imag_{m}': rcw.imag_fraction(best_S),
                          'mode': mode, 'round': r, 'hops': hop,
                          't': time.perf_counter() - t0})
    print(f'  saved {model} {out_f.name}: d{m} {own_v:.5f} -> {mu:.5f} [{mode}: {best_lab}] '
          f'({time.perf_counter() - t0:.0f}s)', flush=True)


STAGES = {'seed12': stage_seed12, 'refine': stage_refine}


# ---------------------------------------------------------------------------
#  Smoke test (budgets of seconds; every code path; raises on failure)
# ---------------------------------------------------------------------------
def smoke(args) -> None:
    """Two neighbouring points of ryd_V3 in a scratch root: their cold files
    (made here if missing), seed12, and one refine round at every d_ext."""
    model, pts = 'ryd_V3', [(0, 0), (1, 0)]
    cold = argparse.Namespace(
        out_root=args.out_root, stride=args.stride, force=False, d_exts=[4, 8],
        seed=args.seed, de_popsize4=2, de_maxiter4=3, nm_maxfev4=200, n_starts=2,
        n_kicks=1, kick0=0.05, bundle_iters=3, nm_maxfev=30, n_random=1,
        bundle_iters_random=3, max_seconds8=600.0, det_share=0.5)
    for ix, iy in pts:
        rw.stage_cold(model, ix, iy, cold)
    args.force = True
    args.cut_pts = [(model, ix, iy) for ix, iy in pts]
    args.n_starts12, args.n_random12, args.bundle_iters_random12 = 2, 1, 2
    args.polish_iters4 = args.polish_iters8 = args.polish_iters12 = 2
    args.nm_maxfev4, args.nm_maxfev8, args.nm_maxfev12 = 50, 20, 0
    args.n_polish, args.hops, args.n_kicks = 1, 1, 1
    args.max_seconds_seed12 = 900.0
    args.max_seconds4 = args.max_seconds8 = args.max_seconds12 = 600.0
    for ix, iy in pts:
        stage_seed12(model, ix, iy, args)
    for m in D_ALL:
        args.d_ext, args.round = m, 1
        for ix, iy in pts:
            stage_refine(model, ix, iy, args)
    folder = rw.model_dir(args.out_root, model, args.stride)
    for ix, iy in pts:
        for m in D_ALL:
            v, S, _ = rcw.best_in(folder, ix, iy, m)
            if S is None or not np.isfinite(v):
                raise RuntimeError(f'smoke: no finite d{m} rate at ({ix},{iy})')
            print(f'smoke: ({ix},{iy}) d{m} = {v:.5f}', flush=True)
    S = rcw.best_in(folder, 0, 0, 8)[1]
    p1, p2 = rw.grid(model, args.stride)
    A0 = rcw.generator(model, float(p1[0]), float(p2[0]))
    jx = mirror_index(model, 0, args.stride)
    if jx is not None:                      # the mirror map must keep the rate
        A1 = rcw.generator(model, float(p1[jx]), float(p2[0]))
        a, b = frame_rate_value(S, A0), frame_rate_value(MIRROR @ S, A1)
        print(f'smoke: mirror check {a:.6f} vs {b:.6f}', flush=True)
        if abs(a - b) > 1e-4 * max(1.0, abs(a)):   # a wrong map is off by O(1)
            raise RuntimeError('smoke: the mirror map changed the rate')
    print('smoke: OK', flush=True)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def dry_run(args, pts: list) -> None:
    n = max(args.n_chunks, 1)
    sizes = [len(pts[t::n]) for t in range(n)]
    print(f'[dry run] stage {args.stage}: {len(pts)} cut points over {n} tasks '
          f'({min(sizes)} to {max(sizes)} per task; stride {args.stride})')
    for spec, (model, axis, idx) in zip(args.cuts, cut_lines(args.cuts, args.stride)):
        line = rw.line_points(model, axis, idx, args.stride)
        p1, p2 = rw.grid(model, args.stride)
        ends = [(p1[ix], p2[iy]) for ix, iy in (line[0], line[-1])]
        print(f'  {spec}: {len(line)} points, ({ends[0][0]:g}, {ends[0][1]:g}) to '
              f'({ends[1][0]:g}, {ends[1][1]:g}); mirror on grid: '
              f'{mirror_index(model, line[0][0], args.stride) is not None}')
    for t in list(range(min(n, 3))) + ([n - 1] if n > 3 else []):
        print(f'  task {t}: ' + ', '.join(f'{m}:{ix}:{iy}' for m, ix, iy in pts[t::n]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=sorted(STAGES), default='seed12')
    p.add_argument('--cuts', nargs='+', default=list(DEFAULT_CUTS))
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--out_root', default='results_rate_rydberg')
    p.add_argument('--task_id', type=int, default=0)
    p.add_argument('--n_chunks', type=int, default=1)
    p.add_argument('--point', default=None, help='one point, model:ix:iy (coarse grid)')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--force', action='store_true')
    p.add_argument('--n_kicks', type=int, default=1, help='complex kicks per real seed')
    p.add_argument('--kick0', type=float, default=0.05)
    # seed12
    p.add_argument('--n_starts12', type=int, default=3)
    p.add_argument('--n_random12', type=int, default=4)
    p.add_argument('--bundle_iters_random12', type=int, default=50)
    p.add_argument('--max_seconds_seed12', type=float, default=5400.0)
    p.add_argument('--det_share', type=float, default=0.6)
    # refine
    p.add_argument('--d_ext', type=int, choices=D_ALL, default=12)
    p.add_argument('--round', type=int, default=1)
    p.add_argument('--radius', type=int, default=2, help='cut points this close are neighbours')
    p.add_argument('--n_polish', type=int, default=2, help='best candidates polished')
    p.add_argument('--hops', type=int, default=8)
    p.add_argument('--scales', type=float, nargs='+', default=[0.02, 0.06, 0.15])
    p.add_argument('--min_gain', type=float, default=1e-6)
    for m, (it, nm, sec) in {4: (60, 6000, 600.0), 8: (50, 400, 1500.0),
                             12: (30, 0, 3000.0)}.items():
        p.add_argument(f'--polish_iters{m}', type=int, default=it)
        p.add_argument(f'--nm_maxfev{m}', type=int, default=nm)
        p.add_argument(f'--max_seconds{m}', type=float, default=sec)
    args = p.parse_args()

    if args.smoke:
        smoke(args)
        return
    args.cut_pts = cut_points(args.cuts, args.stride)
    pts = args.cut_pts
    if args.dry_run:
        dry_run(args, pts)
        return
    run = STAGES[args.stage]
    if args.point:
        mdl, ix, iy = args.point.split(':')
        run(mdl, int(ix), int(iy), args)
        return
    if not (0 <= args.task_id < max(args.n_chunks, 1)):
        sys.exit(f'task_id must be in [0, {args.n_chunks})')
    mine = pts[args.task_id::max(args.n_chunks, 1)]
    print(f'[rydberg cuts {args.stage}'
          + (f' d{args.d_ext} r{args.round}' if args.stage == 'refine' else '')
          + f'] chunk {args.task_id}/{args.n_chunks}: {len(mine)} of {len(pts)} points',
          flush=True)
    for i, (mdl, ix, iy) in enumerate(mine, 1):
        t_pt = time.perf_counter()
        try:
            run(mdl, ix, iy, args)
        except Exception as e:                              # noqa: BLE001
            print(f'  ERROR {mdl} ({ix},{iy}): {type(e).__name__}: {e}', flush=True)
        print(f'  [point {i}/{len(mine)}] {mdl} ({ix},{iy}): '
              f'{time.perf_counter() - t_pt:.0f}s', flush=True)


if __name__ == '__main__':
    main()

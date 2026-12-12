"""
INITIAL framability-rate data of the nearest-neighbour Rydberg chain with Z
dephasing (trotter_lindbladian_scan models ryd_V3, ryd_V10:
H = (Omega/2) sum X - Delta sum n + V sum n n, jump sqrt(gamma_phi) Z, Omega = 1,
no decay), on the (Delta, gamma_phi) grid at d_ext = 4 and 8, complex frames
(non-Hermitian elements, complex coefficients), D = S (x) S.

"Initial" = random re-initialisations (stage cold) and warm starts along the
grid lines (stage warm).  There are NO refine rounds: no basin hopping, no
loop to convergence.

Grid: every model's own grid taken with --stride (default 2: Delta step 0.5,
gamma_phi step 0.2, 21 x 9 = 189 points per V, 378 in all).  A later run at
stride 1 lands on the same physical points at every second index.

Stages (--stage):
  cold   per point, independent of every other point (all points of all models
         form ONE flat list; task t of n_chunks takes points t, t + n_chunks,
         ...):
           fixed frames: floor (spectral abscissa), Pauli, stabilizer-3, the
               exact rescaled-Pauli optimum diag(1, sX, sY, sZ)
           d4  closed form + differential evolution (a random population of
               24 x 24 members next to the seed library) + Nelder-Mead
           d8  deterministic starts (d4 padded, the seed library with the
               clock and projector ladders; the best --n_starts are bundle-
               polished, then Nelder-Mead), then --n_random RANDOM frames,
               each bundle-polished; the best is certified
         The random numbers are the same at every grid point (common random
         numbers), so neighbouring points start from the same frames and the
         rate map carries less start-to-start noise.
         -> <out_root>/<model>_s<stride>/pt_<ix>_<iy>.npz (written after every
            d_ext, so a wall-time kill loses at most one search)
  warm   one task per grid LINE (a row: gamma_phi fixed, Delta swept; or a
         column: Delta fixed, gamma_phi swept; task t takes lines t, t +
         n_chunks, ...).  The line is swept forward and then backward.  At
         every point and d_ext the starts are the best frame of the previous
         point of the sweep (the warm start) and the point's own smaller
         frame padded; both are polished (bundle, complex kicks of real
         frames, Nelder-Mead) and the best is certified.  The point's own
         stored frame is not polished again; it is the value to beat, and a
         file is written only if the certified rate drops below it by more
         than --min_gain.  The best frame of the point is carried on.
         -> pt_<ix>_<iy>_warm<p>_d<m>_<x|y><f|b>.npz   (p = --warm_pass)
            and the markers warm<p>_<x|y><NNN>.progress (a killed sweep
            resumes where it stopped) and .done (the line is finished)

Every stored rate is certified (independent per-column LP), a rigorous upper
bound of the optimum over frames of that size.  The collect takes the minimum
over all files of a point and the running minimum over d_ext.

Keys of pt_<ix>_<iy>.npz: model, ix, iy, ix_full, iy_full, stride, p1, p2,
delta, gamma_phi, dim, V, floor, rate_pauli, rate_stab3, rate_weights,
rate_<m>, S_<m> (complex 4 x m), label_<m>, imag_<m>, t_<m> (m = 4, 8),
mu_det_8 (before the random starts), n_random_8, n_random_better_8, versions.

Usage:
    python scripts/rydberg_rate_worker.py --stage cold --task_id 0 --n_chunks 200
    python scripts/rydberg_rate_worker.py --stage warm --task_id 0 --n_chunks 60
    python scripts/rydberg_rate_worker.py --stage cold --dry_run --n_chunks 200
    python scripts/rydberg_rate_worker.py --stage cold --point ryd_V3:3:1 --d_exts 4
    python scripts/rydberg_rate_worker.py --smoke --out_root results_rate_rydberg/_smoke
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
from trotter_lindbladian_scan import MODELS, MODEL_RYDC_V                  # noqa: E402
from framability_rate import RATE_VERSION, spectral_abscissa               # noqa: E402
from framability_rate_global import (minimize_rate_global,                 # noqa: E402
                                     product_weight_optimum, bundle_rate_polish,
                                     frame_rate_value, frame_from_x, x_from_frame,
                                     n_params, RATE_GLOBAL_VERSION)
from framability_rate_frames import pauli_rate, stabilizer_3_rate         # noqa: E402
import rate_complex_worker as rcw                                          # noqa: E402

#   1.0 : first version (cold + warm, d_ext 4 / 8, complex frames, stride 2)
PIPELINE_VERSION = '1.0'
DEFAULT_MODELS = tuple(MODEL_RYDC_V)          # ('ryd_V3', 'ryd_V10')
D_EXTS = (4, 8)
FRAMES = 'complex'
TOL = rcw.TOL
RATE_TOL = rcw.RATE_TOL
AXES = ('x', 'y')                             # x: sweep p1 (Delta); y: sweep p2 (gamma_phi)


# ---------------------------------------------------------------------------
#  Grid, folders, lists
# ---------------------------------------------------------------------------
def grid(model: str, stride: int):
    return rcw.grid(model, stride)


def model_dir(out_root, model: str, stride: int) -> Path:
    return rcw.model_dir(out_root, model, stride, FRAMES)


def point_list(models, stride: int) -> list:
    """Flat list of (model, ix, iy) over every model's coarse grid."""
    return rcw.point_list(models, stride)


def line_list(models, stride: int) -> list:
    """Every grid line (model, axis, index): axis 'x' = the row iy = index
    (Delta swept), axis 'y' = the column ix = index (gamma_phi swept).  Rows
    and columns of all models alternate, so every task gets a mix of long and
    short lines when there are fewer tasks than lines."""
    per_model = []
    for model in models:
        p1, p2 = grid(model, stride)
        rows = [(model, 'x', iy) for iy in range(len(p2))]
        cols = [(model, 'y', ix) for ix in range(len(p1))]
        per_model.append(rows + cols)
    out = []
    for k in range(max(len(v) for v in per_model)):
        out += [v[k] for v in per_model if k < len(v)]
    return out


def line_points(model: str, axis: str, idx: int, stride: int) -> list:
    p1, p2 = grid(model, stride)
    if axis == 'x':
        return [(ix, idx) for ix in range(len(p1))]
    return [(idx, iy) for iy in range(len(p2))]


def save(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + '.tmp.npz')
    np.savez(tmp, rate_version=RATE_VERSION, rate_global_version=RATE_GLOBAL_VERSION,
             pipeline_version=PIPELINE_VERSION, **kw)
    os.replace(tmp, path)                      # never leave a half-written file


def load_point(path: Path) -> dict:
    """The stored keys of a cold file ({} if missing or unreadable)."""
    if not path.exists():
        return {}
    try:
        d = np.load(path, allow_pickle=True)
        return {k: d[k] for k in d.files
                if k not in ('rate_version', 'rate_global_version', 'pipeline_version')}
    except Exception:                                       # noqa: BLE001
        return {}


def cold_done(path: Path, d_exts=D_EXTS) -> bool:
    out = load_point(path)
    return bool(out) and all(f'rate_{m}' in out and f'S_{m}' in out for m in d_exts)


def search_args(args, *, n_starts=None, nm_maxfev=None) -> argparse.Namespace:
    """The multistart knobs of rate_complex_worker."""
    return argparse.Namespace(
        frames=FRAMES, n_kicks=args.n_kicks, kick0=args.kick0,
        n_starts=args.n_starts if n_starts is None else n_starts,
        bundle_iters=args.bundle_iters,
        nm_maxfev=args.nm_maxfev if nm_maxfev is None else nm_maxfev)


# ---------------------------------------------------------------------------
#  Random re-initialisations
# ---------------------------------------------------------------------------
def random_frame(m: int, rng) -> np.ndarray:
    """A random complex m-column frame: identity first, the free entries
    uniform in the unit square of the complex plane, columns projected onto
    the operator-norm ball."""
    return frame_from_x(rng.uniform(-1.0, 1.0, n_params(m, True)), m)


def random_restarts(A, m: int, best, n_random: int, rng, args, t_end: float):
    """--n_random random frames, each bundle-polished; if one beats `best`
    (rate, frame, label) it gets a Nelder-Mead touch-up and is certified.
    Returns (rate, frame, label, n_done, n_better)."""
    mu0, S0, lab0 = best
    cur_v, cur_S, cur_lab = mu0, S0, lab0
    n_done = n_better = 0
    for i in range(n_random):
        if time.time() > t_end or cur_v <= TOL:
            break
        vb, Sb = bundle_rate_polish(random_frame(m, rng), A,
                                    n_iter=args.bundle_iters_random, deadline=t_end)
        n_done += 1
        if np.isfinite(vb) and vb < cur_v - TOL:
            cur_v, cur_S, cur_lab = float(vb), Sb, f'random {i} +bundle'
            n_better += 1
    if cur_S is S0:
        return mu0, S0, lab0, n_done, 0
    if args.nm_maxfev > 0 and time.time() < t_end:
        obj = lambda x: frame_rate_value(frame_from_x(x, m), A)   # noqa: E731
        v_nm, x_nm = rcw.nelder_mead(obj, x_from_frame(cur_S, True),
                                     args.nm_maxfev, t_end)
        if np.isfinite(v_nm) and v_nm < cur_v - TOL:
            cur_v, cur_S, cur_lab = float(v_nm), frame_from_x(x_nm, m), f'{cur_lab} +nm'
    mu = rcw.certify(cur_S, A)
    if not np.isfinite(mu) or max(mu, cur_v) >= mu0 - TOL:
        return mu0, S0, lab0, n_done, n_better      # the certified value did not drop
    return max(mu, cur_v), cur_S, cur_lab, n_done, n_better


# ---------------------------------------------------------------------------
#  Stage cold
# ---------------------------------------------------------------------------
def stage_cold(model: str, ix: int, iy: int, args) -> None:
    out_f = model_dir(args.out_root, model, args.stride) / f'pt_{ix:03d}_{iy:03d}.npz'
    out = {} if args.force else load_point(out_f)
    todo = [m for m in args.d_exts if f'rate_{m}' not in out or f'S_{m}' not in out]
    if not todo:
        print(f'[skip] {model} {out_f.name}', flush=True)
        return
    t_pt = time.perf_counter()
    out.update(rcw.point_header(model, ix, iy, args))
    out['V'] = MODEL_RYDC_V.get(model, np.nan)
    A = rcw.generator(model, out['p1'], out['p2'])
    if 'rate_pauli' not in out:
        out['floor'] = spectral_abscissa(A)
        out['rate_pauli'] = pauli_rate(A.T)
        out['rate_stab3'] = stabilizer_3_rate(A.T)
        out['rate_weights'] = float(product_weight_optimum(A)[0])

    # ---- d_ext = 4: closed form + DE (random population) + Nelder-Mead -----
    if 4 in todo:
        t0 = time.perf_counter()
        S4, mu4, info = minimize_rate_global(
            A, 4, seeds=[], seed=args.seed + 4, de_popsize=args.de_popsize4,
            de_maxiter=args.de_maxiter4, nm_maxfev=args.nm_maxfev4, complex_frames=True)
        lab4 = f'library {info["seed_name"]}'
        if mu4 < info['mu_seed'] - TOL:
            lab4 += ' +opt'
        out.update({'rate_4': mu4, 'S_4': S4, 'label_4': lab4,
                    'imag_4': rcw.imag_fraction(S4), 'mu_seed_4': info['mu_seed'],
                    'mu_de_4': info['mu_de'], 't_4': time.perf_counter() - t0})
        save(out_f, **out)

    # ---- d_ext = 8: deterministic starts, then random frames ---------------
    if 8 in todo:
        t0 = time.perf_counter()
        t_det = time.time() + args.det_share * args.max_seconds8
        t_end = time.time() + args.max_seconds8
        # the same kicks and the same random frames at every grid point
        # (common random numbers; separate streams, since the number of
        # kicks drawn depends on the point)
        rng_kick = np.random.default_rng([args.seed, 8, 0])
        rng_rand = np.random.default_rng([args.seed, 8, 1])
        seeds = []
        if 'S_4' in out:
            seeds.append((f'complex d4 ({str(out["label_4"])})', np.asarray(out['S_4'])))
        seeds += rcw.library_seeds(A, 8, True)
        mu, S, lab, info = rcw.multistart(A, 8, seeds, search_args(args), rng_kick, t_det)
        mu_det = mu
        n_done = n_better = 0
        if S is not None and args.n_random > 0:
            mu, S, lab, n_done, n_better = random_restarts(
                A, 8, (mu, S, lab), args.n_random, rng_rand, args, t_end)
        out.update({'rate_8': mu, 'S_8': S, 'label_8': lab,
                    'imag_8': rcw.imag_fraction(S) if S is not None else np.nan,
                    'mu_seed_8': info['mu_seed'], 'mu_det_8': mu_det,
                    'n_random_8': n_done, 'n_random_better_8': n_better,
                    't_8': time.perf_counter() - t0})
        save(out_f, **out)
    print(f'  saved {model} {out_f.name} (Delta {out["p1"]:g}, gamma_phi {out["p2"]:g}): '
          + ' '.join(f'd{m}={float(out[f"rate_{m}"]):.5f} [{str(out[f"label_{m}"])}]'
                     for m in D_EXTS if f'rate_{m}' in out)
          + f' (Pauli {float(out["rate_pauli"]):.4f}, weights {float(out["rate_weights"]):.4f},'
          f' floor {float(out["floor"]):.4f}) ({time.perf_counter() - t_pt:.0f}s)', flush=True)


# ---------------------------------------------------------------------------
#  Stage warm
# ---------------------------------------------------------------------------
def warm_point(model: str, ix: int, iy: int, prev: dict, tag: str, args) -> dict:
    """One point of a sweep.  prev = {m: (frame, (ix, iy))} of the previous
    point (empty at the first one): its frames are the warm starts here.
    The point's own stored frame is NOT polished again (that would be a
    refine round); it is only the value to beat.  Returns {m: (best frame of
    this point, (ix, iy))}."""
    folder = model_dir(args.out_root, model, args.stride)
    hdr = rcw.point_header(model, ix, iy, args)
    A = rcw.generator(model, hdr['p1'], hdr['p2'])
    # the same kicks at every point of every line (common random numbers)
    rng = np.random.default_rng([args.seed, 99])
    here = {}
    for m in args.d_exts:
        own_v, own_S, _ = rcw.best_in(folder, ix, iy, m)
        if own_S is not None:
            here[m] = (own_S, (ix, iy))
        seeds = []
        if m in prev:
            seeds.append((f'warm {tag} from ({prev[m][1][0]},{prev[m][1][1]})', prev[m][0]))
        seeds += [(f'own d{k} padded', here[k][0]) for k in here if k < m]
        if not seeds or own_v <= RATE_TOL:          # nothing to start from / rate 0
            continue
        t0 = time.perf_counter()
        sa = search_args(args, n_starts=len(seeds),
                         nm_maxfev=args.nm_maxfev_warm4 if m == 4 else args.nm_maxfev)
        mu, S, lab, _ = rcw.multistart(A, m, seeds, sa, rng,
                                       time.time() + args.max_seconds_warm)
        if S is None or not np.isfinite(mu) or mu >= own_v - args.min_gain:
            continue
        out_f = folder / f'pt_{ix:03d}_{iy:03d}_warm{args.warm_pass}_d{m}_{tag}.npz'
        save(out_f, **hdr, **{f'rate_{m}': mu, f'rate_{m}_prev': own_v, f'S_{m}': S,
                              f'label_{m}': lab, f'imag_{m}': rcw.imag_fraction(S),
                              'sweep': tag, 'warm_pass': args.warm_pass,
                              't': time.perf_counter() - t0})
        print(f'    saved {out_f.name}: d{m} {own_v:.5f} -> {mu:.5f} [{lab}] '
              f'({time.perf_counter() - t0:.0f}s)', flush=True)
        here[m] = (S, (ix, iy))
    return here


def stored_best(model: str, ix: int, iy: int, args) -> dict:
    """{m: (best stored frame of the point, (ix, iy))}: what a sweep carries
    on from this point (the state of a sweep is on disk, so it can resume)."""
    folder = model_dir(args.out_root, model, args.stride)
    out = {}
    for m in args.d_exts:
        S = rcw.best_in(folder, ix, iy, m)[1]
        if S is not None:
            out[m] = (S, (ix, iy))
    return out


def stage_warm(model: str, axis: str, idx: int, args) -> None:
    folder = model_dir(args.out_root, model, args.stride)
    name = f'warm{args.warm_pass}_{axis}{idx:03d}'
    done_f, prog_f = folder / f'{name}.done', folder / f'{name}.progress'
    if done_f.exists() and not args.force:
        print(f'[skip] {model} line {axis}{idx:03d} (pass {args.warm_pass})', flush=True)
        return
    pts = line_points(model, axis, idx, args.stride)
    if args.line_len > 0:
        pts = pts[:args.line_len]
    # resume after a wall-time kill: "<direction index> <points done>"
    d0 = k0 = 0
    if prog_f.exists() and not args.force:
        try:
            d0, k0 = (int(s) for s in prog_f.read_text().split()[:2])
        except Exception:                                   # noqa: BLE001
            d0 = k0 = 0
        print(f'  resuming {model} {axis}{idx:03d}: direction {d0}, point {k0}', flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    t_line = time.perf_counter()
    for d_i, (direction, order) in enumerate((('f', pts), ('b', pts[::-1]))):
        if d_i < d0:
            continue
        start = min(k0, len(order)) if d_i == d0 else 0
        prev = stored_best(model, *order[start - 1], args) if start > 0 else {}
        for k in range(start, len(order)):
            ix, iy = order[k]
            t_pt = time.perf_counter()
            prev = warm_point(model, ix, iy, prev, f'{axis}{direction}', args)
            prog_f.write_text(f'{d_i} {k + 1}\n')
            print(f'  [warm {model} {axis}{idx:03d}{direction}] ({ix},{iy}): '
                  f'{time.perf_counter() - t_pt:.0f}s', flush=True)
    done_f.write_text(f'{time.perf_counter() - t_line:.0f}s\n')
    print(f'  line {model} {axis}{idx:03d} done ({time.perf_counter() - t_line:.0f}s)',
          flush=True)


# ---------------------------------------------------------------------------
#  Smoke test (tiny budgets; every code path of both stages; raises on failure)
# ---------------------------------------------------------------------------
def smoke(args) -> None:
    """Two neighbouring points (cold, d4 and d8) and the sweep through them
    (warm), with budgets of seconds.  Any exception ends the run with a
    non-zero exit code, so the driver can stop before the arrays."""
    args.de_popsize4, args.de_maxiter4, args.nm_maxfev4 = 2, 3, 200
    args.n_starts, args.n_kicks, args.bundle_iters, args.nm_maxfev = 2, 1, 3, 30
    args.n_random, args.bundle_iters_random = 1, 3
    args.nm_maxfev_warm4 = 100
    args.max_seconds8, args.max_seconds_warm = 600.0, 300.0
    args.d_exts = list(D_EXTS)
    args.line_len, args.force = 2, True
    model = args.models[0]
    for ix in (0, 1):
        stage_cold(model, ix, 0, args)
    stage_warm(model, 'x', 0, args)
    folder = model_dir(args.out_root, model, args.stride)
    for ix in (0, 1):
        for m in D_EXTS:
            v, S, _ = rcw.best_in(folder, ix, 0, m)
            if S is None or not np.isfinite(v):
                raise RuntimeError(f'smoke: no finite d{m} rate at ({ix},0)')
            print(f'smoke: ({ix},0) d{m} = {v:.5f}', flush=True)
    print('smoke: OK', flush=True)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def dry_run(args, items: list, kind: str) -> None:
    n = max(args.n_chunks, 1)
    sizes = [len(items[t::n]) for t in range(n)]
    print(f'[dry run] stage {args.stage}: {len(items)} {kind} over {n} tasks '
          f'({min(sizes)} to {max(sizes)} per task; stride {args.stride}; '
          f'models {", ".join(args.models)})')
    for model in args.models:
        p1, p2 = grid(model, args.stride)
        spec = MODELS[model]
        print(f'  {model}: {spec.p1_name} {p1[0]:g}..{p1[-1]:g} ({len(p1)} values, step '
              f'{p1[1] - p1[0]:g}) x {spec.p2_name} {p2[0]:g}..{p2[-1]:g} ({len(p2)} values, '
              f'step {p2[1] - p2[0]:g}) -> {model_dir(args.out_root, model, args.stride)}')
    for t in list(range(min(n, 3))) + ([n - 1] if n > 3 else []):
        print(f'  task {t}: ' + ', '.join(':'.join(str(c) for c in it) for it in items[t::n]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=('cold', 'warm'), default='cold')
    p.add_argument('--models', nargs='+', default=list(DEFAULT_MODELS))
    p.add_argument('--stride', type=int, default=2,
                   help='grid stride (2 = twice the step of the model grid)')
    p.add_argument('--d_exts', type=int, nargs='+', default=list(D_EXTS), choices=D_EXTS)
    p.add_argument('--out_root', default='results_rate_rydberg')
    p.add_argument('--task_id', type=int, default=0)
    p.add_argument('--n_chunks', type=int, default=1)
    p.add_argument('--point', default=None, help='cold: one point, model:ix:iy (coarse grid)')
    p.add_argument('--line', default=None, help='warm: one line, model:x|y:index')
    p.add_argument('--dry_run', action='store_true',
                   help='print the task -> points / lines mapping and exit')
    p.add_argument('--smoke', action='store_true',
                   help='two points and one sweep with tiny budgets; raises on failure')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--force', action='store_true')
    # cold stage, d4
    p.add_argument('--de_popsize4', type=int, default=24)
    p.add_argument('--de_maxiter4', type=int, default=300)
    p.add_argument('--nm_maxfev4', type=int, default=20000)
    # cold stage, d8 (and the polishes of the warm stage)
    p.add_argument('--n_starts', type=int, default=3, help='d8: deterministic seeds polished')
    p.add_argument('--n_kicks', type=int, default=2, help='complex kicks per real seed')
    p.add_argument('--kick0', type=float, default=0.05)
    p.add_argument('--bundle_iters', type=int, default=60)
    p.add_argument('--nm_maxfev', type=int, default=400)
    p.add_argument('--n_random', type=int, default=6, help='d8: random frames polished')
    p.add_argument('--bundle_iters_random', type=int, default=80)
    p.add_argument('--max_seconds8', type=float, default=3000.0,
                   help='d8 search budget per point (checked between polishes)')
    p.add_argument('--det_share', type=float, default=0.5,
                   help='share of the d8 budget the deterministic starts may use')
    # warm stage
    p.add_argument('--warm_pass', type=int, default=1)
    p.add_argument('--nm_maxfev_warm4', type=int, default=4000)
    p.add_argument('--max_seconds_warm', type=float, default=600.0,
                   help='budget per point, d_ext and sweep direction')
    p.add_argument('--min_gain', type=float, default=1e-6,
                   help='a warm start is stored only if the rate drops by more')
    p.add_argument('--line_len', type=int, default=0,
                   help='sweep only the first N points of a line (tests; 0 = all)')
    args = p.parse_args()
    for mdl in args.models:
        if mdl not in MODELS:
            sys.exit(f'unknown model {mdl!r}')
    if any(m not in D_EXTS for m in args.d_exts):
        sys.exit(f'd_exts must be among {D_EXTS}')
    args.d_exts = sorted(set(args.d_exts))

    if args.smoke:
        smoke(args)
        return
    cold = args.stage == 'cold'
    items = (point_list(args.models, args.stride) if cold
             else line_list(args.models, args.stride))
    if args.dry_run:
        dry_run(args, items, 'points' if cold else 'lines')
        return
    if cold and args.point:
        mdl, ix, iy = args.point.split(':')
        stage_cold(mdl, int(ix), int(iy), args)
        return
    if not cold and args.line:
        mdl, axis, idx = args.line.split(':')
        stage_warm(mdl, axis, int(idx), args)
        return
    if not (0 <= args.task_id < max(args.n_chunks, 1)):
        sys.exit(f'task_id must be in [0, {args.n_chunks})')
    mine = items[args.task_id::max(args.n_chunks, 1)]
    print(f'[rydberg {args.stage}] chunk {args.task_id}/{args.n_chunks}: {len(mine)} of '
          f'{len(items)} {"points" if cold else "lines"} ({", ".join(args.models)}; '
          f'stride {args.stride})', flush=True)
    for i, item in enumerate(mine, 1):
        t_it = time.perf_counter()
        try:
            if cold:
                stage_cold(*item, args)
            else:
                stage_warm(*item, args)
        except Exception as e:                              # noqa: BLE001
            print(f'  ERROR {item}: {type(e).__name__}: {e}', flush=True)
        print(f'  [{"point" if cold else "line"} {i}/{len(mine)}] {item}: '
              f'{time.perf_counter() - t_it:.0f}s', flush=True)


if __name__ == '__main__':
    main()

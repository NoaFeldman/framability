"""
Collect of scripts/model17_rate_worker.py (arXiv:1606.08863 dissipative Ising
model): panels of the framability rate on the (gamma/zJ, Delta/zJ) grid with
the mean-field FM/PM boundary g^2 = 16 d (1 - d) and the paper's tricritical
points overlaid, and the zero edge per Delta/zJ.

Per point and d_ext the best certified rate over every file (seed + refine
rounds) is taken; the d_ext panels are the running minimum over d_ext (a
padded frame is a frame of the larger size).  The complex panels also take
the real track (a Hermitian frame is a complex frame).

Outputs (in --out_root):
    model17_rate_panels.npz  g_vals, d_vals, floor, rate_pauli, rate_stab3,
                             rate_weights, complex_<m>, real_<m> (m = 4, 6, 8;
                             real_<m> nan if the real track did not run),
                             label_<m>, mf_g (mean-field boundary g(d))
    model17_rate_panels.png  Pauli | rescaled Pauli | complex d4 | d6 | d8
                             (+ Hermitian d8 if present), rate-0 contour and
                             mean-field boundary
and the zero edges printed: per d, the smallest g from which the rate stays
<= RATE_TOL, next to the mean-field g(d).

Driver queries (print and exit):
    --count                   "<points done> <points total>" (seed files)
    --last_round D_EXT        highest refine round on disk (0 if none)
    --round_gain D_EXT ROUND  "<largest drop> <new rate-0 points> <files>"
(with --frames choosing the track).

Usage:
    python scripts/model17_rate_collect.py
    python scripts/model17_rate_collect.py --frames real --count
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import (MODELS, model17_mean_field_g,        # noqa: E402
                                      MODEL17_TC_INF, MODEL17_TC_3D)
from model17_rate_worker import (D_EXTS, FRAMES, RATE_TOL, grid,           # noqa: E402
                                 point_list, track_dir)

SCALARS = ('floor', 'rate_pauli', 'rate_stab3', 'rate_weights')


# ---------------------------------------------------------------------------
#  Driver queries
# ---------------------------------------------------------------------------
def count_done(args) -> tuple[int, int]:
    folder = track_dir(args.out_root, args.frames)
    pts = point_list()
    return sum((folder / f'pt_{ix:03d}_{iy:03d}.npz').exists() for ix, iy in pts), len(pts)


def refine_files(args, m: int, r: int | None = None) -> list:
    tag = f'_refine_d{m}_r' + ('[0-9][0-9]' if r is None else f'{r:02d}')
    return [f for f in sorted(track_dir(args.out_root, args.frames).glob(f'pt_*{tag}.npz'))
            if '.tmp' not in f.name]


def last_round(args, m: int) -> int:
    return max((int(re.search(r'_r(\d\d)\.npz$', f.name).group(1))
                for f in refine_files(args, m)), default=0)


def round_gain(args, m: int, r: int) -> tuple[float, int, int]:
    mx, zeros, n = 0.0, 0, 0
    for f in refine_files(args, m, r):
        try:
            d = np.load(f, allow_pickle=True)
            new, prev = float(d[f'rate_{m}']), float(d[f'rate_{m}_prev'])
        except Exception:                                   # noqa: BLE001
            continue
        n += 1
        if np.isfinite(new) and np.isfinite(prev):
            mx = max(mx, prev - new)
            zeros += prev > RATE_TOL >= new
    return mx, zeros, n


# ---------------------------------------------------------------------------
#  Panels
# ---------------------------------------------------------------------------
def read_track(out_root, frames: str, shape: tuple) -> dict | None:
    """Best rate per point and d_ext over all files of one track, plus the
    seed files' scalars; None if the folder is missing."""
    folder = track_dir(out_root, frames)
    if not folder.is_dir():
        return None
    g = {k: np.full(shape, np.nan) for k in SCALARS}
    for m in D_EXTS:
        g[f'rate_{m}'] = np.full(shape, np.inf)
        g[f'label_{m}'] = np.full(shape, '', dtype=object)
    n = 0
    for f in folder.glob('pt_*.npz'):
        if '.tmp' in f.name:
            continue
        mt = re.match(r'pt_(\d{3})_(\d{3})', f.name)
        ix, iy = int(mt.group(1)), int(mt.group(2))
        if ix >= shape[0] or iy >= shape[1]:
            continue
        try:
            d = np.load(f, allow_pickle=True)
        except Exception:                                   # noqa: BLE001
            continue
        n += 1
        for k in SCALARS:
            if k in d.files:
                g[k][ix, iy] = float(d[k])
        for m in D_EXTS:
            if f'rate_{m}' in d.files:
                v = float(d[f'rate_{m}'])
                if np.isfinite(v) and v < g[f'rate_{m}'][ix, iy]:
                    g[f'rate_{m}'][ix, iy] = v
                    g[f'label_{m}'][ix, iy] = (str(d[f'label_{m}'])
                                               if f'label_{m}' in d.files else f.stem)
    print(f'{frames} track: {n} files in {folder}')
    for m in D_EXTS:
        g[f'rate_{m}'][~np.isfinite(g[f'rate_{m}'])] = np.nan
    return g


def envelope(g: dict) -> dict:
    """Running minimum over d_ext (nan where no frame of any size is known)."""
    out, run = {}, None
    for m in D_EXTS:
        v = g[f'rate_{m}']
        run = v.copy() if run is None else np.fmin(run, v)
        out[m] = run.copy()
    return out


def zero_edges(rate: np.ndarray, g_vals, tol: float = RATE_TOL) -> np.ndarray:
    """Per column (Delta/zJ value): the smallest g from which the rate stays
    <= tol up to the grid edge (nan if the last point is not zero)."""
    edges = np.full(rate.shape[1], np.nan)
    for iy in range(rate.shape[1]):
        z = rate[:, iy] <= tol
        if not z[-1]:
            continue
        ix = len(z) - 1
        while ix > 0 and z[ix - 1]:
            ix -= 1
        edges[iy] = g_vals[ix]
    return edges


def plot(out: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    spec = MODELS['model17']
    gv, dv = out['g_vals'], out['d_vals']
    panels = [('Pauli', out['rate_pauli']), ('rescaled Pauli', out['rate_weights'])]
    panels += [(f'complex d{m}', out[f'complex_{m}']) for m in D_EXTS]
    if np.isfinite(out['real_8']).any():
        panels.append(('Hermitian d8', out['real_8']))
    vmax = np.nanmax([np.nanmax(p) for _, p in panels if np.isfinite(p).any()])
    fig, axs = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.0),
                            sharey=True, constrained_layout=True)
    dd = np.linspace(0, 1, 400)
    for ax, (name, P) in zip(axs, panels):
        im = ax.pcolormesh(dv, gv, P, shading='nearest', vmin=0, vmax=vmax, cmap='viridis')
        if np.nanmin(P) <= RATE_TOL < np.nanmax(P):
            ax.contour(dv, gv, np.nan_to_num(P, nan=vmax), levels=[1e-3],
                       colors='w', linewidths=1.2)
        ax.plot(dd, model17_mean_field_g(dd), 'r-', lw=1.4, label='mean field')
        ax.plot(*MODEL17_TC_INF, 'r*', ms=10, label=r'TC ($d=\infty$)')
        ax.plot(*MODEL17_TC_3D, 'rs', ms=6, label='TC (3D, RG)')
        ax.set_title(name)
        ax.set_xlabel(spec.p2_label)
        ax.set_xlim(dv[0], dv[-1])
        ax.set_ylim(gv[0], gv[-1])
    axs[0].set_ylabel(spec.p1_label)
    axs[0].legend(loc='upper right', fontsize=7)
    fig.colorbar(im, ax=axs, label=r'rate $\mu^*$', shrink=0.9)
    fig.suptitle('model17 (arXiv:1606.08863): white = rate-0 edge, red = mean-field FM/PM')
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--out_root', default='results_rate_model17')
    p.add_argument('--frames', choices=FRAMES, default='complex',
                   help='track of the driver queries')
    p.add_argument('--count', action='store_true')
    p.add_argument('--last_round', type=int, metavar='D_EXT')
    p.add_argument('--round_gain', type=int, nargs=2, metavar=('D_EXT', 'ROUND'))
    args = p.parse_args()
    if args.count:
        print(*count_done(args))
        return
    if args.last_round is not None:
        print(last_round(args, args.last_round))
        return
    if args.round_gain:
        print(*round_gain(args, *args.round_gain))
        return

    gv, dv = grid()
    shape = (len(gv), len(dv))
    cplx = read_track(args.out_root, 'complex', shape)
    real = read_track(args.out_root, 'real', shape)
    if cplx is None and real is None:
        sys.exit(f'no model17 results under {args.out_root}')
    base = cplx if cplx is not None else real
    out = {'g_vals': gv, 'd_vals': dv, 'mf_g': model17_mean_field_g(dv),
           'tc_inf': np.array(MODEL17_TC_INF), 'tc_3d': np.array(MODEL17_TC_3D)}
    for k in SCALARS:
        out[k] = base[k]
    env_r = envelope(real) if real is not None else {m: np.full(shape, np.nan) for m in D_EXTS}
    env_c = envelope(cplx) if cplx is not None else {m: np.full(shape, np.nan) for m in D_EXTS}
    for m in D_EXTS:
        out[f'real_{m}'] = env_r[m]
        out[f'complex_{m}'] = np.fmin(env_c[m], env_r[m])    # a real frame is complex
        out[f'label_{m}'] = base[f'label_{m}']
    n_miss = int(np.isnan(out['complex_8']).sum())
    np.savez(Path(args.out_root) / 'model17_rate_panels.npz', **out)
    plot(out, Path(args.out_root) / 'model17_rate_panels.png')
    print(f'wrote {args.out_root}/model17_rate_panels.{{npz,png}} '
          f'({n_miss} of {gv.size * dv.size} points without a d8 value)')

    print('\nzero edges (smallest gamma/zJ from which the rate stays 0; nan = none on the grid)')
    cols = [('rescaled Pauli', out['rate_weights'])]
    cols += [(f'cplx d{m}', out[f'complex_{m}']) for m in D_EXTS]
    if real is not None:
        cols.append(('herm d8', out['real_8']))
    edges = [(name, zero_edges(P, gv)) for name, P in cols]
    print(f'{"Delta/zJ":>9} {"MF g":>7} ' + ' '.join(f'{n:>14}' for n, _ in edges))
    for iy, d in enumerate(dv):
        print(f'{d:9.2f} {out["mf_g"][iy]:7.3f} '
              + ' '.join(f'{e[iy]:14.2f}' for _, e in edges))
    print(f'\nPauli: min {np.nanmin(out["rate_pauli"]):.4f} '
          '(>= 2J everywhere: its Z(x)I column pays the Ising flip to Y(x)X at any gamma)')


if __name__ == '__main__':
    main()

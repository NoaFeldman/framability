"""
Collect of scripts/rydberg_rate_worker.py (Rydberg chain with Z dephasing,
models ryd_V3 / ryd_V10): panels of the framability rate on the (Delta,
gamma_phi) grid and of its GRADIENT, to spot sharp changes of the rate.

Per point and d_ext the best certified rate over every file (cold + warm) is
taken; the d8 panel is the running minimum over d_ext (a padded frame is a
frame of the larger size).

Derivatives (finite differences on the grid; x = Delta, y = gamma_phi):
    grad_x, grad_y   central differences (one-sided at the edges)
    grad_abs         |grad| = sqrt(grad_x^2 + grad_y^2)
    kink             the JUMP OF THE SLOPE across a point,
                         J_x = [mu(x+h) - mu(x)]/h - [mu(x) - mu(x-h)]/h
                     (the same for y), kink = sqrt(J_x^2 + J_y^2).  The rate is
                     continuous, so a sharp change is a kink: there the slope
                     jump stays finite as the grid is refined, while on a
                     smooth stretch it is h mu'' and goes to zero.  This is
                     the panel to read; grad_abs is dominated by the smooth
                     slope along gamma_phi.

Outputs (in --out_root, per model, tag = <model>_s<stride>):
    <tag>_rate_panels.npz  delta_vals, gamma_phi_vals, V, floor, rate_pauli,
                           rate_stab3, rate_weights, rate_<m>, cold_<m> (cold
                           stage only), label_<m>, and for every frame F in
                           (pauli, weights, stab3, d4, d8): grad_x_F,
                           grad_y_F, grad_abs_F, kink_F
    <tag>_rate_panels.png  row 1 rate, row 2 |grad|
    <tag>_rate_kinks.png   d mu/d Delta, d mu/d gamma_phi, slope jump
and printed: the range of every panel, what the warm stage gained, and the
points with the largest slope jump per frame.

Driver queries (print and exit):
    --count              "<points with every d_ext> <points total>" (cold)
    --warm_count PASS    "<lines done> <lines total>"

Usage:
    python scripts/rydberg_rate_collect.py
    python scripts/rydberg_rate_collect.py --count
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import MODELS, MODEL_RYDC_V, MODEL_RYDC_Z    # noqa: E402
from rydberg_rate_worker import (D_EXTS, DEFAULT_MODELS, grid, model_dir,  # noqa: E402
                                 point_list, line_list, cold_done)

SCALARS = ('floor', 'rate_pauli', 'rate_stab3', 'rate_weights')
# (key in the npz, panel title, array key)
FRAME_PANELS = (('pauli', 'Pauli', 'rate_pauli'),
                ('weights', 'rescaled Pauli', 'rate_weights'),
                ('stab3', 'stabilizer-3', 'rate_stab3'),
                ('d4', r'optimised $d_{\rm ext}=4$', 'rate_4'),
                ('d8', r'optimised $d_{\rm ext}=8$', 'rate_8'))


# ---------------------------------------------------------------------------
#  Driver queries
# ---------------------------------------------------------------------------
def count_cold(args) -> tuple[int, int]:
    pts = point_list(args.models, args.stride)
    done = sum(cold_done(model_dir(args.out_root, mdl, args.stride)
                         / f'pt_{ix:03d}_{iy:03d}.npz') for mdl, ix, iy in pts)
    return done, len(pts)


def count_warm(args, warm_pass: int) -> tuple[int, int]:
    lines = line_list(args.models, args.stride)
    done = sum((model_dir(args.out_root, mdl, args.stride)
                / f'warm{warm_pass}_{axis}{idx:03d}.done').exists()
               for mdl, axis, idx in lines)
    return done, len(lines)


# ---------------------------------------------------------------------------
#  Reading
# ---------------------------------------------------------------------------
def read_model(out_root, model: str, stride: int) -> dict | None:
    """Best rate per point and d_ext over all files, the cold-stage value,
    and the cold files' scalars; None if the folder is missing."""
    folder = model_dir(out_root, model, stride)
    if not folder.is_dir():
        return None
    p1, p2 = grid(model, stride)
    shape = (len(p1), len(p2))
    g = {k: np.full(shape, np.nan) for k in SCALARS}
    for m in D_EXTS:
        g[f'rate_{m}'] = np.full(shape, np.inf)
        g[f'cold_{m}'] = np.full(shape, np.nan)
        g[f'label_{m}'] = np.full(shape, '', dtype=object)
    n = 0
    for f in sorted(folder.glob('pt_*.npz')):
        if '.tmp' in f.name:
            continue
        mt = re.match(r'pt_(\d{3})_(\d{3})(.*)\.npz$', f.name)
        if not mt:
            continue
        ix, iy, cold = int(mt.group(1)), int(mt.group(2)), mt.group(3) == ''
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
            if f'rate_{m}' not in d.files:
                continue
            v = float(d[f'rate_{m}'])
            if not np.isfinite(v):
                continue
            if cold:
                g[f'cold_{m}'][ix, iy] = v
            if v < g[f'rate_{m}'][ix, iy]:
                g[f'rate_{m}'][ix, iy] = v
                g[f'label_{m}'][ix, iy] = (str(d[f'label_{m}'])
                                           if f'label_{m}' in d.files else f.stem)
    print(f'{model}: {n} files in {folder}')
    for m in D_EXTS:
        g[f'rate_{m}'][~np.isfinite(g[f'rate_{m}'])] = np.nan
    # running minimum over d_ext (nan where no frame of any size is known)
    run = run_cold = None
    for m in D_EXTS:
        run = g[f'rate_{m}'].copy() if run is None else np.fmin(run, g[f'rate_{m}'])
        run_cold = (g[f'cold_{m}'].copy() if run_cold is None
                    else np.fmin(run_cold, g[f'cold_{m}']))
        g[f'rate_{m}'], g[f'cold_{m}'] = run.copy(), run_cold.copy()
    g['p1'], g['p2'] = p1, p2
    return g


# ---------------------------------------------------------------------------
#  Derivatives
# ---------------------------------------------------------------------------
def slope_jump(P: np.ndarray, x: np.ndarray, axis: int) -> np.ndarray:
    """Right slope minus left slope at every interior point of `axis` (nan
    at the two ends and wherever a neighbour is missing)."""
    P = np.moveaxis(np.asarray(P, float), axis, 0)
    out = np.full(P.shape, np.nan)
    if P.shape[0] >= 3:
        h = np.diff(np.asarray(x, float)).reshape((-1,) + (1,) * (P.ndim - 1))
        s = np.diff(P, axis=0) / h                 # slope on every interval
        out[1:-1] = s[1:] - s[:-1]
    return np.moveaxis(out, 0, axis)


def derivatives(P: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    """grad_x, grad_y, grad_abs, kink of one panel P[ix, iy]."""
    P = np.asarray(P, float)
    gx = np.gradient(P, p1, axis=0) if len(p1) > 1 else np.full(P.shape, np.nan)
    gy = np.gradient(P, p2, axis=1) if len(p2) > 1 else np.full(P.shape, np.nan)
    jx, jy = slope_jump(P, p1, 0), slope_jump(P, p2, 1)
    # on an edge only one direction has a slope jump: use the one there is
    have = np.isfinite(jx) | np.isfinite(jy)
    kink = np.where(have, np.hypot(np.nan_to_num(jx), np.nan_to_num(jy)), np.nan)
    return {'grad_x': gx, 'grad_y': gy, 'grad_abs': np.hypot(gx, gy), 'kink': kink,
            'jump_x': jx, 'jump_y': jy}


# ---------------------------------------------------------------------------
#  Figures
# ---------------------------------------------------------------------------
def _panel(fig, ax, p1, p2, P, *, cmap, sym=False, vmin=None):
    """One pcolormesh with its own colour bar.  P[ix, iy]: x = p1, y = p2."""
    if not np.isfinite(P).any():
        ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes)
        return
    lo, hi = float(np.nanmin(P)), float(np.nanmax(P))
    if sym:
        hi = max(abs(lo), abs(hi), 1e-12)
        lo = -hi
    elif vmin is not None:
        lo = vmin
    if hi - lo < 1e-9 * max(1.0, abs(lo)):          # constant panel
        hi = lo + 1e-6 * max(1.0, abs(lo))
    im = ax.pcolormesh(p1, p2, P.T, shading='nearest', cmap=cmap, vmin=lo, vmax=hi)
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cb.formatter.set_useOffset(False)
    cb.update_ticks()


def _figure(model: str, g: dict, der: dict, rows: list, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    spec = MODELS[model]
    p1, p2 = g['p1'], g['p2']
    v_sym = MODEL_RYDC_V.get(model, np.nan) * MODEL_RYDC_Z / 2.0   # Delta = z V / 2
    n_c = len(FRAME_PANELS)
    fig, axs = plt.subplots(len(rows), n_c, figsize=(3.6 * n_c, 2.9 * len(rows)),
                            sharex=True, sharey=True, squeeze=False,
                            constrained_layout=True)
    for r, (row_label, pick, cmap, sym, vmin) in enumerate(rows):
        for c, (key, name, arr) in enumerate(FRAME_PANELS):
            ax = axs[r, c]
            _panel(fig, ax, p1, p2, pick(key, arr), cmap=cmap, sym=sym, vmin=vmin)
            if np.isfinite(v_sym) and p1[0] < v_sym < p1[-1]:
                ax.axvline(v_sym, color='k', ls='--', lw=0.8)
            if r == 0:
                ax.set_title(name, fontsize=10)
            if r == len(rows) - 1:
                ax.set_xlabel(spec.p1_label)
            if c == 0:
                ax.set_ylabel(f'{row_label}\n{spec.p2_label}')
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot(model: str, g: dict, der: dict, tag: str, out_root: Path) -> None:
    V = MODEL_RYDC_V.get(model, np.nan)
    head = (f'Rydberg chain, V = {V:g} $\\Omega$, Z dephasing, no decay '
            f'(dashed: $\\Delta = V$, zero longitudinal field)')
    rate = lambda key, arr: g[arr]                              # noqa: E731
    pick = lambda what: (lambda key, arr: der[key][what])       # noqa: E731
    _figure(model, g, der,
            [(r'rate $\mu$', rate, 'viridis', False, None),
             (r'$|\nabla\mu|$', pick('grad_abs'), 'magma', False, 0.0)],
            out_root / f'{tag}_rate_panels.png', head)
    _figure(model, g, der,
            [(r'$\partial\mu/\partial\Delta$', pick('grad_x'), 'RdBu_r', True, None),
             (r'$\partial\mu/\partial\gamma_\phi$', pick('grad_y'), 'RdBu_r', True, None),
             ('slope jump', pick('kink'), 'magma', False, 0.0)],
            out_root / f'{tag}_rate_kinks.png',
            head + '; bottom row: jump of the slope across each point (a kink line shows as a ridge)')


# ---------------------------------------------------------------------------
#  Report
# ---------------------------------------------------------------------------
def _max(P) -> float:
    P = np.asarray(P, float)
    return float(np.nanmax(P)) if np.isfinite(P).any() else float('nan')


def report(model: str, g: dict, der: dict, n_top: int) -> None:
    p1, p2 = g['p1'], g['p2']
    print(f'\n{model}: ranges')
    for key, name, arr in FRAME_PANELS:
        P = g[arr]
        if np.isfinite(P).any():
            print(f'  {key:8s} rate {np.nanmin(P):8.4f} .. {np.nanmax(P):8.4f}   '
                  f'|grad| max {_max(der[key]["grad_abs"]):7.3f}   '
                  f'slope jump max {_max(der[key]["kink"]):7.3f}   '
                  f'({int(np.isnan(P).sum())} points missing)')
        else:
            print(f'  {key:8s} no data')
    if np.isfinite(g['floor']).any():
        print(f'  floor    {np.nanmin(g["floor"]):8.4f} .. {np.nanmax(g["floor"]):8.4f}')
    for m in D_EXTS:
        drop = g[f'cold_{m}'] - g[f'rate_{m}']
        ok = np.isfinite(drop)
        if ok.any():
            print(f'  warm stage, d{m}: {int((drop[ok] > 1e-6).sum())} points lowered, '
                  f'largest drop {drop[ok].max():.4f}, mean drop {drop[ok].mean():.4f}')
    print(f'{model}: largest slope jumps (Delta, gamma_phi: jump; along Delta, along gamma_phi)')
    for key, name, arr in FRAME_PANELS:
        K = der[key]['kink']
        if not np.isfinite(K).any():
            continue
        order = np.argsort(np.where(np.isfinite(K), K, -np.inf), axis=None)[::-1][:n_top]
        items = []
        for flat in order:
            ix, iy = np.unravel_index(flat, K.shape)
            if not np.isfinite(K[ix, iy]):
                break
            items.append(f'({p1[ix]:g}, {p2[iy]:g}): {K[ix, iy]:.3f} '
                         f'[{der[key]["jump_x"][ix, iy]:+.3f}, {der[key]["jump_y"][ix, iy]:+.3f}]')
        print(f'  {key:8s} ' + ';  '.join(items))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--out_root', default='results_rate_rydberg')
    p.add_argument('--models', nargs='+', default=list(DEFAULT_MODELS))
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--n_top', type=int, default=5, help='slope jumps printed per frame')
    p.add_argument('--count', action='store_true')
    p.add_argument('--warm_count', type=int, metavar='PASS')
    args = p.parse_args()
    if args.count:
        print(*count_cold(args))
        return
    if args.warm_count is not None:
        print(*count_warm(args, args.warm_count))
        return

    found = False
    for model in args.models:
        g = read_model(args.out_root, model, args.stride)
        if g is None:
            print(f'{model}: no folder {model_dir(args.out_root, model, args.stride)}')
            continue
        found = True
        der = {key: derivatives(g[arr], g['p1'], g['p2']) for key, _, arr in FRAME_PANELS}
        spec = MODELS[model]
        tag = f'{model}_s{args.stride}'
        out = {f'{spec.p1_name}_vals': g['p1'], f'{spec.p2_name}_vals': g['p2'],
               'V': MODEL_RYDC_V.get(model, np.nan), 'stride': args.stride}
        for k in SCALARS:
            out[k] = g[k]
        for m in D_EXTS:
            out[f'rate_{m}'], out[f'cold_{m}'] = g[f'rate_{m}'], g[f'cold_{m}']
            out[f'label_{m}'] = g[f'label_{m}']
        for key, _, _ in FRAME_PANELS:
            for what in ('grad_x', 'grad_y', 'grad_abs', 'kink'):
                out[f'{what}_{key}'] = der[key][what]
        root = Path(args.out_root)
        np.savez(root / f'{tag}_rate_panels.npz', **out)
        plot(model, g, der, tag, root)
        print(f'wrote {root}/{tag}_rate_panels.{{npz,png}} and {tag}_rate_kinks.png')
        report(model, g, der, args.n_top)
    if not found:
        sys.exit(f'no Rydberg results under {args.out_root}')


if __name__ == '__main__':
    main()

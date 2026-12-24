"""
Collect of the dissipative XYZ rate scan (models xyz_g025, xyz_g1 of
trotter_lindbladian_scan: H = sum (Jx XX + Jy YY + Jz ZZ), decay gamma, Jz = 1,
g = gamma/z fixed per model, any lattice).  The points are computed by
scripts/rydberg_rate_worker.py (model-generic: --models xyz_g025 xyz_g1
--out_root results_rate_xyz); this file only reads them.

Per point and d_ext the best certified rate over every file (cold + warm) is
taken, with the running minimum over d_ext (as in rydberg_rate_collect).

Mirror symmetry Jx <-> Jy (exact; the grid is the same on both axes):
    asym_<m>    mu(Jx, Jy) - mu(Jy, Jx): the optimiser noise (0 for an exact
                optimum), printed as mean / max
    rate_<m>    is SYMMETRISED: min over the mirror pair.  The mirrored frame
                R S (R = the pi/2 rotation about z in the Pauli basis) reaches
                the mirrored rate, so the min is still a certified bound.
The raw (unsymmetrised) maps are stored as raw_<m>.

Derivatives (rydberg_rate_collect.derivatives on the symmetrised maps):
grad_x, grad_y, |grad| and the slope jump (right slope minus left slope; a
kink line shows as a ridge).  Overlays on every panel:
    solid   mean-field FM/PM boundary (Jx - 1)(1 - Jy) = (g/4)^2 (FM inside
            the two corners Jx > 1 > Jy and its mirror)
    dotted  the U(1) lines Jx = Jz, Jy = Jz and the diagonal Jx = Jy
A kink line counts only if it is also there at d12, does not move with the
finite-clock cost, and is not a kink of the Pauli frame (fixed-frame kinks are
in the first column).

Outputs (in --out_root, per model, tag = <model>_s<stride>):
    <tag>_rate_panels.npz  jx_vals, jy_vals, g, floor, rate_pauli, rate_stab3,
                           rate_weights, rate_<m>, raw_<m>, cold_<m>, asym_<m>,
                           label_<m>, and grad_x_F, grad_y_F, grad_abs_F,
                           kink_F for F in (pauli, weights, stab3, d4, d8)
    <tag>_rate_panels.png  row 1 rate, row 2 |grad|
    <tag>_rate_kinks.png   d mu/d Jx, d mu/d Jy, slope jump
and printed: ranges, the warm-stage gain, the mirror noise, the largest slope
jumps per frame, and the slope jump on the MF line vs off it.

Driver queries (print and exit):  --count, --warm_count PASS (as rydberg_rate_collect)

Usage:
    python scripts/xyz_rate_collect.py
    python scripts/xyz_rate_collect.py --out_root results_rate_xyz/_smoke_<tag>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import (MODELS, MODEL_XYZ_G, MODEL_XYZ_JZ,  # noqa: E402
                                      xyz_mean_field_jy)
from rydberg_rate_worker import D_EXTS, model_dir                          # noqa: E402
from rydberg_rate_collect import (SCALARS, FRAME_PANELS, read_model,       # noqa: E402
                                  derivatives, count_cold, count_warm, _panel, _max)

DEFAULT_MODELS = tuple(MODEL_XYZ_G)            # ('xyz_g025', 'xyz_g1')


# ---------------------------------------------------------------------------
#  Mirror symmetry
# ---------------------------------------------------------------------------
def symmetrise(g: dict) -> dict:
    """min over the mirror pair (Jx, Jy) <-> (Jy, Jx) for every optimised map;
    the raw maps and the asymmetry are kept."""
    if not (len(g['p1']) == len(g['p2']) and np.allclose(g['p1'], g['p2'])):
        raise ValueError('the mirror needs the same grid on both axes')
    for m in D_EXTS:
        P = g[f'rate_{m}']
        g[f'raw_{m}'] = P.copy()
        g[f'asym_{m}'] = P - P.T
        sym = np.fmin(P, P.T)
        lab = g[f'label_{m}']
        g[f'label_{m}'] = np.where(P.T < P, np.char.add('mirror ', lab.T.astype(str)),
                                   lab.astype(str)).astype(object)
        g[f'rate_{m}'] = sym
    return g


def mf_distance(p1, p2, gval: float) -> np.ndarray:
    """|(Jx - 1)(1 - Jy) - (g/4)^2| / |grad of it|: the distance of each grid
    point from the MF line (first order), for the on/off-line comparison."""
    X, Y = np.meshgrid(p1, p2, indexing='ij')
    f = (X - MODEL_XYZ_JZ) * (MODEL_XYZ_JZ - Y) - (gval / 4.0) ** 2
    grad = np.hypot(MODEL_XYZ_JZ - Y, X - MODEL_XYZ_JZ)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.abs(f) / np.where(grad > 1e-12, grad, np.nan)


# ---------------------------------------------------------------------------
#  Figures
# ---------------------------------------------------------------------------
def _overlay(ax, p1, gval: float) -> None:
    x = np.linspace(p1[0], p1[-1], 801)
    for branch in (x < MODEL_XYZ_JZ, x > MODEL_XYZ_JZ):
        xb = x[branch]
        yb = xyz_mean_field_jy(xb, gval)
        ok = (yb >= p1[0]) & (yb <= p1[-1])
        ax.plot(xb[ok], yb[ok], color='w', lw=1.6)
        ax.plot(xb[ok], yb[ok], color='k', lw=0.8)
    ax.axvline(MODEL_XYZ_JZ, color='k', ls=':', lw=0.7)
    ax.axhline(MODEL_XYZ_JZ, color='k', ls=':', lw=0.7)
    ax.plot([p1[0], p1[-1]], [p1[0], p1[-1]], color='k', ls=':', lw=0.7)


def _figure(model: str, g: dict, der: dict, rows: list, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    spec = MODELS[model]
    gval = MODEL_XYZ_G[model]
    p1, p2 = g['p1'], g['p2']
    n_c = len(FRAME_PANELS)
    fig, axs = plt.subplots(len(rows), n_c, figsize=(3.6 * n_c, 3.2 * len(rows)),
                            sharex=True, sharey=True, squeeze=False,
                            constrained_layout=True)
    for r, (row_label, pick, cmap, sym, vmin) in enumerate(rows):
        for c, (key, name, arr) in enumerate(FRAME_PANELS):
            ax = axs[r, c]
            _panel(fig, ax, p1, p2, pick(key, arr), cmap=cmap, sym=sym, vmin=vmin)
            _overlay(ax, p1, gval)
            ax.set_aspect('equal')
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
    gval = MODEL_XYZ_G[model]
    head = (f'dissipative XYZ, $J_z$ = 1, $\\gamma/z$ = {gval:g} (any lattice); '
            f'solid: mean-field FM boundary, dotted: $J_x$ = $J_z$, $J_y$ = $J_z$, $J_x$ = $J_y$')
    rate = lambda key, arr: g[arr]                              # noqa: E731
    pick = lambda what: (lambda key, arr: der[key][what])       # noqa: E731
    _figure(model, g, der,
            [(r'rate $\mu$', rate, 'viridis', False, None),
             (r'$|\nabla\mu|$', pick('grad_abs'), 'magma', False, 0.0)],
            out_root / f'{tag}_rate_panels.png', head)
    _figure(model, g, der,
            [(r'$\partial\mu/\partial J_x$', pick('grad_x'), 'RdBu_r', True, None),
             (r'$\partial\mu/\partial J_y$', pick('grad_y'), 'RdBu_r', True, None),
             ('slope jump', pick('kink'), 'magma', False, 0.0)],
            out_root / f'{tag}_rate_kinks.png',
            head + '\nbottom row: jump of the slope across each point (a kink line shows as a ridge)')


# ---------------------------------------------------------------------------
#  Report
# ---------------------------------------------------------------------------
def report(model: str, g: dict, der: dict, n_top: int) -> None:
    p1, p2 = g['p1'], g['p2']
    gval = MODEL_XYZ_G[model]
    print(f'\n{model} (g = gamma/z = {gval:g}): ranges')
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
        drop = g[f'cold_{m}'] - g[f'raw_{m}']
        ok = np.isfinite(drop)
        if ok.any():
            print(f'  warm stage, d{m}: {int((drop[ok] > 1e-6).sum())} points lowered, '
                  f'largest drop {drop[ok].max():.4f}, mean drop {drop[ok].mean():.4f}')
        a = np.abs(g[f'asym_{m}'])
        if np.isfinite(a).any():
            print(f'  mirror noise, d{m}: mean |mu(Jx,Jy) - mu(Jy,Jx)| {np.nanmean(a):.4f}, '
                  f'max {np.nanmax(a):.4f}')
    for key in ('rate_pauli', 'rate_weights', 'rate_stab3'):
        a = np.abs(g[key] - g[key].T)
        if np.isfinite(a).any() and np.nanmax(a) > 1e-6:
            print(f'  WARNING: fixed frame {key} breaks the mirror by {np.nanmax(a):.2e}')
    # slope jump near the MF line (within half a grid step) vs elsewhere
    h = float(p1[1] - p1[0]) if len(p1) > 1 else 1.0
    dist = mf_distance(p1, p2, gval)
    near = np.isfinite(dist) & (dist <= 0.5 * h)
    print(f'{model}: slope jump on the MF line ({int(near.sum())} points within h/2) vs off it')
    for key, _, _ in FRAME_PANELS:
        K = der[key]['kink']
        on, off = K[near & np.isfinite(K)], K[~near & np.isfinite(K)]
        if on.size and off.size:
            print(f'  {key:8s} median on {np.median(on):.4f}, off {np.median(off):.4f}; '
                  f'90th pct on {np.percentile(on, 90):.4f}, off {np.percentile(off, 90):.4f}')
    print(f'{model}: largest slope jumps (Jx, Jy: jump; along Jx, along Jy)')
    for key, _, _ in FRAME_PANELS:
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
    p.add_argument('--out_root', default='results_rate_xyz')
    p.add_argument('--models', nargs='+', default=list(DEFAULT_MODELS))
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--n_top', type=int, default=6, help='slope jumps printed per frame')
    p.add_argument('--count', action='store_true')
    p.add_argument('--warm_count', type=int, metavar='PASS')
    args = p.parse_args()
    for mdl in args.models:
        if mdl not in MODEL_XYZ_G:
            sys.exit(f'{mdl!r} is not an XYZ model ({", ".join(MODEL_XYZ_G)})')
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
        g = symmetrise(g)
        der = {key: derivatives(g[arr], g['p1'], g['p2']) for key, _, arr in FRAME_PANELS}
        tag = f'{model}_s{args.stride}'
        out = {'jx_vals': g['p1'], 'jy_vals': g['p2'], 'g': MODEL_XYZ_G[model],
               'jz': MODEL_XYZ_JZ, 'stride': args.stride}
        for k in SCALARS:
            out[k] = g[k]
        for m in D_EXTS:
            for k in ('rate', 'raw', 'cold', 'asym', 'label'):
                out[f'{k}_{m}'] = g[f'{k}_{m}']
        for key, _, _ in FRAME_PANELS:
            for what in ('grad_x', 'grad_y', 'grad_abs', 'kink'):
                out[f'{what}_{key}'] = der[key][what]
        root = Path(args.out_root)
        np.savez(root / f'{tag}_rate_panels.npz', **out)
        plot(model, g, der, tag, root)
        print(f'wrote {root}/{tag}_rate_panels.{{npz,png}} and {tag}_rate_kinks.png')
        report(model, g, der, args.n_top)
    if not found:
        sys.exit(f'no XYZ results under {args.out_root}')


if __name__ == '__main__':
    main()

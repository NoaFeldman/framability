"""
Collect of scripts/rydberg_trace_worker.py: the rate of the Rydberg chain
(V = 3) along the fine rows, at d_ext 8 and 12, and the positions of the
EDGE of the flat window (near Delta = 0, mirror 2V) and of the WEDGE (the
dip at Delta = V) on every row.

Positions come from a continuous piecewise-linear fit with one breakpoint b
(hinge fit: mu = a + s Delta + t max(0, Delta - b), b scanned in steps of
--b_step inside a window): the edge in --edge_window, the outer edge of the
wedge in --wedge_window.  t is the change of slope at b; a fitted line is
called a line only if |t| > --t_min.  The rms residual of the fit is printed
next to it (a rough noise level).

Outputs (in --out_root):
    rydberg_trace_V<V>.npz   deltas, gammas, rate_8, rate_12 [row, Delta],
                             edge_b_<m>, edge_t_<m>, edge_rms_<m>,
                             wedge_b_<m>, wedge_t_<m>, wedge_rms_<m> [row]
    rydberg_trace_V<V>_rows.png   per row: rate (mirrored to Delta in
                             [V, 2V + 1] for display) and d mu / d Delta
    rydberg_trace_V<V>_lines.png  the fitted lines in the (Delta, gamma_phi)
                             plane at d8 and d12, mirrored
and the table of fitted positions in the log.

Driver queries (print and exit):
    --count               "<points with every seed file> <points>"
    --last_round D_EXT    highest refine round on disk (0 if none)
    --round_gain D_EXT R  "<largest drop> <files>" of round R
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import MODEL_RYDC_Z                           # noqa: E402
import rate_complex_worker as rcw                                          # noqa: E402
import rydberg_trace_worker as tw                                          # noqa: E402

COLORS = {8: 'C1', 12: 'C3'}


# ---------------------------------------------------------------------------
#  Queries
# ---------------------------------------------------------------------------
def count(args) -> tuple[int, int]:
    pts = tw.point_list(args)
    fold = tw.folder(args)
    done = sum(all((fold / f'pt_{i:03d}_{r:03d}_seed_d{m}.npz').exists() for m in args.d_exts)
               for i, r in pts)
    return done, len(pts)


def ref_files(args, m: int, rd: int | None = None) -> list:
    tag = f'_ref_d{m}_r' + ('[0-9][0-9]' if rd is None else f'{rd:02d}')
    return [f for f in sorted(tw.folder(args).glob(f'pt_*{tag}.npz')) if '.tmp' not in f.name]


def last_round(args, m: int) -> int:
    return max((int(re.search(r'_r(\d\d)\.npz$', f.name).group(1)) for f in ref_files(args, m)),
               default=0)


def round_gain(args, m: int, rd: int) -> tuple[float, int]:
    mx, n = 0.0, 0
    for f in ref_files(args, m, rd):
        try:
            d = np.load(f, allow_pickle=True)
            mx = max(mx, float(d[f'rate_{m}_prev']) - float(d[f'rate_{m}']))
            n += 1
        except Exception:                                   # noqa: BLE001
            continue
    return mx, n


# ---------------------------------------------------------------------------
#  Fits
# ---------------------------------------------------------------------------
def hinge_fit(x, y, window, b_step: float):
    """Best continuous one-break fit inside the window: (b, t, rms); nans if
    fewer than 4 finite points."""
    sel = (x >= window[0] - 1e-9) & (x <= window[1] + 1e-9) & np.isfinite(y)
    x, y = x[sel], y[sel]
    if len(x) < 4:
        return np.nan, np.nan, np.nan
    best = (np.inf, np.nan, np.nan)
    for b in np.arange(x[1], x[-2] + 1e-9, b_step):
        X = np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - b)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = float(np.sum((X @ coef - y) ** 2))
        if res < best[0]:
            best = (res, float(b), float(coef[2]))
    return best[1], best[2], float(np.sqrt(best[0] / len(x)))


def read(args):
    deltas, gammas = tw.fine_grid(args)
    fold = tw.folder(args)
    R = {m: np.full((len(gammas), len(deltas)), np.nan) for m in tw.D_EXTS}
    for i, r in tw.point_list(args):
        run = np.inf
        for m in tw.D_EXTS:               # running minimum: a larger frame contains a smaller one
            run = min(run, rcw.best_in(fold, i, r, m)[0])
            R[m][r, i] = run if np.isfinite(run) else np.nan
    return deltas, gammas, R


def mirrored(deltas, y, V: float):
    """Values on Delta in [d_min, 2V - d_min] from the half row (exact symmetry)."""
    x = np.concatenate([deltas, MODEL_RYDC_Z * V - deltas[::-1][1:]])
    return x, np.concatenate([y, y[::-1][1:]])


# ---------------------------------------------------------------------------
#  Figures
# ---------------------------------------------------------------------------
def plot_rows(deltas, gammas, R, args, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(gammas)
    fig, axs = plt.subplots(2, n, figsize=(3.6 * n, 6.2), squeeze=False, constrained_layout=True)
    for r, g in enumerate(gammas):
        ax, bx = axs[0, r], axs[1, r]
        for m in tw.D_EXTS:
            x, y = mirrored(deltas, R[m][r], args.V)
            ax.plot(x, y, color=COLORS[m], marker='o', ms=2.5, lw=1.2, label=rf'$d_{{\rm ext}}={m}$')
            bx.plot(0.5 * (x[1:] + x[:-1]), np.diff(y) / np.diff(x), color=COLORS[m],
                    marker='o', ms=2.5, lw=1.2)
        for xv in (0.0, args.V, MODEL_RYDC_Z * args.V):
            for a in (ax, bx):
                a.axvline(xv, color='0.8', lw=0.8, zorder=0)
        bx.axhline(0, color='k', lw=0.6)
        ax.set_title(rf'$V={args.V:g}$, $\gamma_\phi/\Omega={g:g}$', fontsize=10)
        bx.set_xlabel(r'$\Delta/\Omega$')
        if r == 0:
            ax.set_ylabel(r'rate $\mu$')
            bx.set_ylabel(r'$\partial\mu/\partial\Delta$')
            ax.legend(fontsize=8)
    fig.suptitle(r'Rydberg chain: rate along fine rows ($\Delta > V$ by the exact mirror symmetry)',
                 fontsize=10)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_lines(gammas, fits, args, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    V2 = MODEL_RYDC_Z * args.V
    for m in tw.D_EXTS:
        for kind, mk in (('edge', 'o'), ('wedge', 's')):
            b, t = fits[f'{kind}_b_{m}'], fits[f'{kind}_t_{m}']
            ok = np.isfinite(b) & (np.abs(t) > args.t_min)
            lab = f'{kind}, d{m}'
            for xs in (b, V2 - b):
                ax.plot(xs[ok], gammas[ok], marker=mk, color=COLORS[m], lw=1.2,
                        ls='-' if kind == 'edge' else '--', label=lab)
                lab = None
    for xv in (0.0, args.V, V2):
        ax.axvline(xv, color='0.8', lw=0.8, zorder=0)
    ax.set_xlabel(r'$\Delta/\Omega$')
    ax.set_ylabel(r'$\gamma_\phi/\Omega$')
    ax.set_title(rf'Sharp changes of the rate, $V={args.V:g}$ '
                 rf'(slope change $>{args.t_min:g}$)', fontsize=10)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = tw.build_parser()
    p.add_argument('--count', action='store_true')
    p.add_argument('--last_round', type=int, metavar='D_EXT')
    p.add_argument('--round_gain', type=int, nargs=2, metavar=('D_EXT', 'ROUND'))
    p.add_argument('--edge_window', type=float, nargs=2, default=[-1.0, 1.75])
    p.add_argument('--wedge_window', type=float, nargs=2, default=[1.25, 3.0])
    p.add_argument('--b_step', type=float, default=0.01)
    p.add_argument('--t_min', type=float, default=0.05)
    args = p.parse_args()
    if args.count:
        print(*count(args))
        return
    if args.last_round is not None:
        print(last_round(args, args.last_round))
        return
    if args.round_gain:
        print(*round_gain(args, *args.round_gain))
        return

    deltas, gammas, R = read(args)
    if not any(np.isfinite(R[m]).any() for m in tw.D_EXTS):
        sys.exit(f'no trace results in {tw.folder(args)}')
    fits = {}
    for m in tw.D_EXTS:
        for kind, win in (('edge', args.edge_window), ('wedge', args.wedge_window)):
            res = np.array([hinge_fit(deltas, R[m][r], win, args.b_step) for r in range(len(gammas))])
            fits[f'{kind}_b_{m}'], fits[f'{kind}_t_{m}'], fits[f'{kind}_rms_{m}'] = res.T
    root = Path(args.out_root)
    tag = f'rydberg_trace_V{args.V:g}{args.tag}'
    np.savez(root / f'{tag}.npz', deltas=deltas, gammas=gammas, V=args.V,
             **{f'rate_{m}': R[m] for m in tw.D_EXTS}, **fits)
    plot_rows(deltas, gammas, R, args, root / f'{tag}_rows.png')
    plot_lines(gammas, fits, args, root / f'{tag}_lines.png')
    print(f'wrote {root}/{tag}.npz, {tag}_rows.png, {tag}_lines.png')

    print(f'\nmissing points: ' + ', '.join(f'd{m} {int(np.isnan(R[m]).sum())}' for m in tw.D_EXTS))
    print(f'\nfitted breakpoints (b: position, t: slope change, rms: fit residual; '
          f'a line needs |t| > {args.t_min:g})')
    print(f'{"gamma_phi":>9} ' + ' '.join(f'{"edge d" + str(m):>22} {"wedge d" + str(m):>22}'
                                          for m in tw.D_EXTS))
    for r, g in enumerate(gammas):
        cells = []
        for m in tw.D_EXTS:
            for kind in ('edge', 'wedge'):
                b, t, s = (fits[f'{kind}_{q}_{m}'][r] for q in ('b', 't', 'rms'))
                cells.append(f'{b:6.2f} t{t:+6.3f} rms{s:.3f}')
        print(f'{g:9.2f} ' + ' '.join(f'{c:>22}' for c in cells))
    print('\nrate at the window centre (Delta = V/2) and at Delta = V:')
    i_c = int(np.argmin(np.abs(deltas - args.V / 2)))
    for r, g in enumerate(gammas):
        print(f'  gamma_phi {g:4.2f}: ' + '  '.join(
            f'd{m} {R[m][r, i_c]:.4f} / {R[m][r, -1]:.4f}' for m in tw.D_EXTS))


if __name__ == '__main__':
    main()

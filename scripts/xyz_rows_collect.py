"""
Collect of scripts/xyz_rows_worker.py (d12 check of the dissipative XYZ rate on
fine Jx rows of xyz_g1).

Per point and d_ext: the best certified rate over all files, running minimum
over d_ext (a d8 frame is a d12 frame).  The fixed frames (Pauli, rescaled
Pauli = the exact product-weight optimum) are recomputed from the generator.

Per row and d_ext:
    gain_<m>     rescaled Pauli - rate_<m> (what the optimised frame adds)
    onset_<m>    the first Jx (from the left) where gain > --onset_gain, and
                 the last Jx before it where gain <= --onset_gain / 2: the
                 onset lies between them
    hinge        one-break fit of rate_<m> in --hinge_window: break b and
                 slope change t (a line if |t| > 0.05)
    mf_t_<m>     on rows that cross the mean-field FM boundary (Jx_c = 1 +
                 (g/4)^2 / (1 - Jy) inside the row): slope change at Jx_c from
                 two one-sided line fits over --mf_half points each, with its
                 standard error
Verdict printed per row: does the d8 gain survive at d12 (gain_12 >= gain_8
on the quadrant side), does the onset move between d8 and d12, is there a
slope change at the MF boundary at both d_ext with the same sign (|t| > 0.05
and > 3 se).

Outputs (--out_root): xyz_rows_<model>.npz, xyz_rows_<model>_rows.png (rate
with rescaled Pauli dashed, gain, slope per row).

Driver queries (print and exit):
    --count               "<points with every seed file> <points>"
    --round_gain D_EXT R  "<largest drop> <files>" of round R

Usage:
    python scripts/xyz_rows_collect.py
    python scripts/xyz_rows_collect.py --count
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import MODEL_XYZ_G, MODEL_XYZ_JZ             # noqa: E402
from framability_rate_frames import pauli_rate                            # noqa: E402
from framability_rate_global import product_weight_optimum                # noqa: E402
import rate_complex_worker as rcw                                          # noqa: E402
import xyz_rows_worker as xw                                               # noqa: E402
from rydberg_trace_collect import hinge_fit                                # noqa: E402

COLORS = {8: 'C1', 12: 'C3'}


# ---------------------------------------------------------------------------
#  Queries
# ---------------------------------------------------------------------------
def count(args) -> tuple[int, int]:
    pts = xw.point_list(args)
    fold = xw.folder(args)
    done = sum(all((fold / f'pt_{i:03d}_{r:03d}_seed_d{m}.npz').exists() for m in args.d_exts)
               for i, r in pts)
    return done, len(pts)


def round_gain(args, m: int, rd: int) -> tuple[float, int]:
    mx, n = 0.0, 0
    for f in sorted(xw.folder(args).glob(f'pt_*_ref_d{m}_r{rd:02d}.npz')):
        if '.tmp' in f.name:
            continue
        try:
            d = np.load(f, allow_pickle=True)
            mx = max(mx, float(d[f'rate_{m}_prev']) - float(d[f'rate_{m}']))
            n += 1
        except Exception:                                   # noqa: BLE001
            continue
    return mx, n


# ---------------------------------------------------------------------------
#  Reading and fits
# ---------------------------------------------------------------------------
def read(args):
    jxs, jys = xw.fine_grid(args)
    fold = xw.folder(args)
    shape = (len(jys), len(jxs))
    R = {m: np.full(shape, np.nan) for m in xw.D_EXTS}
    pauli, weights = np.full(shape, np.nan), np.full(shape, np.nan)
    for i, r in xw.point_list(args):
        A = xw.generator(i, r, args)
        pauli[r, i] = pauli_rate(A.T)
        weights[r, i] = float(product_weight_optimum(A)[0])
        run = np.inf
        for m in xw.D_EXTS:
            run = min(run, rcw.best_in(fold, i, r, m)[0])
            R[m][r, i] = run if np.isfinite(run) else np.nan
    return jxs, jys, R, pauli, weights


def onset(x, gain, thr: float):
    """(last Jx with gain <= thr/2 before the first gain > thr, that first Jx)."""
    hit = np.flatnonzero(np.isfinite(gain) & (gain > thr))
    if not len(hit):
        return np.nan, np.nan
    k = int(hit[0])
    low = np.flatnonzero(np.isfinite(gain[:k]) & (gain[:k] <= thr / 2))
    return (float(x[low[-1]]) if len(low) else np.nan), float(x[k])


def mf_jx(jy: float, g: float) -> float:
    if abs(jy - MODEL_XYZ_JZ) < 1e-12:
        return np.nan
    return MODEL_XYZ_JZ + (g / 4.0) ** 2 / (MODEL_XYZ_JZ - jy)


def slope_change_at(x, y, xc: float, half: int):
    """Slope change at xc from line fits to the `half` finite points on each
    side: (t, standard error); nans if too few points."""
    ok = np.isfinite(y)
    L = np.flatnonzero(ok & (x < xc - 1e-9))[-half:]
    Rr = np.flatnonzero(ok & (x > xc + 1e-9))[:half]
    if len(L) < 3 or len(Rr) < 3:
        return np.nan, np.nan

    def fit(idx):
        X = np.column_stack([np.ones(len(idx)), x[idx]])
        coef, res, *_ = np.linalg.lstsq(X, y[idx], rcond=None)
        dof = max(len(idx) - 2, 1)
        s2 = float(res[0]) / dof if len(res) else 0.0
        cov = s2 * np.linalg.inv(X.T @ X)
        return coef[1], cov[1, 1]
    sl, vl = fit(L)
    sr, vr = fit(Rr)
    return float(sr - sl), float(np.sqrt(vl + vr))


# ---------------------------------------------------------------------------
#  Figure
# ---------------------------------------------------------------------------
def plot_rows(jxs, jys, R, weights, g: float, args, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(jys)
    fig, axs = plt.subplots(3, n, figsize=(3.8 * n, 8.4), squeeze=False,
                            sharex=True, constrained_layout=True)
    for r, jy in enumerate(jys):
        ax, gx, bx = axs[0, r], axs[1, r], axs[2, r]
        ax.plot(jxs, weights[r], color='0.4', ls='--', lw=1.0, label='rescaled Pauli')
        for m in xw.D_EXTS:
            ax.plot(jxs, R[m][r], color=COLORS[m], marker='o', ms=2.5, lw=1.2,
                    label=rf'$d_{{\rm ext}}={m}$')
            gx.plot(jxs, weights[r] - R[m][r], color=COLORS[m], marker='o', ms=2.5, lw=1.2)
            bx.plot(0.5 * (jxs[1:] + jxs[:-1]), np.diff(R[m][r]) / np.diff(jxs),
                    color=COLORS[m], marker='o', ms=2.5, lw=1.2)
        xc = mf_jx(float(jy), g)
        for a in (ax, gx, bx):
            a.axvline(MODEL_XYZ_JZ, color='0.75', lw=0.8, zorder=0)
            if jxs[0] < xc < jxs[-1]:
                a.axvline(xc, color='k', ls=':', lw=0.9, zorder=0)
        gx.axhline(0, color='k', lw=0.6)
        ax.set_title(rf'$\gamma/z={g:g}$, $J_y/J_z={jy:g}$', fontsize=10)
        bx.set_xlabel(r'$J_x/J_z$')
        if r == 0:
            ax.set_ylabel(r'rate $\mu$')
            gx.set_ylabel('gain over rescaled Pauli')
            bx.set_ylabel(r'$\partial\mu/\partial J_x$')
            ax.legend(fontsize=8)
    fig.suptitle('dissipative XYZ, d12 check on fine rows (grey: $J_x = J_z$; dotted: '
                 'mean-field FM boundary)', fontsize=11)
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def main() -> None:
    p = xw.build_parser()
    p.description = __doc__
    p.add_argument('--count', action='store_true')
    p.add_argument('--round_gain', type=int, nargs=2, metavar=('D_EXT', 'ROUND'))
    p.add_argument('--onset_gain', type=float, default=0.01)
    p.add_argument('--hinge_window', type=float, nargs=2, default=[0.7, 1.4])
    p.add_argument('--b_step', type=float, default=0.01)
    p.add_argument('--mf_half', type=int, default=5)
    args = p.parse_args()
    if args.count:
        print(*count(args))
        return
    if args.round_gain:
        mx, nf = round_gain(args, *args.round_gain)
        print(mx, nf)
        return

    if not xw.folder(args).is_dir():
        sys.exit(f'no folder {xw.folder(args)}')
    g = MODEL_XYZ_G[args.model]
    jxs, jys, R, pauli, weights = read(args)
    out = {'jx_vals': jxs, 'jy_rows': jys, 'g': g, 'rate_pauli': pauli, 'rate_weights': weights}
    print(f'{args.model} rows (g = {g:g}): {int(np.isfinite(R[12]).sum())} of {R[12].size} '
          f'points have a d12 rate')
    for m in xw.D_EXTS:
        out[f'rate_{m}'] = R[m]
        out[f'gain_{m}'] = weights - R[m]
        for k in ('onset_lo', 'onset_hi', 'hinge_b', 'hinge_t', 'hinge_rms', 'mf_t', 'mf_se'):
            out[f'{k}_{m}'] = np.full(len(jys), np.nan)
    for r, jy in enumerate(jys):
        xc = mf_jx(float(jy), g)
        print(f'\nrow Jy = {jy:g}' + (f' (MF boundary at Jx = {xc:.4f})'
                                     if jxs[0] < xc < jxs[-1] else ''))
        for m in xw.D_EXTS:
            gain = weights[r] - R[m][r]
            lo, hi = onset(jxs, gain, args.onset_gain)
            b, t, rms = hinge_fit(jxs, R[m][r], args.hinge_window, args.b_step)
            out[f'onset_lo_{m}'][r], out[f'onset_hi_{m}'][r] = lo, hi
            out[f'hinge_b_{m}'][r], out[f'hinge_t_{m}'][r], out[f'hinge_rms_{m}'][r] = b, t, rms
            if not np.isfinite(gain).any():
                print(f'  d{m}: no data')
                continue
            line = (f'  d{m}: gain max {np.nanmax(gain):.4f} (at Jx {jxs[np.nanargmax(gain)]:g}), '
                    f'onset in ({lo:g}, {hi:g}]; hinge b {b:.3f} t {t:+.3f} rms {rms:.4f}')
            if jxs[0] < xc < jxs[-1]:
                tm, se = slope_change_at(jxs, R[m][r], xc, args.mf_half)
                out[f'mf_t_{m}'][r], out[f'mf_se_{m}'][r] = tm, se
                line += f'; slope change at MF {tm:+.3f} +- {se:.3f}'
            print(line)
        g8, g12 = weights[r] - R[8][r], weights[r] - R[12][r]
        side = jxs > MODEL_XYZ_JZ
        if np.isfinite(g8[side]).any() and np.isfinite(g12[side]).any():
            print(f'  Jx > Jz: mean gain d8 {np.nanmean(g8[side]):.4f}, d12 {np.nanmean(g12[side]):.4f}; '
                  f'onset moved by {out["onset_hi_12"][r] - out["onset_hi_8"][r]:+.3f}')
        if np.isfinite(out['mf_t_8'][r]) and np.isfinite(out['mf_t_12'][r]):
            seen = all(abs(out[f'mf_t_{m}'][r]) > 0.05 and abs(out[f'mf_t_{m}'][r]) > 3 * out[f'mf_se_{m}'][r]
                       for m in xw.D_EXTS) and np.sign(out['mf_t_8'][r]) == np.sign(out['mf_t_12'][r])
            print(f'  MF boundary {"SEEN" if seen else "not seen"} (|t| > 0.05, > 3 se, same sign at d8 and d12)')
    root = Path(args.out_root)
    tag = f'xyz_rows_{args.model}'
    np.savez(root / f'{tag}.npz', **out)
    plot_rows(jxs, jys, R, weights, g, args, root / f'{tag}_rows.png')
    print(f'\nwrote {root}/{tag}.npz and {tag}_rows.png')


if __name__ == '__main__':
    main()

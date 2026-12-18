"""
Collect of scripts/model17_trace_worker.py: the model17 rate along fine rows
at fixed d = Delta/zJ, at d_ext 8 and 12, and the test of whether it changes
slope at the mean-field ferromagnetic boundary g_MF(d) = 4 sqrt(d (1 - d)).

Per row and d_ext:
  mf_t, mf_se   slope change at g_MF: straight lines fitted separately on
                [g_MF - w, g_MF] and [g_MF, g_MF + w] (w = --mf_window),
                t = right slope - left slope, se = its standard error from
                the two fits' residuals (a noise level for t)
  free_b/t/rms  free one-break hinge fit on the positive part of the row
                (points with rate > --pos_min, so the zero edge is excluded)
  zero_g        first g with rate <= RATE_TOL (linear interpolation)
A row "sees the dome" only if |mf_t| > --t_min and |mf_t| > 3 mf_se, at d8
AND d12 with the same sign.

Outputs (in --out_root):
    model17_trace.npz        gs, ds, g_mf, rate_8, rate_12 [row, g], and the
                             per-row fit arrays above (suffix _<m>)
    model17_trace_rows.png   per row: rate at d8, d12 (fine) and the coarse
                             d4/6/8 complex rates; d mu / d g; g_MF dashed
    model17_trace_lines.png  (g, d) plane: MF dome, free-hinge breaks and zero
                             edges at d8 and d12
and a table in the log.

Driver queries (print and exit):
    --count               "<points with every seed file> <points>"
    --last_round D_EXT    highest refine round on disk (0 if none)
    --round_gain D_EXT R  "<largest drop> <files>" of round R
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rate_complex_worker as rcw                                          # noqa: E402
import model17_trace_worker as tw                                          # noqa: E402
from rydberg_trace_collect import hinge_fit                                # noqa: E402

COLORS = {4: 'C0', 6: 'C2', 8: 'C1', 12: 'C3'}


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
#  Data and fits
# ---------------------------------------------------------------------------
def read(args):
    gs, ds = tw.fine_grid(args)
    fold = tw.folder(args)
    R = {m: np.full((len(ds), len(gs)), np.nan) for m in tw.D_EXTS}
    for i, r in tw.point_list(args):
        run = np.inf
        for m in tw.D_EXTS:               # running minimum: a larger frame contains a smaller one
            run = min(run, rcw.best_in(fold, i, r, m)[0])
            R[m][r, i] = run if np.isfinite(run) else np.nan
    return gs, ds, R


def coarse_rows(args, ds):
    """Coarse complex d4/6/8 rates on the rows (from the panels npz), or {}."""
    f = Path(args.coarse_root) / 'model17_rate_panels.npz'
    if not f.exists():
        return {}
    z = np.load(f, allow_pickle=True)
    jd = [int(np.argmin(np.abs(z['d_vals'] - d))) for d in ds]
    return {'g': z['g_vals'],
            **{m: z[f'complex_{m}'][:, jd].T for m in (4, 6, 8) if f'complex_{m}' in z.files}}


def line_fit(x, y):
    """slope, its standard error (nan if < 3 points)."""
    if len(x) < 3:
        return np.nan, np.nan
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    s2 = float(res @ res) / max(len(x) - 2, 1)
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(coef[1]), float(np.sqrt(max(cov[1, 1], 0.0)))


def mf_test(gs, y, gm: float, w: float, pos_min: float):
    if not np.isfinite(gm):
        return np.nan, np.nan
    ok = np.isfinite(y) & (y > pos_min)
    L = ok & (gs >= gm - w - 1e-9) & (gs <= gm + 1e-9)
    Rr = ok & (gs >= gm - 1e-9) & (gs <= gm + w + 1e-9)
    sl, el = line_fit(gs[L], y[L])
    sr, er = line_fit(gs[Rr], y[Rr])
    return sr - sl, float(np.hypot(el, er))


def zero_edge(gs, y):
    k = np.flatnonzero(np.isfinite(y) & (y <= tw.RATE_TOL))
    if not len(k) or k[0] == 0:
        return np.nan if not len(k) else float(gs[0])
    j = k[0]
    y0, y1 = y[j - 1], y[j]
    return float(gs[j - 1] + (gs[j] - gs[j - 1]) * y0 / max(y0 - y1, 1e-12))


def fits(args, gs, ds, R):
    out = {}
    gm = tw.g_mf(ds)
    for m in tw.D_EXTS:
        cols = {k: np.full(len(ds), np.nan) for k in
                ('mf_t', 'mf_se', 'free_b', 'free_t', 'free_rms', 'zero_g')}
        for r in range(len(ds)):
            y = R[m][r]
            cols['mf_t'][r], cols['mf_se'][r] = mf_test(gs, y, gm[r], args.mf_window, args.pos_min)
            pos = np.isfinite(y) & (y > args.pos_min)
            if pos.sum() >= 4:
                b, t, rms = hinge_fit(gs[pos], y[pos], (gs[pos][0], gs[pos][-1]), args.b_step)
                cols['free_b'][r], cols['free_t'][r], cols['free_rms'][r] = b, t, rms
            cols['zero_g'][r] = zero_edge(gs, y)
        for k, v in cols.items():
            out[f'{k}_{m}'] = v
    return out


def sees_dome(F, r: int, args) -> bool:
    ts = [F[f'mf_t_{m}'][r] for m in tw.D_EXTS]
    ses = [F[f'mf_se_{m}'][r] for m in tw.D_EXTS]
    if not all(np.isfinite(ts)):
        return False
    return all(abs(t) > args.t_min and abs(t) > 3 * se for t, se in zip(ts, ses)) and \
        len({np.sign(t) for t in ts}) == 1


# ---------------------------------------------------------------------------
#  Figures
# ---------------------------------------------------------------------------
def figures(args, gs, ds, R, F, C):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    gm = tw.g_mf(ds)
    n = len(ds)
    fig, ax = plt.subplots(2, n, figsize=(3.4 * n, 6.2), sharex=True, squeeze=False)
    for r in range(n):
        a, b = ax[0, r], ax[1, r]
        if C:
            for m in (4, 6, 8):
                if m in C:
                    a.plot(C['g'], C[m][r], 'o', ms=2.5, color=COLORS[m], alpha=0.45,
                           label=f'coarse d{m}')
        for m in tw.D_EXTS:
            y = R[m][r]
            a.plot(gs, y, '-', lw=1.4, color=COLORS[m], label=f'd{m}')
            b.plot(0.5 * (gs[1:] + gs[:-1]), np.diff(y) / np.diff(gs), '-', lw=1.2,
                   color=COLORS[m])
        for x in (a, b):
            if np.isfinite(gm[r]):
                x.axvline(gm[r], color='k', ls='--', lw=0.8)
            x.grid(alpha=0.3)
        a.set_title(f'd = {ds[r]:g}  (g_MF = {gm[r]:.2f})', fontsize=9)
        a.set_xlim(gs[0], gs[-1])
        b.set_xlabel('g = gamma / zJ')
        if r == 0:
            a.set_ylabel('rate')
            b.set_ylabel('d rate / d g')
            a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(args.out_root) / 'model17_trace_rows.png', dpi=150)
    plt.close(fig)

    fig, a = plt.subplots(figsize=(5.2, 4.2))
    dd = np.linspace(0, 1, 201)
    a.plot(tw.g_mf(dd), dd, 'k-', lw=1.2, label='MF dome')
    for m, mk in zip(tw.D_EXTS, ('o', 's')):
        ok = np.abs(F[f'free_t_{m}']) > args.t_min
        a.plot(F[f'free_b_{m}'][ok], ds[ok], mk, color=COLORS[m], label=f'd{m} hinge break')
        a.plot(F[f'zero_g_{m}'], ds, mk, mfc='none', color=COLORS[m], label=f'd{m} zero edge')
    a.set_xlabel('g = gamma / zJ')
    a.set_ylabel('d = Delta / zJ')
    a.set_xlim(gs[0], gs[-1])
    a.legend(fontsize=7)
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(args.out_root) / 'model17_trace_lines.png', dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def main() -> None:
    p = tw.build_parser()
    p.add_argument('--count', action='store_true')
    p.add_argument('--last_round', type=int, default=None)
    p.add_argument('--round_gain', type=int, nargs=2, default=None)
    p.add_argument('--mf_window', type=float, default=0.75)
    p.add_argument('--pos_min', type=float, default=0.05)
    p.add_argument('--b_step', type=float, default=0.01)
    p.add_argument('--t_min', type=float, default=0.05)
    args = p.parse_args()
    if args.count:
        print(*count(args))
        return
    if args.last_round is not None:
        print(last_round(args, args.last_round))
        return
    if args.round_gain is not None:
        mx, n = round_gain(args, *args.round_gain)
        print(f'{mx:.6g} {n}')
        return

    gs, ds, R = read(args)
    nd, tot = count(args)
    print(f'[model17 trace collect] {nd} / {tot} points seeded; '
          + ', '.join(f'last d{m} round {last_round(args, m)}' for m in tw.D_EXTS))
    F = fits(args, gs, ds, R)
    gm = tw.g_mf(ds)
    print(f'\n{"d":>5} {"g_MF":>6} | ' + ' | '.join(
        f'd{m}: {"t_MF":>6} {"se":>5} {"break":>5} {"t":>6} {"zero":>5}' for m in tw.D_EXTS)
        + ' | sees dome')
    for r in range(len(ds)):
        row = f'{ds[r]:5.2f} {gm[r]:6.3f} | ' + ' | '.join(
            f'    {F[f"mf_t_{m}"][r]:+6.3f} {F[f"mf_se_{m}"][r]:5.3f} {F[f"free_b_{m}"][r]:5.2f} '
            f'{F[f"free_t_{m}"][r]:+6.3f} {F[f"zero_g_{m}"][r]:5.2f}' for m in tw.D_EXTS)
        print(row + f' | {"YES" if sees_dome(F, r, args) else "no"}')
    out = Path(args.out_root)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'model17_trace.npz', gs=gs, ds=ds, g_mf=gm,
             **{f'rate_{m}': R[m] for m in tw.D_EXTS}, **F)
    if np.isfinite(R[8]).any():
        figures(args, gs, ds, R, F, coarse_rows(args, ds))
    print(f'\nwrote {out / "model17_trace.npz"} and the _rows / _lines figures')


if __name__ == '__main__':
    main()

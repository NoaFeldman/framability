"""
Generator-structure lines for the XYZ onset run (third hypothesis next to the
mean-field boundary and a Jy-independent line).

The computed rate is a finite-dimensional optimum, so it kinks only where the
optimal frame switches; such a switch can be pinned by the algebra of the bond
generator A (= L^T of xyz_g1, as xyz_rows_worker.generator gives it).  Along a
row (fixed Jy, Jx on a fine grid) this module locates three kinds of events in
the spectrum {l} of A:

    ep      exceptional points: the number of eigenvalues with |Im l| > im_tol
            changes (a real pair goes complex, or back)
    cross   real-part crossings among the slow modes: two continuously tracked
            eigenvalue branches (Im >= 0 representatives, steady state l = 0
            left out) whose real parts change order, at least one of them among
            the top_k slowest at either end
    bound   switches of the branch that attains max_l [Re l + tan(pi/2N) |Im l|]
            (the oscillation lower bound on the rate of an N-element frame,
            N = --n_frame), and the bound value itself

Event positions are midpoints of the fine grid (--dx), so their error is dx/2.

Imported by scripts/xyz_onset_collect.py (row_events, plane_events).  Run on
its own it writes <out_root>/xyz_onset_spectrum_<model>.{npz,png}: events on
the onset rows and on a dense Jy grid, drawn in the (Jx, Jy) plane with the
mean-field boundary.  Local, seconds; no cluster time.

Usage:
    python scripts/xyz_onset_spectrum.py --preset onset
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xyz_rows_worker as xw                                               # noqa: E402

KINDS = ('ep', 'cross', 'bound')


def _reps(A: np.ndarray, zero_tol: float) -> np.ndarray:
    """Eigenvalues with Im >= 0 (one per conjugate pair), steady state removed."""
    ev = np.linalg.eigvals(A)
    ev = ev[ev.imag >= -1e-12]
    k = int(np.argmin(np.abs(ev)))
    if abs(ev[k]) < zero_tol:
        ev = np.delete(ev, k)
    return ev


def row_events(model: str, jy: float, jx_lo: float, jx_hi: float, dx: float = 5e-4,
               top_k: int = 4, n_frame: int = 8, im_tol: float = 1e-7,
               zero_tol: float = 1e-8) -> dict:
    """Events along the row Jy = jy, Jx in [jx_lo, jx_hi]: {'ep': [...],
    'cross': [...], 'bound': [...], 'jx': grid, 'bound_value': array}."""
    xs = np.arange(jx_lo, jx_hi + dx / 2, dx)
    tq = np.tan(np.pi / (2 * n_frame))
    out = {k: [] for k in KINDS}
    prev, n_cplx_prev, arg_prev = None, None, None
    bval = np.empty(len(xs))
    for t, x in enumerate(xs):
        A = xw.generator_at(model, float(x), float(jy))
        allev = np.linalg.eigvals(A)
        n_cplx = int(np.sum(np.abs(allev.imag) > im_tol))
        f_all = allev.real + tq * np.abs(allev.imag)
        bval[t] = float(f_all.max())
        ev = _reps(A, zero_tol)
        if prev is not None and len(ev) == len(prev):
            # track branches: best matching to the previous step
            rr, cc = linear_sum_assignment(np.abs(prev[:, None] - ev[None, :]))
            ev = ev[cc[np.argsort(rr)]]
            mid = float(x - dx / 2)
            if n_cplx != n_cplx_prev:
                out['ep'].append(mid)
            # real-part order changes among the slow modes
            top_prev = set(np.argsort(-prev.real)[:top_k])
            top_now = set(np.argsort(-ev.real)[:top_k])
            cand = sorted(top_prev | top_now)
            d0 = prev.real[:, None] - prev.real[None, :]
            d1 = ev.real[:, None] - ev.real[None, :]
            hit = False
            for a in cand:
                for b in range(len(ev)):
                    if b == a:
                        continue
                    if d0[a, b] > 1e-9 and d1[a, b] < -1e-9:
                        hit = True
            if hit:
                out['cross'].append(mid)
            f = ev.real + tq * np.abs(ev.imag)
            f0 = prev.real + tq * np.abs(prev.imag)
            arg = int(np.argmax(f))
            # a switch of the maximising branch; label swaps inside a degenerate
            # set (equal f before and after) are not events
            if (arg_prev is not None and arg != arg_prev
                    and (abs(f[arg] - f[arg_prev]) > 1e-9 or abs(f0[arg] - f0[arg_prev]) > 1e-9)):
                out['bound'].append(mid)
            arg_prev = arg
        else:
            f = ev.real + tq * np.abs(ev.imag)
            arg_prev = int(np.argmax(f))
        prev, n_cplx_prev = ev, n_cplx
    out = {k: np.asarray(v) for k, v in out.items()}
    out['jx'] = xs
    out['bound_value'] = bval
    return out


def plane_events(model: str, jys, jx_lo: float, jx_hi: float, **kw) -> dict:
    """{kind: (N, 2) array of (Jx, Jy)} over the rows jys."""
    pts = {k: [] for k in KINDS}
    for y in jys:
        ev = row_events(model, float(y), jx_lo, jx_hi, **kw)
        for k in KINDS:
            pts[k] += [(float(x), float(y)) for x in ev[k]]
    return {k: np.asarray(v).reshape(-1, 2) for k, v in pts.items()}


def nearest_rms(onsets, jys, events_by_row) -> tuple[float, int]:
    """rms over rows of (onset - nearest event of that row); rows without an
    onset or without events are skipped.  (rms, rows used)."""
    d = []
    for on, evs in zip(onsets, events_by_row):
        if np.isfinite(on) and len(evs):
            d.append(float(np.min(np.abs(np.asarray(evs) - on))))
    return (float(np.sqrt(np.mean(np.square(d)))) if d else np.nan), len(d)


def chance_rms(events_by_row, lo: float, hi: float, n: int = 2001) -> float:
    """rms nearest-event distance of a uniformly random onset in [lo, hi]
    (the level a lucky match would reach by chance)."""
    xs = np.linspace(lo, hi, n)
    d2 = []
    for evs in events_by_row:
        if len(evs):
            d2.append(np.mean(np.min(np.abs(xs[:, None] - np.asarray(evs)[None, :]), axis=1) ** 2))
    return float(np.sqrt(np.mean(d2))) if d2 else np.nan


def main() -> None:
    p = xw.build_parser()
    p.description = __doc__
    p.add_argument('--dx', type=float, default=5e-4)
    p.add_argument('--top_k', type=int, default=4)
    p.add_argument('--n_frame', type=int, default=8)
    p.add_argument('--dense_dy', type=float, default=0.02)
    args = xw.parse(p)
    from xyz_rows_collect import mf_jx
    from trotter_lindbladian_scan import MODEL_XYZ_G, MODEL_XYZ_JZ
    g = MODEL_XYZ_G[args.model]
    jxs, jys = xw.fine_grid(args)
    kw = dict(dx=args.dx, top_k=args.top_k, n_frame=args.n_frame)
    out = {'jy_rows': jys}
    print(f'{args.model}: spectral events of the bond generator, Jx {jxs[0]:g} .. {jxs[-1]:g} '
          f'(dx {args.dx:g}), top_k {args.top_k}, N {args.n_frame}')
    for r, y in enumerate(jys):
        ev = row_events(args.model, float(y), float(jxs[0]), float(jxs[-1]), **kw)
        print(f'  Jy {y:g} (MF {mf_jx(float(y), g):.4f}): '
              + '; '.join(f'{k} ' + (', '.join(f'{x:.4f}' for x in ev[k]) or '-') for k in KINDS))
        for k in KINDS:
            out[f'{k}_row{r}'] = ev[k]
    dense = np.arange(max(MODEL_XYZ_JZ + args.dense_dy, min(jys) - 0.1), max(jys) + 0.2, args.dense_dy)
    pl = plane_events(args.model, dense, float(jxs[0]), float(jxs[-1]), **kw)
    for k in KINDS:
        out[f'{k}_plane'] = pl[k]
    root = Path(args.out_root)
    tag = f'xyz_onset_spectrum_{args.model}'
    np.savez(root / f'{tag}.npz', **out)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    yy = dense[dense > MODEL_XYZ_JZ + 0.05]
    ax.plot([mf_jx(float(y), g) for y in yy], yy, 'k:', label='mean-field FM boundary')
    for k, mk in zip(KINDS, ('s', '.', '^')):
        if len(pl[k]):
            ax.plot(pl[k][:, 0], pl[k][:, 1], mk, ms=3, label=k)
    for y in jys:
        ax.axhline(y, color='0.85', lw=0.6, zorder=0)
    ax.set_xlabel(r'$J_x/J_z$')
    ax.set_ylabel(r'$J_y/J_z$')
    ax.set_xlim(jxs[0], jxs[-1])
    ax.legend(fontsize=7)
    ax.set_title(f'bond-generator spectrum events ({args.model}); grey: onset rows', fontsize=9)
    fig.savefig(root / f'{tag}.png', dpi=140)
    print(f'wrote {root}/{tag}.npz and .png')


if __name__ == '__main__':
    main()

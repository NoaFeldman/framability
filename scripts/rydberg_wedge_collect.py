"""
Collect of the wedge map of the Rydberg-chain rate
(scripts/rydberg_wedge_worker.py; sets V3, V1p5, V6; x = V - Delta = 0 .. 3).

Questions (rydberg_kink_solid_plan.md, steps 1 and 2):
  1. Where is the wedge edge as a function of gamma_phi, and is it the same
     at d_ext 8 and 12?
  2. Where does the wedge open, and how much does the plateau still drop
     from d8 to d12 to d16 near the opening?
  3. Is the edge a kink of rescaled Pauli (filter test 3)?
  4. How do the wedge and its opening depend on V: same at equal gamma_phi,
     or at equal gamma_phi / V?

Per row and d_ext m (rates are running minima over d_ext <= m; a larger frame
contains a smaller one):
    type      circularity of the X-Y content of the stored frame of that
              d_ext: 1 = real directions (Pauli-type, inside the wedge),
              0 = sigma^+- (coherence frame, plateau)
    wedge     True if the frame at x = 0 is real-type and the tip is more than
              --min_depth below the plateau
    tip       rate at x = 0
    plateau   median rate over the coherence-type points outside the wedge
    edge_type midpoint between the last real-type point (counted from x = 0)
              and the next point of that d_ext; error = half that gap
    edge_fit  crossing of the inside line (least squares over the real-type
              points, all d_ext pooled: the inside frame is saturated) with
              the plateau level of that d_ext.  MAIN estimate
    edge_hinge  one-break hinge fit of the rate (cross-check)
    rp_kink   x of the largest slope jump of rescaled Pauli on the row
Over rows: straight-line fit of edge_fit against gamma_phi per set and d_ext,
opening point (where tip = plateau, linear interpolation in gamma_phi), d8
vs d12 shift of the edge (STABLE if <= one d8 step), distance of the edge
from the rescaled-Pauli kink.

Outputs (--out_root): rydberg_wedge.npz, rydberg_wedge.png.

Driver queries (print and exit):
    --count               seeded / total points per d_ext
    --round_gain D_EXT R  "<largest drop> <files>" of round R

Usage:
    python scripts/rydberg_wedge_collect.py
    python scripts/rydberg_wedge_collect.py --count
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from framability_rate_frames import pauli_rate                            # noqa: E402
from framability_rate_global import product_weight_optimum                # noqa: E402
import rate_complex_worker as rcw                                          # noqa: E402
import rydberg_wedge_worker as ww                                          # noqa: E402
from rydberg_trace_collect import hinge_fit                               # noqa: E402

XS = ww.XS
D_EXTS = ww.D_EXTS


# ---------------------------------------------------------------------------
#  Driver queries
# ---------------------------------------------------------------------------
def count(args) -> str:
    out = []
    for m in D_EXTS:
        pts = ww.point_list(m)
        done = sum((ww.folder(args, s) / f'pt_{i:03d}_{r:03d}_seed_d{m}.npz').exists()
                   for s, r, i in pts)
        out.append(f'd{m} {done}/{len(pts)}')
    return ', '.join(out)


def round_gain(args, m: int, rd: int) -> tuple:
    mx, n = 0.0, 0
    for s in ww.SET_NAMES:
        for f in sorted(ww.folder(args, s).glob(f'pt_*_ref_d{m}_r{rd:02d}.npz')):
            if '.tmp' in f.name:
                continue
            try:
                d = np.load(f, allow_pickle=True)
                mx = max(mx, float(d[f'rate_{m}_prev']) - float(d[f'rate_{m}']))
                n += 1
            except Exception:                               # noqa: BLE001
                continue
    return mx, n


# ---------------------------------------------------------------------------
#  Reading
# ---------------------------------------------------------------------------
def circularity(S) -> float:
    """0 for sigma^+- like X-Y content, 1 for real directions; nan if the
    frame has no X-Y content."""
    S = np.asarray(S)
    cx, cy = S[1], S[2]
    w = np.abs(cx) ** 2 + np.abs(cy) ** 2
    ok = w > 1e-3
    if not ok.any():
        return np.nan
    return float(np.sum(np.abs(cx[ok] ** 2 + cy[ok] ** 2)) / np.sum(w[ok]))


def read_set(args, s: str) -> dict:
    gam = np.asarray(ww.SETS[s]['gammas'], float)
    shape = (len(gam), len(XS))
    raw = {m: np.full(shape, np.nan) for m in D_EXTS}
    run = {m: np.full(shape, np.nan) for m in D_EXTS}
    circ = {m: np.full(shape, np.nan) for m in D_EXTS}
    pauli, weights = np.full(shape, np.nan), np.full(shape, np.nan)
    fold = ww.folder(args, s)
    for r in range(len(gam)):
        for i in range(len(XS)):
            best = np.inf
            for m in D_EXTS:
                v, S, _ = rcw.best_in(fold, i, r, m) if fold.is_dir() else (np.inf, None, '')
                if S is not None and np.isfinite(v):
                    raw[m][r, i] = v
                    circ[m][r, i] = circularity(S)
                    best = min(best, v)
                    run[m][r, i] = best                     # only where d_ext m itself was computed
        if np.isfinite(raw[8][r]).any():                    # references only on rows with data
            for i in range(len(XS)):
                A = ww.generator(s, r, i)
                pauli[r, i] = pauli_rate(A.T)
                weights[r, i] = float(product_weight_optimum(A)[0])
    return dict(gammas=gam, V=ww.SETS[s]['V'], raw=raw, run=run, circ=circ,
                pauli=pauli, weights=weights)


# ---------------------------------------------------------------------------
#  Row analysis
# ---------------------------------------------------------------------------
def rp_kink(x, w, min_jump: float):
    """x and size of the largest slope jump of rescaled Pauli (nan if below min_jump)."""
    if np.isfinite(w).sum() < 3:
        return np.nan, np.nan
    j = np.diff(np.diff(w) / np.diff(x))
    k = int(np.argmax(np.abs(j)))
    return (float(x[k + 1]), float(j[k])) if abs(j[k]) >= min_jump else (np.nan, float(j[k]))


def analyse_row(D: dict, r: int, args) -> dict:
    out = {}
    # inside line: real-type points, pooled over d_ext, contiguous from x = 0 at d8
    c8 = D['circ'][8][r]
    n_in = 0
    while n_in < len(XS) and np.isfinite(c8[n_in]) and c8[n_in] > 0.5:
        n_in += 1
    best = np.nanmin(np.vstack([D['run'][m][r] for m in D_EXTS]), axis=0) \
        if np.isfinite(D['run'][8][r]).any() else np.full(len(XS), np.nan)
    line = (np.nan, np.nan)
    if n_in >= 3:
        b, a = np.polyfit(XS[:n_in], best[:n_in], 1)
        line = (float(a), float(b))
    out['line_a'], out['line_b'], out['n_inside_8'] = line[0], line[1], n_in
    for m in D_EXTS:
        y, c = D['run'][m][r], D['circ'][m][r]
        have = np.flatnonzero(np.isfinite(y))
        res = dict(wedge=False, tip=np.nan, plateau=np.nan, edge_type=np.nan, edge_type_err=np.nan,
                   edge_fit=np.nan, edge_hinge=np.nan, hinge_t=np.nan)
        if len(have) < 2:
            out[m] = res
            continue
        res['tip'] = float(y[0]) if np.isfinite(y[0]) else np.nan
        # type edge on this d_ext's own points (frames of this d_ext; where a
        # point has no own frame type, the type of the d8 frame is used)
        typ = np.where(np.isfinite(c), c, c8)
        k = 0
        while k < len(have) and np.isfinite(typ[have[k]]) and typ[have[k]] > 0.5:
            k += 1
        outside = have[k:]
        outside = outside[np.where(np.isfinite(typ[outside]), typ[outside] <= 0.5, True)]
        if len(outside):
            res['plateau'] = float(np.median(y[outside]))
        if 0 < k < len(have):
            res['edge_type'] = float(0.5 * (XS[have[k - 1]] + XS[have[k]]))
            res['edge_type_err'] = float(0.5 * (XS[have[k]] - XS[have[k - 1]]))
        res['wedge'] = bool(k > 0 and np.isfinite(res['tip']) and np.isfinite(res['plateau'])
                            and res['tip'] < res['plateau'] - args.min_depth)
        if res['wedge'] and np.isfinite(line[1]) and line[1] > 1e-6:
            res['edge_fit'] = float((res['plateau'] - line[0]) / line[1])
        hi = min(XS[-1], (res['edge_type'] if np.isfinite(res['edge_type']) else 1.0) + 1.0)
        b, t, _ = hinge_fit(XS[have], y[have], (0.0, hi), args.b_step)
        if np.isfinite(t) and t < -args.min_slope_change:
            res['edge_hinge'], res['hinge_t'] = b, t
        out[m] = res
    out['rp_kink'], out['rp_jump'] = rp_kink(XS, D['weights'][r], args.rp_jump)
    return out


def opening(gam, tip, plateau) -> float:
    """gamma_phi where plateau - tip changes from <= 0 to > 0 (linear interpolation)."""
    d = np.asarray(plateau) - np.asarray(tip)
    ok = np.isfinite(d)
    g, d = np.asarray(gam)[ok], d[ok]
    for k in range(len(g) - 1):
        if d[k] <= 0 < d[k + 1]:
            return float(g[k] + (g[k + 1] - g[k]) * (0 - d[k]) / (d[k + 1] - d[k]))
    return np.nan


# ---------------------------------------------------------------------------
#  Figure
# ---------------------------------------------------------------------------
def plot(data: dict, rows: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {8: 'tab:blue', 12: 'tab:orange', 16: 'tab:green'}
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    # (a) wedge edge against gamma_phi, set V3
    a = ax[0, 0]
    D, R = data['V3'], rows['V3']
    for m in (8, 12):
        e = np.array([R[r][m]['edge_fit'] for r in range(len(D['gammas']))])
        et = np.array([R[r][m]['edge_type'] for r in range(len(D['gammas']))])
        er = np.array([R[r][m]['edge_type_err'] for r in range(len(D['gammas']))])
        a.plot(e, D['gammas'], 'o-', color=col[m], label=rf'edge, $d_{{ext}}={m}$')
        a.errorbar(et, D['gammas'], xerr=er, fmt='x', color=col[m], alpha=0.5, capsize=2)
    rp = np.array([R[r]['rp_kink'] for r in range(len(D['gammas']))])
    a.plot(rp, D['gammas'], 'k--', lw=1, label='rescaled-Pauli kink')
    a.set_xlabel(r'$|\Delta-V|$'); a.set_ylabel(r'$\gamma_\phi$')
    a.set_title('V = 3: wedge edge (crosses: frame-type switch)'); a.legend(fontsize=8)
    # (b) tip and plateau against gamma_phi, set V3
    a = ax[0, 1]
    a.plot(D['gammas'], [R[r][8]['tip'] for r in range(len(D['gammas']))], 'k^-', label='tip')
    for m in D_EXTS:
        p = np.array([R[r][m]['plateau'] for r in range(len(D['gammas']))])
        if np.isfinite(p).any():
            a.plot(D['gammas'], p, 's-', color=col[m], label=rf'plateau, $d_{{ext}}={m}$')
    a.set_xlabel(r'$\gamma_\phi$'); a.set_ylabel(r'rate $\mu$'); a.set_title('V = 3: tip and plateau')
    a.legend(fontsize=8)
    # (c) rows of set V3 at d8
    a = ax[0, 2]
    cm = plt.get_cmap('viridis')
    for r, g in enumerate(D['gammas']):
        a.plot(XS, D['run'][8][r], '.-', color=cm(r / max(1, len(D['gammas']) - 1)), label=rf'${g:g}$')
        ok = np.isfinite(D['run'][12][r])
        a.plot(XS[ok], D['run'][12][r][ok], 'x', color=cm(r / max(1, len(D['gammas']) - 1)), ms=4)
    a.set_xlabel(r'$|\Delta-V|$'); a.set_ylabel(r'rate $\mu$')
    a.set_title(r'V = 3 rows (dots $d_{ext}=8$, crosses 12)'); a.legend(fontsize=7, title=r'$\gamma_\phi$', ncol=2)
    # (d) same gamma_phi = 1.6 at the three V
    a = ax[1, 0]
    for k, s in enumerate(ww.SET_NAMES):
        Ds = data[s]
        for r, g in enumerate(Ds['gammas']):
            if abs(g - 1.6) < 1e-9:
                a.plot(XS, Ds['run'][8][r], '.-', color=f'C{k}', label=f'V = {Ds["V"]:g}')
                ok = np.isfinite(Ds['run'][12][r])
                a.plot(XS[ok], Ds['run'][12][r][ok], 'x', color=f'C{k}', ms=4)
    a.set_xlabel(r'$|\Delta-V|$'); a.set_ylabel(r'rate $\mu$')
    a.set_title(r'same $\gamma_\phi=1.6$'); a.legend(fontsize=8)
    # (e) same gamma_phi / V
    a = ax[1, 1]
    for k, s in enumerate(ww.SET_NAMES):
        Ds = data[s]
        for r, g in enumerate(Ds['gammas']):
            q = g / Ds['V']
            for ls, q0 in (('-', 0.4), ('--', 1.6 / 3)):
                if abs(q - q0) < 1e-6:
                    a.plot(XS, Ds['run'][8][r], ls, marker='.', color=f'C{k}',
                           label=rf'V = {Ds["V"]:g}, $\gamma_\phi/V={q0:.3g}$')
    a.set_xlabel(r'$|\Delta-V|$'); a.set_ylabel(r'rate $\mu$')
    a.set_title(r'same $\gamma_\phi/V$'); a.legend(fontsize=7)
    # (f) plateau against 1 / d_ext on the d16 rows
    a = ax[1, 2]
    for r, g in enumerate(D['gammas']):
        p = [R[r][m]['plateau'] for m in D_EXTS]
        if np.isfinite(p[2]):
            a.plot([1 / m for m in D_EXTS], p, 'o-', label=rf'$\gamma_\phi={g:g}$')
            a.axhline(R[r][8]['tip'], color=a.lines[-1].get_color(), ls=':', lw=1)
    a.set_xlabel(r'$1/d_{ext}$'); a.set_ylabel('plateau (dotted: tip)')
    a.set_title('V = 3: plateau against frame size'); a.set_xlim(0, 0.14)
    if a.lines:
        a.legend(fontsize=8)
    fig.suptitle('Rydberg chain: the wedge at $\\Delta=V$')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--out_root', default='results_rate_rydberg')
    p.add_argument('--count', action='store_true')
    p.add_argument('--round_gain', type=int, nargs=2, metavar=('D_EXT', 'ROUND'))
    p.add_argument('--min_depth', type=float, default=0.01)
    p.add_argument('--min_slope_change', type=float, default=0.05)
    p.add_argument('--b_step', type=float, default=0.0125)
    p.add_argument('--rp_jump', type=float, default=0.05)
    args = p.parse_args()
    if args.count:
        print(count(args))
        return
    if args.round_gain:
        mx, n = round_gain(args, *args.round_gain)
        print(f'{mx} {n}')
        return

    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    data = {s: read_set(args, s) for s in ww.SET_NAMES}
    rows = {s: {r: analyse_row(data[s], r, args) for r in range(len(data[s]['gammas']))}
            for s in ww.SET_NAMES}
    print('seeded points: ' + count(args))
    save = {'xs': XS}
    for s in ww.SET_NAMES:
        D, R = data[s], rows[s]
        n = len(D['gammas'])
        save[f'{s}_gammas'], save[f'{s}_V'] = D['gammas'], D['V']
        save[f'{s}_pauli'], save[f'{s}_weights'] = D['pauli'], D['weights']
        for m in D_EXTS:
            save[f'{s}_rate_{m}'], save[f'{s}_raw_{m}'], save[f'{s}_circ_{m}'] = \
                D['run'][m], D['raw'][m], D['circ'][m]
            for key in ('tip', 'plateau', 'edge_type', 'edge_type_err', 'edge_fit', 'edge_hinge', 'hinge_t'):
                save[f'{s}_{key}_{m}'] = np.array([R[r][m][key] for r in range(n)])
            save[f'{s}_wedge_{m}'] = np.array([R[r][m]['wedge'] for r in range(n)])
        save[f'{s}_rp_kink'] = np.array([R[r]['rp_kink'] for r in range(n)])
        print(f'\n== set {s} (V = {D["V"]:g}) ==')
        print(f'{"gamma":>6} {"g/V":>6} {"tip":>7} | ' + ' | '.join(
            f'{"plat" + str(m):>7} {"edge" + str(m):>7} {"type" + str(m):>7}' for m in D_EXTS)
            + f' | {"rp kink":>7} {"d8-d12":>8} {"vs rp":>6}')
        for r, g in enumerate(D['gammas']):
            e8, e12 = R[r][8]['edge_fit'], R[r][12]['edge_fit']
            if R[r][8]['wedge'] and R[r][12]['wedge']:
                st = 'STABLE' if abs(e8 - e12) <= ww.X_STEP + 1e-9 else 'MOVES'
            elif R[r][8]['wedge'] != R[r][12]['wedge'] and np.isfinite(R[r][12]['tip']):
                st = 'd8 only' if R[r][8]['wedge'] else 'd12 only'
            else:
                st = 'none' if np.isfinite(R[r][8]['tip']) else 'no data'
            rp = R[r]['rp_kink']
            vs = ('ON' if abs(e8 - rp) <= ww.X_STEP + 1e-9 else 'off') \
                if np.isfinite(e8) and np.isfinite(rp) else '-'
            print(f'{g:6.2f} {g / D["V"]:6.3f} {R[r][8]["tip"]:7.4f} | ' + ' | '.join(
                f'{R[r][m]["plateau"]:7.4f} {R[r][m]["edge_fit"]:7.3f} {R[r][m]["edge_type"]:7.3f}'
                for m in D_EXTS) + f' | {rp:7.3f} {st:>8} {vs:>6}')
        for m in (8, 12):
            e = np.array([R[r][m]['edge_fit'] for r in range(n)])
            ok = np.isfinite(e)
            if ok.sum() >= 2:
                b, a = np.polyfit(D['gammas'][ok], e[ok], 1)
                res = float(np.sqrt(np.mean((a + b * D['gammas'][ok] - e[ok]) ** 2)))
                print(f'  d{m}: edge = {a:+.3f} {b:+.3f} gamma_phi  (rms {res:.3f}, {int(ok.sum())} rows; '
                      f'edge -> 0 at gamma_phi = {-a / b:.3f})')
                save[f'{s}_edge_line_{m}'] = np.array([a, b, res])
            o = opening(D['gammas'], [R[r][m]['tip'] for r in range(n)],
                        [R[r][m]['plateau'] for r in range(n)])
            print(f'  d{m}: wedge opens (tip = plateau) at gamma_phi = {o:.3f}'
                  if np.isfinite(o) else f'  d{m}: no opening point inside the rows')
            save[f'{s}_opening_{m}'] = o
        e8 = np.array([R[r][8]['edge_fit'] for r in range(n)])
        rp = np.array([R[r]['rp_kink'] for r in range(n)])
        ok = np.isfinite(e8) & np.isfinite(rp)
        if ok.sum() >= 2:
            dist = float(np.sqrt(np.mean((e8[ok] - rp[ok]) ** 2)))
            print(f'  d8 edge against the rescaled-Pauli kink over {int(ok.sum())} rows: rms distance '
                  f'{dist:.3f} -> ' + ('SAME LINE (fails filter test 3)' if dist <= ww.X_STEP
                                       else 'different lines'))
            save[f'{s}_edge_rp_rms'] = dist
        d16 = [(g, R[r][8]['plateau'], R[r][12]['plateau'], R[r][16]['plateau'], R[r][8]['tip'])
               for r, g in enumerate(D['gammas']) if np.isfinite(R[r][16]['plateau'])]
        if d16:
            print('  plateau against frame size (gamma_phi: d8, d12, d16; tip):')
            for g, p8, p12, p16, tip in d16:
                print(f'    {g:5.2f}: {p8:.4f}, {p12:.4f}, {p16:.4f}; tip {tip:.4f}'
                      f'  ({"wedge survives at d16" if tip < p16 - args.min_depth else "no wedge at d16"})')
    print('\n== dependence on V ==')
    for title, key in (('same gamma_phi = 1.6', lambda g, V: abs(g - 1.6) < 1e-9),
                       ('same gamma_phi / V = 0.4', lambda g, V: abs(g / V - 0.4) < 1e-6),
                       ('same gamma_phi / V = 0.533', lambda g, V: abs(g / V - 1.6 / 3) < 1e-6)):
        print(f'  {title}:')
        for s in ww.SET_NAMES:
            D, R = data[s], rows[s]
            for r, g in enumerate(D['gammas']):
                if key(g, D['V']):
                    print(f'    V = {D["V"]:g} (gamma_phi {g:g}): wedge d8 {R[r][8]["wedge"]}, '
                          f'd12 {R[r][12]["wedge"]}; tip {R[r][8]["tip"]:.4f}, plateau '
                          f'{R[r][8]["plateau"]:.4f} / {R[r][12]["plateau"]:.4f}, '
                          f'edge {R[r][8]["edge_fit"]:.3f} / {R[r][12]["edge_fit"]:.3f}')
    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    np.savez(root / 'rydberg_wedge.npz', **save)
    plot(data, rows, root / 'rydberg_wedge.png')
    print(f'\nsaved {root / "rydberg_wedge.npz"} and {root / "rydberg_wedge.png"}')


if __name__ == '__main__':
    main()

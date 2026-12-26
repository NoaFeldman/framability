"""
Collect of the hard-core driven-dissipative Bose-Hubbard rate map (model
hcb_g01 of trotter_lindbladian_scan: hopping J, detuning Delta, drive Omega,
loss gamma; axes d = Delta/zJ, w = Omega/zJ at g = gamma/zJ = 0.1, any
lattice).  The points are computed by scripts/rydberg_rate_worker.py
(model-generic: --models hcb_g01 --out_root results_rate_hcb); this file only
reads them, and compares the map with the lines PREDICTED before the run
(scripts/hcb_predict.py, results_hcb_predict/, 2026-12-26).

Per point and d_ext the best certified rate over every file (cold + warm) is
taken, with the running minimum over d_ext (as in rydberg_rate_collect).
The map is NOT symmetrised in d: d -> -d is not a symmetry of the rate.

Predicted lines (drawn on every panel, and tested):
    zero     d = 0: the one kink line of rescaled Pauli (a kink of the
             optimised rate there fails filter test 3)
    ellipse  d^2 + w^2/2 = 1: exact level crossing of the bond Hamiltonian
             (antisymmetric pair state); the exceptional points of the bond
             generator sit on it at small g.  THE candidate for a non-Pauli kink
    arch     kink line of the oscillation lower bound
             max_l [Re l + tan(pi/2N) |Im l|], N = --n_frame (computed here on
             a fine grid: slope jump > --arch_jump)
    tongue   boundary of the mean-field bistable region (computed here on the
             same fine grid); one-sided, d < 0.  Predicted NOT to be traced
    lobe     boundary of the mean-field STAGGERED phase: the region where a
             uniform steady state is unstable at a finite wavevector
             (scripts/hcb_meanfield.py, found 2026-12-26 before any rate;
             the known canted antiferromagnetic phase, PRA 94, 033801);
             one-sided, 0 < d < 1; upper edge w^2 = 8 d (1 - d) at small g
             (the staggered mode is resonant there, d = <Z>).  The ellipse
             runs through the middle of it.  By the spectral rule the rate
             should NOT trace it; a one-sided kink on it would mean that the
             rate sees a transition which the bond spectrum does not mark
Test per line and map F: the slope jump of F at the grid points within
--near grid steps of the line ('on') against all other points ('off'),
median and 90th percentile.  A kink counts as ON the line if the median on it
is at least --ratio times the median off it, at least the 90th percentile off
it, and at least --min_jump (so a line through a flat region, or one that only
touches a kink at a few points, does not count).
Maps F: rescaled Pauli, d4, d8, and the GAIN over rescaled Pauli
(gain_m = rescaled Pauli - rate_m): a kink that the optimised rate inherits
from rescaled Pauli cancels in the gain, so the gain's slope jump is the map
of the non-Pauli kinks.

Asymmetry (d grid symmetric about 0):
    asym_<m>   mu(d, w) - mu(-d, w); Pauli-type frames give exactly 0, so this
               is a non-Pauli effect or optimiser noise.  Noise scale: the
               mean drop of the warm stage.  Printed over the map and over the
               tongue region (points within one grid step of the bistable
               region; negative = the rate is lower on the bistable side) and
               over the staggered region.
    cross_<m>  cross-evaluation: the stored frame of the mirror point (-d, w),
               mapped by the particle-hole rotation (pi about x: Y -> -Y,
               Z -> -Z), evaluated at (d, w).  Not a symmetry (it turns loss
               into pump), so it is only another upper bound: where it beats
               the point's own frame the optimiser had not converged.
               best_<m> = min(own, cross); its asymmetry is printed too.
               Evaluated with the batched LP (exact, not independently
               certified); stops after --cross_seconds; --no_cross skips it.

Outputs (in --out_root, tag = <model>_s<stride>):
    <tag>_rate_panels.npz   d_vals, w_vals, g, floor, rate_pauli, rate_stab3,
                            rate_weights, rate_<m>, cold_<m>, label_<m>,
                            gain_<m>, asym_<m>, cross_<m>, best_<m>,
                            grad_x_F, grad_y_F, grad_abs_F, kink_F for F in
                            (pauli, weights, stab3, d4, d8, gain4, gain8),
                            dist_<line>
    <tag>_rate_panels.png   row 1 rate, row 2 |grad|
    <tag>_rate_kinks.png    d mu/d d, d mu/d w, slope jump
    <tag>_rate_predict.png  gain, slope jump of the gain, slope jump of d8,
                            asymmetry -- with the predicted lines
and printed: ranges, warm-stage gain, the line tests, the asymmetry, the
largest slope jumps.

Driver queries (print and exit):  --count, --warm_count PASS (as rydberg_rate_collect)

Usage:
    python scripts/hcb_rate_collect.py
    python scripts/hcb_rate_collect.py --out_root results_rate_hcb/_smoke_<tag>
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import MODELS, MODEL_HCB_G                   # noqa: E402
from framability_rate_global import frame_rate_value                       # noqa: E402
import rate_complex_worker as rcw                                          # noqa: E402
from rydberg_rate_worker import D_EXTS, model_dir                          # noqa: E402
from rydberg_rate_collect import (SCALARS, FRAME_PANELS, read_model,       # noqa: E402
                                  derivatives, count_cold, count_warm, _panel, _max)
import hcb_predict as hp                                                   # noqa: E402
import hcb_meanfield as hm                                                 # noqa: E402

DEFAULT_MODELS = tuple(MODEL_HCB_G)            # ('hcb_g01',)
LINES = ('zero', 'ellipse', 'arch', 'tongue', 'lobe')
LINE_STYLE = {'zero': dict(color='k', ls=':', lw=0.8),
              'ellipse': dict(color='w', ls='-', lw=1.4),
              'arch': dict(color='c', ls='--', lw=1.0),
              'tongue': dict(color='r', ls='-', lw=1.0),
              'lobe': dict(color='m', ls='-', lw=1.0)}
# particle-hole rotation (pi about x) on Pauli coefficient rows (I, X, Y, Z)
PH = np.diag([1.0, 1.0, -1.0, -1.0])
GAIN_PANELS = (('gain4', r'gain $d_{\rm ext}=4$', 'gain_4'),
               ('gain8', r'gain $d_{\rm ext}=8$', 'gain_8'))


# ---------------------------------------------------------------------------
#  Predicted lines
# ---------------------------------------------------------------------------
def predicted_lines(p1, p2, gval: float, args) -> dict:
    """{name: (n, 2) array of (d, w) points on the line} inside the map, and
    under 'bistable' / 'staggered' the fine-grid points of the mean-field
    bistable region / of the finite-wavevector instability of a uniform state."""
    lo1, hi1, lo2, hi2 = float(p1[0]), float(p1[-1]), float(p2[0]), float(p2[-1])
    out = {}
    w = np.linspace(lo2, hi2, 801)
    out['zero'] = np.column_stack([np.zeros_like(w), w])
    t = np.linspace(0.0, np.pi, 1601)
    e = np.column_stack([np.cos(t), np.sqrt(2.0) * np.sin(t)])
    out['ellipse'] = e[(e[:, 0] >= lo1) & (e[:, 0] <= hi1) & (e[:, 1] >= lo2) & (e[:, 1] <= hi2)]
    # fine grid: oscillation-bound kinks and the mean-field bistable region
    f = args.fine_step
    ds = np.round(np.arange(lo1, hi1 + 1e-9, f), 10)
    ws = np.round(np.arange(lo2, hi2 + 1e-9, f), 10)
    B = np.full((len(ds), len(ws)), np.nan)
    bi = np.zeros(B.shape, bool)
    stg = np.zeros(B.shape, bool)
    etas = np.linspace(-1.0, 1.0, args.n_eta)
    for i, d in enumerate(ds):
        for j, wv in enumerate(ws):
            ev = np.linalg.eigvals(hp.bond_lindbladian(float(d), float(wv), gval))
            B[i, j] = hp.oscillation_bound(ev, args.n_frame)
            bi[i, j] = len(hp.mean_field_roots(float(d), float(wv), gval)) >= 3
            stg[i, j] = any(r[1] < 1e-7 < r[2]             # uniformly stable, unstable at some k
                            for r in hm.stability_point(float(d), float(wv), gval, etas))
    Jd, Jw = hp.slope_jumps(B, f)
    K = np.fmax(np.nan_to_num(Jd), np.nan_to_num(Jw))
    D, W = np.meshgrid(ds, ws, indexing='ij')
    hit = K > args.arch_jump
    out['arch'] = np.column_stack([D[hit], W[hit]])
    for line, region, R in (('tongue', 'bistable', bi), ('lobe', 'staggered', stg)):
        edge = np.zeros(R.shape, bool)              # cells of the region with a neighbour outside
        edge[1:, :] |= R[1:, :] & ~R[:-1, :]
        edge[:-1, :] |= R[:-1, :] & ~R[1:, :]
        edge[:, 1:] |= R[:, 1:] & ~R[:, :-1]
        edge[:, :-1] |= R[:, :-1] & ~R[:, 1:]
        out[line] = np.column_stack([D[edge], W[edge]])
        out[region] = np.column_stack([D[R], W[R]])
    return out


def distance(p1, p2, pts: np.ndarray) -> np.ndarray:
    """Euclidean distance of every grid point (d, w) to the point set; nan if empty."""
    X, Y = np.meshgrid(p1, p2, indexing='ij')
    if not len(pts):
        return np.full(X.shape, np.nan)
    G = np.column_stack([X.ravel(), Y.ravel()])
    out = np.empty(len(G))
    for k in range(0, len(G), 256):                 # blocks keep the memory small
        diff = G[k:k + 256, None, :] - pts[None, :, :]
        out[k:k + 256] = np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)
    return out.reshape(X.shape)


# ---------------------------------------------------------------------------
#  Asymmetry and cross-evaluation
# ---------------------------------------------------------------------------
def mirror_ok(p1) -> bool:
    return bool(np.allclose(p1, -p1[::-1], atol=1e-9))


def cross_evaluate(model: str, g: dict, args) -> None:
    """cross_<m>[ix, iy]: rate at (d, w) of the particle-hole image of the best
    frame stored at (-d, w); nan where there is no frame or no time left."""
    p1, p2 = g['p1'], g['p2']
    folder = model_dir(args.out_root, model, args.stride)
    t_end = time.time() + args.cross_seconds
    for m in D_EXTS:
        g[f'cross_{m}'] = np.full((len(p1), len(p2)), np.nan)
    if args.no_cross or not mirror_ok(p1):
        return
    n_done = n_skip = 0
    for m in sorted(D_EXTS, reverse=True):          # the largest frames first
        for ix in range(len(p1)):
            for iy in range(len(p2)):
                if time.time() > t_end:
                    n_skip += 1
                    continue
                S = rcw.best_in(folder, len(p1) - 1 - ix, iy, m)[1]
                if S is None:
                    continue
                A = rcw.generator(model, float(p1[ix]), float(p2[iy]))
                try:
                    g[f'cross_{m}'][ix, iy] = frame_rate_value(PH @ np.asarray(S), A)
                    n_done += 1
                except Exception as e:                      # noqa: BLE001
                    print(f'  cross-evaluation failed at ({ix},{iy}) d{m}: {e}')
    print(f'{model}: cross-evaluation: {n_done} frame(s) evaluated'
          + (f', {n_skip} skipped (--cross_seconds {args.cross_seconds:g} used up)' if n_skip else ''))


def add_asymmetry(g: dict) -> None:
    ok = mirror_ok(g['p1'])
    for m in D_EXTS:
        P = g[f'rate_{m}']
        g[f'gain_{m}'] = g['rate_weights'] - P
        g[f'best_{m}'] = np.fmin(P, g[f'cross_{m}'])
        g[f'asym_{m}'] = P - P[::-1, :] if ok else np.full(P.shape, np.nan)
        g[f'asym_best_{m}'] = (g[f'best_{m}'] - g[f'best_{m}'][::-1, :] if ok
                               else np.full(P.shape, np.nan))


# ---------------------------------------------------------------------------
#  Figures
# ---------------------------------------------------------------------------
def _overlay(ax, lines: dict, p1, p2) -> None:
    for name in LINES:
        pts = lines.get(name)
        if pts is None or not len(pts):
            continue
        st = LINE_STYLE[name]
        if name in ('zero', 'ellipse'):
            ax.plot(pts[:, 0], pts[:, 1], **st)
        else:                                       # point clouds from the fine grid
            ax.plot(pts[:, 0], pts[:, 1], ls='none', marker='.', ms=1.2, color=st['color'])
    ax.set_xlim(p1[0], p1[-1])
    ax.set_ylim(p2[0], p2[-1])


def _figure(model: str, g: dict, lines: dict, cols: list, rows: list, path: Path,
            title: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    spec = MODELS[model]
    p1, p2 = g['p1'], g['p2']
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(4.1 * len(cols), 3.1 * len(rows)),
                            sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    for r, (row_label, pick, cmap, sym, vmin) in enumerate(rows):
        for c, (key, name, arr) in enumerate(cols):
            ax = axs[r, c]
            _panel(fig, ax, p1, p2, pick(key, arr), cmap=cmap, sym=sym, vmin=vmin)
            _overlay(ax, lines, p1, p2)
            if r == 0:
                ax.set_title(name, fontsize=10)
            if r == len(rows) - 1:
                ax.set_xlabel(spec.p1_label)
            if c == 0:
                ax.set_ylabel(f'{row_label}\n{spec.p2_label}')
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot(model: str, g: dict, der: dict, lines: dict, tag: str, out_root: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    gval = MODEL_HCB_G[model]
    head = (f'hard-core driven-dissipative Bose-Hubbard, $\\gamma/zJ$ = {gval:g} (any lattice); '
            'white: level-crossing ellipse, cyan: oscillation-bound kinks, '
            'red: mean-field bistable region, magenta: mean-field staggered phase, '
            'dotted: $\\Delta$ = 0')
    rate = lambda key, arr: g[arr]                              # noqa: E731
    pick = lambda what: (lambda key, arr: der[key][what])       # noqa: E731
    cols = list(FRAME_PANELS)
    _figure(model, g, lines, cols,
            [(r'rate $\mu$', rate, 'viridis', False, None),
             (r'$|\nabla\mu|$', pick('grad_abs'), 'magma', False, 0.0)],
            out_root / f'{tag}_rate_panels.png', head)
    _figure(model, g, lines, cols,
            [(r'$\partial\mu/\partial(\Delta/zJ)$', pick('grad_x'), 'RdBu_r', True, None),
             (r'$\partial\mu/\partial(\Omega/zJ)$', pick('grad_y'), 'RdBu_r', True, None),
             ('slope jump', pick('kink'), 'magma', False, 0.0)],
            out_root / f'{tag}_rate_kinks.png',
            head + '\nbottom row: jump of the slope across each point (a kink line shows as a ridge)')
    # prediction figure: gain, its slope jump, slope jump of d8, asymmetry
    spec = MODELS[model]
    p1, p2 = g['p1'], g['p2']
    m = max(D_EXTS)
    panels = [(g[f'gain_{m}'], f'gain over rescaled Pauli, d{m}', 'viridis', False, 0.0),
              (der[f'gain{m}']['kink'], f'slope jump of the gain, d{m} (non-Pauli kinks)',
               'magma', False, 0.0),
              (der[f'd{m}']['kink'], f'slope jump of the rate, d{m}', 'magma', False, 0.0),
              (g[f'asym_{m}'], rf'asymmetry $\mu(\Delta)-\mu(-\Delta)$, d{m}', 'RdBu_r', True, None)]
    fig, axs = plt.subplots(1, 4, figsize=(18, 3.9), sharex=True, sharey=True,
                            constrained_layout=True)
    for ax, (F, name, cmap, sym, vmin) in zip(axs, panels):
        _panel(fig, ax, p1, p2, F, cmap=cmap, sym=sym, vmin=vmin)
        _overlay(ax, lines, p1, p2)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel(spec.p1_label)
    axs[0].set_ylabel(spec.p2_label)
    fig.suptitle(head, fontsize=10)
    fig.savefig(out_root / f'{tag}_rate_predict.png', dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Report
# ---------------------------------------------------------------------------
def _stats(v: np.ndarray):
    return (float(np.median(v)), float(np.percentile(v, 90))) if v.size else (np.nan, np.nan)


def line_tests(g: dict, der: dict, dist: dict, args) -> dict:
    """Slope jump on each predicted line against the rest of the map."""
    p1 = g['p1']
    h = float(p1[1] - p1[0]) if len(p1) > 1 else 1.0
    keys = ['weights'] + [f'd{m}' for m in D_EXTS] + [f'gain{m}' for m in D_EXTS]
    res = {}
    print(f'slope jump on the predicted lines (within {args.near:g} grid steps) vs off them; '
          f'ON = median on >= {args.ratio:g} x median off, >= 90th pct off, >= {args.min_jump:g}')
    for name in LINES:
        near = np.isfinite(dist[name]) & (dist[name] <= args.near * h)
        print(f'  line {name}: {int(near.sum())} grid points')
        for key in keys:
            K = der[key]['kink']
            on, off = K[near & np.isfinite(K)], K[~near & np.isfinite(K)]
            if not (on.size and off.size):
                continue
            (m_on, q_on), (m_off, q_off) = _stats(on), _stats(off)
            on_line = m_on >= max(args.ratio * m_off, q_off, args.min_jump)
            res[(name, key)] = on_line
            print(f'    {key:8s} median on {m_on:.4f}, off {m_off:.4f}; '
                  f'90th pct on {q_on:.4f}, off {q_off:.4f}'
                  + ('   <-- ON the line' if on_line else ''))
    return res


def report(model: str, g: dict, der: dict, lines: dict, dist: dict, args) -> None:
    p1, p2 = g['p1'], g['p2']
    gval = MODEL_HCB_G[model]
    print(f'\n{model} (g = gamma/zJ = {gval:g}): ranges')
    for key, name, arr in FRAME_PANELS:
        P = g[arr]
        if np.isfinite(P).any():
            print(f'  {key:8s} rate {np.nanmin(P):8.4f} .. {np.nanmax(P):8.4f}   '
                  f'|grad| max {_max(der[key]["grad_abs"]):7.3f}   '
                  f'slope jump max {_max(der[key]["kink"]):7.3f}   '
                  f'({int(np.isnan(P).sum())} points missing)')
        else:
            print(f'  {key:8s} no data')
    noise = {}
    for m in D_EXTS:
        drop = g[f'cold_{m}'] - g[f'rate_{m}']
        ok = np.isfinite(drop)
        noise[m] = float(drop[ok].mean()) if ok.any() else np.nan
        if ok.any():
            print(f'  warm stage, d{m}: {int((drop[ok] > 1e-6).sum())} points lowered, '
                  f'largest drop {drop[ok].max():.4f}, mean drop {noise[m]:.4f}')
        gain = g[f'gain_{m}']
        if np.isfinite(gain).any():
            print(f'  gain over rescaled Pauli, d{m}: max {np.nanmax(gain):.4f}, '
                  f'{int((gain > 0.01).sum())} points above 0.01')
    a = np.abs(g['rate_weights'] - g['rate_weights'][::-1, :]) if mirror_ok(p1) else None
    if a is not None and np.isfinite(a).any() and np.nanmax(a) > 1e-6:
        print(f'  WARNING: rescaled Pauli breaks d <-> -d by {np.nanmax(a):.2e} (expected 0)')

    print(f'{model}: predicted lines')
    line_tests(g, der, dist, args)

    print(f'{model}: asymmetry mu(d, w) - mu(-d, w)')
    h = float(p1[1] - p1[0]) if len(p1) > 1 else 1.0
    regions = [(name, np.isfinite(dist[key]) & (dist[key] <= h), side)
               for name, key, side in (('tongue', 'bistable', 'bistable'),
                                       ('staggered', 'staggered', 'staggered'))]
    for m in D_EXTS:
        A = g[f'asym_{m}']
        if not np.isfinite(A).any():
            print(f'  d{m}: no mirror pairs')
            continue
        print(f'  d{m}: mean |asym| {np.nanmean(np.abs(A)):.4f}, max {np.nanmax(np.abs(A)):.4f} '
              f'(noise scale = mean warm drop {noise[m]:.4f})')
        K = der[f'gain{m}']['kink']
        for name, reg, side in regions:
            t = A[reg & np.isfinite(A)]
            if t.size:
                print(f'       {name} region ({t.size} points): mean asym {t.mean():+.4f}, '
                      f'median {np.median(t):+.4f}  (negative: lower rate on the {side} side)')
            kt, km = K[reg & np.isfinite(K)], K[::-1, :][reg & np.isfinite(K[::-1, :])]
            if kt.size and km.size:
                print(f'       slope jump of the gain: {name} region median {np.median(kt):.4f}, '
                      f'its mirror image {np.median(km):.4f}')
        C = g[f'cross_{m}']
        ok = np.isfinite(C) & np.isfinite(g[f'rate_{m}'])
        if ok.any():
            better = ok & (C < g[f'rate_{m}'] - 1e-6)
            imp = (g[f'rate_{m}'] - C)[better]
            worse = (C - g[f'rate_{m}'])[ok & ~better]
            print(f'       cross-evaluation: mirrored frame beats the own frame at '
                  f'{int(better.sum())} of {int(ok.sum())} points'
                  + (f' (by up to {imp.max():.4f})' if imp.size else '')
                  + (f'; elsewhere it is worse by {np.median(worse):.4f} (median)' if worse.size else ''))
            Ab = g[f'asym_best_{m}']
            if np.isfinite(Ab).any():
                print(f'       after min(own, cross): mean |asym| {np.nanmean(np.abs(Ab)):.4f}, '
                      f'max {np.nanmax(np.abs(Ab)):.4f}')

    print(f'{model}: largest slope jumps (d, w: jump; along d, along w)')
    for key in [k for k, _, _ in FRAME_PANELS] + [k for k, _, _ in GAIN_PANELS]:
        K = der[key]['kink']
        if not np.isfinite(K).any():
            continue
        order = np.argsort(np.where(np.isfinite(K), K, -np.inf), axis=None)[::-1][:args.n_top]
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
    p.add_argument('--out_root', default='results_rate_hcb')
    p.add_argument('--models', nargs='+', default=list(DEFAULT_MODELS))
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--n_top', type=int, default=6, help='slope jumps printed per map')
    p.add_argument('--near', type=float, default=0.6,
                   help="'on the line' = within this many grid steps")
    p.add_argument('--ratio', type=float, default=3.0,
                   help='median slope jump on / off a line that counts as a kink on it')
    p.add_argument('--min_jump', type=float, default=0.02,
                   help='smallest median slope jump on a line that counts')
    p.add_argument('--n_frame', type=int, default=8, help='N of the oscillation bound')
    p.add_argument('--arch_jump', type=float, default=0.05,
                   help='slope jump of the oscillation bound that marks its kink line')
    p.add_argument('--fine_step', type=float, default=0.02,
                   help='grid of the oscillation-bound and mean-field lines')
    p.add_argument('--n_eta', type=int, default=81,
                   help='wavevector factors of the mean-field stability test')
    p.add_argument('--no_cross', action='store_true', help='skip the cross-evaluation')
    p.add_argument('--cross_seconds', type=float, default=600.0)
    p.add_argument('--count', action='store_true')
    p.add_argument('--warm_count', type=int, metavar='PASS')
    args = p.parse_args()
    for mdl in args.models:
        if mdl not in MODEL_HCB_G:
            sys.exit(f'{mdl!r} is not a hard-core Bose-Hubbard model ({", ".join(MODEL_HCB_G)})')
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
        gval = MODEL_HCB_G[model]
        cross_evaluate(model, g, args)
        add_asymmetry(g)
        lines = predicted_lines(g['p1'], g['p2'], gval, args)
        dist = {name: distance(g['p1'], g['p2'], pts) for name, pts in lines.items()}
        panels = list(FRAME_PANELS) + list(GAIN_PANELS)
        der = {key: derivatives(g[arr], g['p1'], g['p2']) for key, _, arr in panels}
        tag = f'{model}_s{args.stride}'
        out = {'d_vals': g['p1'], 'w_vals': g['p2'], 'g': gval, 'stride': args.stride}
        for k in SCALARS:
            out[k] = g[k]
        for m in D_EXTS:
            for k in ('rate', 'cold', 'label', 'gain', 'asym', 'cross', 'best', 'asym_best'):
                out[f'{k}_{m}'] = g[f'{k}_{m}']
        for key, _, _ in panels:
            for what in ('grad_x', 'grad_y', 'grad_abs', 'kink'):
                out[f'{what}_{key}'] = der[key][what]
        for name in dist:
            out[f'dist_{name}'] = dist[name]
        root = Path(args.out_root)
        np.savez(root / f'{tag}_rate_panels.npz', **out)
        plot(model, g, der, lines, tag, root)
        print(f'wrote {root}/{tag}_rate_panels.{{npz,png}}, {tag}_rate_kinks.png, '
              f'{tag}_rate_predict.png')
        report(model, g, der, lines, dist, args)
    if not found:
        sys.exit(f'no hard-core Bose-Hubbard results under {args.out_root}')


if __name__ == '__main__':
    main()

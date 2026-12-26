"""
Independent checks of the hard-core driven-dissipative Bose-Hubbard lattice,
made BEFORE any optimised rate (tests A1-A3 of 2026-12-26).  They ask whether
anything physical happens on the candidate kink lines of scripts/hcb_predict.py
(the bond level-crossing ellipse d^2 + w^2/2 = 1 above all).

Units zJ = 1:  d = Delta/zJ, w = Omega/zJ, g = gamma/zJ.  Product-state
(Gutzwiller) equations for psi_i = <b_i> and m_i = <Z_i> = 1 - 2 n_i, with
Phi_i = (1/z) sum_{j nn i} psi_j:

    d psi_i / dt = (i d - g/2) psi_i + i m_i (Phi_i - w/2)
    d m_i  / dt = 4 Im(psi_i^* Phi_i) + 2 w Im psi_i + g (1 - m_i)

Uniform steady states: m (D + w^2/2) = D, D = (d + m)^2 + g^2/4
(hcb_predict.mean_field_roots), psi = m (w/2) / (d + m + i g/2).

A1  stability   A perturbation at wavevector k enters only through
                eta = gamma_k = (1/z) sum_delta cos(k delta), which fills
                [-1, 1] on a hypercubic lattice (eta = 1 uniform, eta = -1
                staggered).  3 x 3 Jacobian in (Re psi, Im psi, m):
                    [ -g/2          -d - m eta           -y      ]
                    [ d + m eta     -g/2                 x - w/2 ]
                    [ 4 y (1-eta)   4 x (eta-1) + 2 w    -g      ]
                Stored per uniform root: largest growth rate at eta = 1, the
                largest over eta < 1, the eta where it is reached and the
                frequency |Im| there (0 = static order, > 0 = oscillation).
A2  sublattice  The same equations on two sublattices (Phi_A = psi_B,
                Phi_B = psi_A), integrated in time (RK4, all grid points at
                once) from several starts; time-averaged stagger
                |psi_A - psi_B| and oscillation amplitude over the last part.
                Sees only eta = +-1: an instability at -1 < eta < 1 needs a
                larger cell.
A3  patch       Rings of N = 2, 4, 6, 8 sites (z = 2, J = 1/2), Hamiltonian
                only.  The bond ellipse is where the HIGHEST level of the
                bond Hamiltonian changes from a driven symmetric state to the
                dark antisymmetric one.  Stored: highest level in the
                momentum-0 and momentum-pi sectors, and whether the overall
                highest level lies in another sector.  Product-state
                (classical) version of the same change: staggered canting of
                the highest state inside d^2 + w^2/4 = 1.

Outputs (--out_root, default results_hcb_predict/):
    hcb_meanfield_g<g>.npz / .png      A1 + A2
    hcb_patch.npz / .png               A3 (g-independent)

Usage:
    python scripts/hcb_meanfield.py                      # all stages, g = 0.1, 0.25, 1
    python scripts/hcb_meanfield.py --stage stability --g 0.1
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hcb_predict as hp                                                    # noqa: E402


# ---------------------------------------------------------------------------
#  A1: uniform steady states and their stability at every wavevector
# ---------------------------------------------------------------------------
def uniform_states(d: float, w: float, g: float):
    """(m, psi) of every uniform steady state, sorted by m (dense branch first)."""
    m = hp.mean_field_roots(d, w, g)
    psi = m * (w / 2) / ((d + m) + 0.5j * g)
    return m, psi


def jacobian(d, w, g, x, y, m, eta):
    """Jacobian of the product-state equations at a uniform state, for an array of eta."""
    eta = np.asarray(eta, dtype=float)
    J = np.zeros(eta.shape + (3, 3))
    J[..., 0, 0] = -g / 2
    J[..., 0, 1] = -d - m * eta
    J[..., 0, 2] = -y
    J[..., 1, 0] = d + m * eta
    J[..., 1, 1] = -g / 2
    J[..., 1, 2] = x - w / 2
    J[..., 2, 0] = 4 * y * (1 - eta)
    J[..., 2, 1] = 4 * x * (eta - 1) + 2 * w
    J[..., 2, 2] = -g
    return J


def stability_point(d, w, g, etas):
    """Per uniform root: (m, growth at eta = 1, largest growth over eta < 1,
    eta there, |Im| there, growth at eta = -1)."""
    out = []
    ms, psis = uniform_states(d, w, g)
    for m, psi in zip(ms, psis):
        ev = np.linalg.eigvals(jacobian(d, w, g, psi.real, psi.imag, m, etas))
        k = np.argmax(ev.real, axis=1)
        top = ev[np.arange(len(etas)), k]
        uni = float(top[-1].real)                      # etas[-1] = 1
        j = int(np.argmax(top[:-1].real))
        out.append((float(m), uni, float(top[j].real), float(etas[j]),
                    float(abs(top[j].imag)), float(top[0].real)))
    return out


def stage_stability(g: float, ds, ws, args) -> dict:
    etas = np.linspace(-1.0, 1.0, args.n_eta)
    shape = (len(ds), len(ws))
    keys = ('m', 'grow_uni', 'grow_k', 'eta_star', 'freq_star', 'grow_stag')
    R = {k: np.full(shape + (3,), np.nan) for k in keys}
    n_roots = np.zeros(shape, dtype=int)
    for i, d in enumerate(ds):
        for j, w in enumerate(ws):
            res = stability_point(float(d), float(w), g, etas)
            n_roots[i, j] = len(res)
            for r, vals in enumerate(res[:3]):
                for k, v in zip(keys, vals):
                    R[k][i, j, r] = v
    # a branch is a candidate steady state if it is stable against uniform perturbations
    ok = R['grow_uni'] < args.tol
    unstable_k = ok & (R['grow_k'] > args.tol)
    n_ok = ok.sum(axis=2)
    out = {f'st_{k}': v for k, v in R.items()}
    out.update(st_n_roots=n_roots, st_n_uniform_stable=n_ok,
               st_any_unstable=unstable_k.any(axis=2),
               st_all_unstable=(n_ok > 0) & (unstable_k.sum(axis=2) == n_ok),
               st_none_stable=(n_ok == 0), etas=etas)
    # the growth rate / eta / frequency of the most unstable candidate branch
    g_k = np.where(ok, R['grow_k'], -np.inf)
    r_star = np.argmax(g_k, axis=2)
    ii, jj = np.indices(shape)
    out['st_grow'] = np.where(n_ok > 0, R['grow_k'][ii, jj, r_star], np.nan)
    out['st_eta'] = np.where(n_ok > 0, R['eta_star'][ii, jj, r_star], np.nan)
    out['st_freq'] = np.where(n_ok > 0, R['freq_star'][ii, jj, r_star], np.nan)
    return out


# ---------------------------------------------------------------------------
#  A2: two-sublattice dynamics
# ---------------------------------------------------------------------------
def rhs2(S, d, w, g):
    """S[:, (xA, yA, mA, xB, yB, mB)]; Phi_A = psi_B and Phi_B = psi_A."""
    xa, ya, ma, xb, yb, mb = (S[:, k] for k in range(6))
    F = np.empty_like(S)
    F[:, 0] = -d * ya - 0.5 * g * xa - ma * yb
    F[:, 1] = d * xa - 0.5 * g * ya + ma * (xb - 0.5 * w)
    F[:, 2] = 4 * (xa * yb - ya * xb) + 2 * w * ya + g * (1 - ma)
    F[:, 3] = -d * yb - 0.5 * g * xb - mb * ya
    F[:, 4] = d * xb - 0.5 * g * yb + mb * (xa - 0.5 * w)
    F[:, 5] = 4 * (xb * ya - yb * xa) + 2 * w * yb + g * (1 - mb)
    return F


def starts(d, w, g, kick):
    """Four starts per point: vacuum, dense uniform branch, dilute uniform
    branch (each with a staggered kick), and a strongly staggered state."""
    out = []
    ms, psis = uniform_states(d, w, g)
    out.append([kick, kick, 1.0 - 4 * kick ** 2, -kick, -kick, 1.0 - 4 * kick ** 2])
    for r in (0, -1):
        if len(ms):
            x, y, m = psis[r].real, psis[r].imag, ms[r]
        else:
            x, y, m = 0.0, 0.0, 1.0
        out.append([x + kick, y + kick, m, x - kick, y - kick, m])
    out.append([0.0, 0.35, 0.3, 0.0, -0.35, 0.3])
    return out


def stage_sublattice(g: float, ds, ws, args) -> dict:
    shape = (len(ds), len(ws))
    n_start = 4
    D = np.repeat(np.repeat(ds[:, None], len(ws), axis=1).ravel(), n_start)
    W = np.repeat(np.repeat(ws[None, :], len(ds), axis=0).ravel(), n_start)
    S = np.array([s for d in ds for w in ws for s in starts(float(d), float(w), g, args.kick)])
    t_end = max(args.t_min, args.t_relax / g)
    dt = args.dt
    n_step = int(round(t_end / dt))
    n_win = int(round(args.window * n_step))
    acc1 = np.zeros_like(S)
    acc2 = np.zeros_like(S)
    stag = np.zeros(S.shape[0])
    t0 = time.time()
    for it in range(n_step):
        k1 = rhs2(S, D, W, g)
        k2 = rhs2(S + 0.5 * dt * k1, D, W, g)
        k3 = rhs2(S + 0.5 * dt * k2, D, W, g)
        k4 = rhs2(S + dt * k3, D, W, g)
        S = S + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        if it >= n_step - n_win:
            acc1 += S
            acc2 += S * S
            stag += np.hypot(S[:, 0] - S[:, 3], S[:, 1] - S[:, 4])
    mean = acc1 / n_win
    std = np.sqrt(np.maximum(acc2 / n_win - mean ** 2, 0.0)).max(axis=1)
    stag /= n_win
    bad = ~np.isfinite(S).all(axis=1)
    print(f'  two-sublattice dynamics: {S.shape[0]} trajectories to t = {t_end:g} '
          f'(dt = {dt:g}) in {time.time() - t0:.0f} s; non-finite: {int(bad.sum())}')
    sh = shape + (n_start,)
    stag, std, bad = stag.reshape(sh), std.reshape(sh), bad.reshape(sh)
    mean = mean.reshape(sh + (6,))
    return {'sub_stagger': stag, 'sub_osc': std, 'sub_mean': mean, 'sub_bad': bad,
            'sub_stagger_max': np.nanmax(stag, axis=2), 'sub_osc_max': np.nanmax(std, axis=2),
            'sub_stagger_min': np.nanmin(stag, axis=2), 'sub_osc_min': np.nanmin(std, axis=2),
            'sub_t_end': t_end}


# ---------------------------------------------------------------------------
#  A3: ring Hamiltonians
# ---------------------------------------------------------------------------
_X = np.array([[0, 1], [1, 0]], dtype=float)
_Z = np.array([[1, 0], [0, -1]], dtype=float)
_SM = np.array([[0, 1], [0, 0]], dtype=float)          # b = |0><1|
_NN = np.array([[0, 0], [0, 1]], dtype=float)          # n = |1><1|


def _site(op, k, n):
    out = np.array([[1.0]])
    for s in range(n):
        out = np.kron(out, op if s == k else np.eye(2))
    return out


def ring_parts(n: int):
    """(hopping, number, drive) of the n-ring in units zJ = 1 (z = 2, J = 1/2);
    n = 2 is the doubled bond, i.e. z times the bond Hamiltonian."""
    hop = np.zeros((2 ** n, 2 ** n))
    for k in range(n):
        b1, b2 = _site(_SM, k, n), _site(_SM, (k + 1) % n, n)
        hop += -0.5 * (b1.T @ b2 + b2.T @ b1)
    num = sum(_site(_NN, k, n) for k in range(n))
    drv = sum(_site(_X, k, n) for k in range(n))
    return hop, num, drv


def translation(n: int) -> np.ndarray:
    T = np.zeros((2 ** n, 2 ** n))
    for s in range(2 ** n):
        bits = [(s >> (n - 1 - k)) & 1 for k in range(n)]
        bits = bits[-1:] + bits[:-1]
        t = 0
        for b in bits:
            t = (t << 1) | b
        T[t, s] = 1.0
    return T


def sector_basis(T: np.ndarray, n: int, sign: int) -> np.ndarray:
    """Orthonormal basis of the translation eigenspace +1 (momentum 0) or -1 (pi)."""
    P = np.zeros_like(T)
    Tk = np.eye(T.shape[0])
    for k in range(n):
        P += (sign ** k) * Tk
        Tk = T @ Tk
    P /= n
    val, vec = np.linalg.eigh(0.5 * (P + P.T))
    return vec[:, val > 0.5]


def stage_patch(ds, ws, args) -> dict:
    out = {}
    for n in args.rings:
        hop, num, drv = ring_parts(n)
        T = translation(n)
        B0, Bp = sector_basis(T, n, +1), sector_basis(T, n, -1)
        parts0 = [B0.T @ M @ B0 for M in (hop, num, drv)]
        partsp = [Bp.T @ M @ Bp for M in (hop, num, drv)]
        e0 = np.empty((len(ds), len(ws)))
        ep = np.empty_like(e0)
        ea = np.empty_like(e0)
        t0 = time.time()
        for i, d in enumerate(ds):
            for j, w in enumerate(ws):
                e0[i, j] = np.linalg.eigvalsh(parts0[0] - d * parts0[1] + 0.5 * w * parts0[2])[-1]
                ep[i, j] = np.linalg.eigvalsh(partsp[0] - d * partsp[1] + 0.5 * w * partsp[2])[-1]
                ea[i, j] = np.linalg.eigvalsh(hop - d * num + 0.5 * w * drv)[-1]
        out[f'ring{n}_top0'], out[f'ring{n}_toppi'], out[f'ring{n}_top'] = e0, ep, ea
        print(f'  ring N = {n}: sectors {B0.shape[1]} + {Bp.shape[1]} of {2 ** n} '
              f'in {time.time() - t0:.0f} s')
    return out


def crossing_w(ws, f):
    """First sign change of f(w) (linear interpolation); nan if none."""
    s = np.sign(f)
    k = np.nonzero(s[:-1] * s[1:] < 0)[0]
    if not len(k):
        return np.nan
    k = k[0]
    return ws[k] - f[k] * (ws[k + 1] - ws[k]) / (f[k + 1] - f[k])


# ---------------------------------------------------------------------------
#  Reports and figures
# ---------------------------------------------------------------------------
def line_distance(ds, ws, mask, curve):
    """Median |w - curve(d)| over the boundary cells of a boolean region (in w)."""
    dist = []
    for i, d in enumerate(ds):
        col = mask[i]
        k = np.nonzero(col[:-1] != col[1:])[0]
        c = curve(d)
        if len(k) and np.isfinite(c):
            dist.append(np.min(np.abs(0.5 * (ws[k] + ws[k + 1]) - c)))
    return (float(np.median(dist)), len(dist)) if dist else (np.nan, 0)


def ellipse_bond(d):
    return np.sqrt(2 * (1 - d * d)) if abs(d) < 1 else np.nan


def ellipse_classical(d):
    return 2 * np.sqrt(1 - d * d) if abs(d) < 1 else np.nan


def region_text(ds, ws, mask):
    if not mask.any():
        return 'none'
    dd, ww = np.meshgrid(ds, ws, indexing='ij')
    return (f'{mask.mean() * 100:.1f} % of the map, d in [{dd[mask].min():g}, {dd[mask].max():g}], '
            f'w in [{ww[mask].min():g}, {ww[mask].max():g}]')


def report_meanfield(o: dict, args) -> None:
    ds, ws, g = o['d_vals'], o['w_vals'], float(o['g'])
    print(f'\n=== mean field, g = {g:g}: {len(ds)} x {len(ws)} points ===')
    if 'st_grow' in o:
        print(f'uniform roots: ' + ', '.join(
            f'{k} ({np.mean(o["st_n_roots"] == k) * 100:.1f} %)'
            for k in sorted(np.unique(o['st_n_roots']))))
        print(f'no branch stable against uniform perturbations: '
              f'{region_text(ds, ws, o["st_none_stable"])}')
        print(f'finite-wavevector instability of SOME uniformly stable branch: '
              f'{region_text(ds, ws, o["st_any_unstable"])}')
        print(f'finite-wavevector instability of EVERY uniformly stable branch: '
              f'{region_text(ds, ws, o["st_all_unstable"])}')
        un = o['st_any_unstable']
        if un.any():
            eta, fr, gr = o['st_eta'][un], o['st_freq'][un], o['st_grow'][un]
            print(f'  growth rate up to {gr.max():.4f}; most unstable eta: '
                  f'median {np.median(eta):.2f}, range [{eta.min():.2f}, {eta.max():.2f}], '
                  f'eta = -1 in {np.mean(eta <= -1 + 1e-9) * 100:.0f} % of the points')
            print(f'  static (|Im| < 1e-6) in {np.mean(fr < 1e-6) * 100:.0f} %, oscillating in '
                  f'{np.mean(fr >= 1e-6) * 100:.0f} % (frequency up to {fr.max():.3f})')
            for name, curve in (('bond ellipse d^2 + w^2/2 = 1', ellipse_bond),
                                ('classical ellipse d^2 + w^2/4 = 1', ellipse_classical)):
                dist, n = line_distance(ds, ws, un, curve)
                print(f'  boundary of the unstable region vs {name}: median |w distance| '
                      f'{dist:.3f} over {n} columns (grid step {ws[1] - ws[0]:g})')
            inside = np.array([[d * d + w * w / 2 < 1 for w in ws] for d in ds])
            print(f'  unstable points inside the bond ellipse: {np.mean(inside[un]) * 100:.0f} %; '
                  f'bond-ellipse interior that is unstable: {np.mean(un[inside]) * 100:.0f} %')
            neg = np.array([[d < 0 for _ in ws] for d in ds])
            print(f'  unstable points at d < 0: {np.mean(neg[un]) * 100:.0f} %')
    if 'sub_stagger_max' in o:
        st, osc = o['sub_stagger_max'] > args.amp_tol, o['sub_osc_max'] > args.amp_tol
        st_all = o['sub_stagger_min'] > args.amp_tol
        print(f'two-sublattice dynamics (t = {float(o["sub_t_end"]):g}): staggered from SOME '
              f'start: {region_text(ds, ws, st)}')
        print(f'  staggered from EVERY start: {region_text(ds, ws, st_all)}')
        print(f'  still oscillating from some start: {region_text(ds, ws, osc)}')
        if st.any():
            print(f'  largest stagger |psi_A - psi_B| = {o["sub_stagger_max"].max():.3f}')
        if 'st_any_unstable' in o:
            pred = np.zeros_like(st)
            ok = o['st_grow_uni'] < args.tol
            pred = (ok & (o['st_grow_stag'] > args.tol)).any(axis=2)
            print(f'  agreement with A1 at eta = -1: linearly unstable {pred.sum()} points, '
                  f'staggered or oscillating in dynamics {(st | osc).sum()}, both '
                  f'{(pred & (st | osc)).sum()}; dynamics only (first-order region or other '
                  f'attractor) {((st | osc) & ~pred).sum()}')


def report_patch(o: dict, args) -> None:
    ds, ws = o['d_vals'], o['w_vals']
    print(f'\n=== ring Hamiltonians: highest level, momentum pi minus momentum 0 ===')
    print('w where the highest level changes sector (first sign change along w), '
          'vs bond ellipse sqrt(2(1-d^2)) and classical 2 sqrt(1-d^2):')
    cols = [d for d in (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9)
            if np.min(np.abs(ds - d)) < 1e-9]
    print('   d      ' + '  '.join(f'N={n:<5d}' for n in args.rings) + '  bond    classical')
    for d in cols:
        i = int(np.argmin(np.abs(ds - d)))
        row = []
        for n in args.rings:
            row.append(crossing_w(ws, o[f'ring{n}_toppi'][i] - o[f'ring{n}_top0'][i]))
        print(f'  {d:5.2f}   ' + '  '.join(f'{v:7.3f}' for v in row)
              + f'  {ellipse_bond(d):6.3f}  {ellipse_classical(d):6.3f}')
    for n in args.rings:
        other = o[f'ring{n}_top'] - np.maximum(o[f'ring{n}_top0'], o[f'ring{n}_toppi'])
        print(f'  N = {n}: highest level in a sector other than 0 or pi at '
              f'{np.mean(other > 1e-9) * 100:.1f} % of the points (max excess {other.max():.2e})')


def overlay(ax, ds):
    dd = np.linspace(-1, 1, 401)
    ax.plot(dd, np.sqrt(2 * (1 - dd ** 2)), color='w', lw=1.0)
    ax.plot(dd, 2 * np.sqrt(1 - dd ** 2), color='w', lw=1.0, ls='--')


def plot_meanfield(o: dict, args, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ds, ws, g = o['d_vals'], o['w_vals'], float(o['g'])
    ext = [ds[0], ds[-1], ws[0], ws[-1]]
    panels = []
    if 'st_grow' in o:
        un = o['st_any_unstable']
        panels += [
            (o['st_n_roots'].astype(float), 'uniform steady states (3 = bistable)', 'cividis'),
            (np.where(un, o['st_grow'], 0.0), 'largest growth rate at finite wavevector', 'magma'),
            (np.where(un, o['st_eta'], np.nan), r'most unstable $\gamma_k$ (-1 = staggered)', 'coolwarm'),
            (np.where(un, o['st_freq'], np.nan), 'frequency of the unstable mode (0 = static)', 'viridis'),
        ]
    if 'sub_stagger_max' in o:
        panels += [
            (o['sub_stagger_max'], r'two sublattices: stagger $|\psi_A-\psi_B|$, best start', 'magma'),
            (o['sub_stagger_min'], r'two sublattices: stagger, worst start', 'magma'),
            (o['sub_osc_max'], 'two sublattices: oscillation amplitude, largest', 'magma'),
            (o['sub_osc_min'], 'two sublattices: oscillation amplitude, smallest', 'magma'),
        ]
    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(19, 4.2 * nrow), sharex=True, sharey=True,
                             squeeze=False)
    for ax, (F, title, cmap) in zip(axes.ravel(), panels):
        im = ax.imshow(np.asarray(F, dtype=float).T, origin='lower', extent=ext, aspect='auto',
                       cmap=cmap, interpolation='nearest')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set_title(title, fontsize=10)
        ax.set_facecolor('0.6')
        overlay(ax, ds)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    for ax in axes[-1]:
        ax.set_xlabel(r'$\Delta/zJ$')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$\Omega/zJ$')
    fig.suptitle(rf'hard-core driven-dissipative Bose-Hubbard, $\gamma/zJ$ = {g:g}: product-state '
                 r'checks (white solid: bond ellipse $d^2+w^2/2=1$; dashed: classical '
                 r'$d^2+w^2/4=1$)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_patch(o: dict, args, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ds, ws = o['d_vals'], o['w_vals']
    ext = [ds[0], ds[-1], ws[0], ws[-1]]
    fig, axes = plt.subplots(1, len(args.rings), figsize=(4.8 * len(args.rings), 4.4),
                             sharex=True, sharey=True, squeeze=False)
    for ax, n in zip(axes.ravel(), args.rings):
        F = o[f'ring{n}_toppi'] - o[f'ring{n}_top0']
        v = np.nanmax(np.abs(F))
        im = ax.imshow(F.T, origin='lower', extent=ext, aspect='auto', cmap='coolwarm',
                       vmin=-v, vmax=v, interpolation='nearest')
        ax.contour(ds, ws, F.T, levels=[0.0], colors='k', linewidths=1.0)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set_title(rf'ring N = {n}: $E_{{top}}(\pi) - E_{{top}}(0)$', fontsize=10)
        dd = np.linspace(-1, 1, 401)
        ax.plot(dd, np.sqrt(2 * (1 - dd ** 2)), color='g', lw=1.0)
        ax.plot(dd, 2 * np.sqrt(1 - dd ** 2), color='g', lw=1.0, ls='--')
        ax.set_xlabel(r'$\Delta/zJ$')
    axes[0, 0].set_ylabel(r'$\Omega/zJ$')
    fig.suptitle('highest level of the ring Hamiltonian: momentum pi (red) or 0 (blue); black: '
                 'sector change; green solid: bond ellipse; dashed: classical', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['all', 'stability', 'sublattice', 'patch'], default='all')
    p.add_argument('--g', type=float, nargs='+', default=[0.1, 0.25, 1.0])
    p.add_argument('--d_min', type=float, default=-2.0)
    p.add_argument('--d_max', type=float, default=2.0)
    p.add_argument('--w_min', type=float, default=0.0)
    p.add_argument('--w_max', type=float, default=2.5)
    p.add_argument('--step', type=float, default=0.05)
    p.add_argument('--n_eta', type=int, default=201, help='A1: wavevector factors in [-1, 1]')
    p.add_argument('--tol', type=float, default=1e-7, help='A1: growth rate counted as unstable')
    p.add_argument('--dt', type=float, default=0.02, help='A2: RK4 step')
    p.add_argument('--t_min', type=float, default=400.0)
    p.add_argument('--t_relax', type=float, default=150.0, help='A2: run to t_relax / g')
    p.add_argument('--window', type=float, default=0.2, help='A2: last fraction that is averaged')
    p.add_argument('--kick', type=float, default=0.02, help='A2: staggered kick of the starts')
    p.add_argument('--amp_tol', type=float, default=1e-3,
                   help='A2: stagger / oscillation amplitude counted as non-zero')
    p.add_argument('--rings', type=int, nargs='+', default=[2, 4, 6, 8])
    p.add_argument('--out_root', default='results_hcb_predict')
    args = p.parse_args()

    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    ds = np.round(np.arange(args.d_min, args.d_max + 1e-9, args.step), 10)
    ws = np.round(np.arange(args.w_min, args.w_max + 1e-9, args.step), 10)

    if args.stage in ('all', 'stability', 'sublattice'):
        for g in args.g:
            o = {'d_vals': ds, 'w_vals': ws, 'g': float(g)}
            if args.stage in ('all', 'stability'):
                o.update(stage_stability(float(g), ds, ws, args))
            if args.stage in ('all', 'sublattice'):
                o.update(stage_sublattice(float(g), ds, ws, args))
            report_meanfield(o, args)
            tag = f'hcb_meanfield_g{g:g}'.replace('.', 'p')
            if args.stage != 'all':
                tag += f'_{args.stage}'
            np.savez(root / f'{tag}.npz', **o)
            plot_meanfield(o, args, root / f'{tag}.png')
            print(f'wrote {root / tag}.npz and .png')
    if args.stage in ('all', 'patch'):
        o = {'d_vals': ds, 'w_vals': ws}
        o.update(stage_patch(ds, ws, args))
        report_patch(o, args)
        np.savez(root / 'hcb_patch.npz', **o)
        plot_patch(o, args, root / 'hcb_patch.png')
        print(f'wrote {root / "hcb_patch"}.npz and .png')


if __name__ == '__main__':
    main()

"""
Exact steady state of small rings of the hard-core driven-dissipative
Bose-Hubbard model, across the candidate kink lines (test C1 of 2026-12-26,
run BEFORE any optimised rate).  Question: does the steady state change on the
ellipse d^2 + w^2/2 = 1 (exact factorising line of H, the predicted non-Pauli
kink line), or only at the mean-field staggered lobe (0 < d < 1, one-sided)?

Ring of N sites, z = 2, units zJ = 1:  J = 1/2, Delta = d, Omega = w,
gamma = g.
    H = -J sum (b_i^dag b_{i+1} + h.c.) - d sum n_i + (w/2) sum X_i,
    jumps sqrt(g) b_i.
The Lindbladian is split into momentum sectors of operator space (orbits of
the matrix units |a><b| under translation), so that N = 8 needs only one
8230-dimensional linear solve per point.

Per point:
    steady state (momentum-0 sector, trace 1) and from it
        n, <X>, <Y>, <Z>            single site
        cxx/cyy/czz_r               connected correlations at distance r
        sxx/syy/szz_pi              staggered structure factor sum_r (-1)^r C(r)
        neg_nn                      negativity of the nearest-neighbour pair
        entropy                     von Neumann entropy per site
        e_frac                      (<H> - E_min) / (E_max - E_min)
        p_top0, p_toppi             population of the highest level of H in the
                                    momentum-0 / momentum-pi sector
    spectrum (N <= --spec_max_n): slowest non-zero mode of every momentum
        sector: gap_m = -max Re, freq_m = |Im| there (m = 0 .. N/2).

Sets of points:
    map     (d, w) grid, --map_step, rings --map_rings
    cuts    w-cuts at d = +0.5, -0.5, 0 and d-cuts at w = 0.7, 1.2 (--cut_step,
            rings --cut_rings; --cut_step8 for N = 8)
Mirror cuts (d = +-0.5, and the two halves of the d-cuts) separate what
belongs to the ellipse (both signs of d) from what belongs to the lobe (d > 0).

Outputs (--out_root, default results_hcb_predict/):
    hcb_ring_g<g>.npz, hcb_ring_g<g>_map_N<n>.png, hcb_ring_g<g>_cuts.png

Usage:
    python scripts/hcb_ring_steady.py --selftest
    python scripts/hcb_ring_steady.py --g 0.1 --jobs 6
Small rings: set OPENBLAS_NUM_THREADS=1 (many processes, small matrices);
N = 8: one process with threads, e.g.
    python scripts/hcb_ring_steady.py --cut_rings 8 --map_rings --jobs8 1 --tag _N8
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hcb_meanfield as hm                                                  # noqa: E402

_Y = np.array([[0, -1j], [1j, 0]])
PAULI = {'x': hm._X.astype(complex), 'y': _Y, 'z': hm._Z.astype(complex)}
CUTS = (('w', 0.5), ('w', -0.5), ('w', 0.0), ('d', 0.7), ('d', 1.2))


# ---------------------------------------------------------------------------
#  Ring model in momentum sectors of operator space
# ---------------------------------------------------------------------------
class Ring:
    def __init__(self, n: int, spectral: bool):
        self.n, self.D = n, 2 ** n
        D = self.D
        hop, num, drv = hm.ring_parts(n)
        self.hop, self.num, self.drv = hop, num, drv
        I = sp.identity(D, format='csr')
        S = [sp.csr_matrix(M) for M in (hop, num, drv)]
        comm = [sp.kron(M, I, format='csr') - sp.kron(I, M.T, format='csr') for M in S]
        diss = -0.5 * (sp.kron(S[1], I, format='csr') + sp.kron(I, S[1], format='csr'))
        for k in range(n):
            b = sp.csr_matrix(hm._site(hm._SM, k, n))
            diss = diss + sp.kron(b, b, format='csr')
        # translation on |a><b|
        T = hm.translation(n)
        tperm = np.argmax(T, axis=0)                      # state s -> T s
        a, b = np.divmod(np.arange(D * D), D)
        perm = tperm[a] * D + tperm[b]
        sectors = range(n // 2 + 1) if spectral else (0,)
        self.sector = {}
        for m in sectors:
            V = self._basis(perm, m)
            Vh = V.conj().T.tocsr()
            ops = [(Vh @ (C @ V)).tocsr() for C in comm + [diss]]
            if V.shape[1] <= 3000:
                ops = [np.asarray(o.todense()) for o in ops]
            self.sector[m] = (V, ops)
        V0 = self.sector[0][0]
        self.trace_row = np.asarray(V0.conj().T @ np.eye(D).reshape(-1)).ravel()
        # observables
        self.site = {k: hm_site_c(P, 0, n) for k, P in PAULI.items()}
        self.pair = {(k, r): sp.csr_matrix(hm_site_c(P, 0, n) @ hm_site_c(P, r, n))
                     for k, P in PAULI.items() for r in range(1, n // 2 + 1)}
        self.site = {k: sp.csr_matrix(v) for k, v in self.site.items()}
        self.n0 = sp.csr_matrix(hm._site(hm._NN, 0, n))
        Tm = hm.translation(n)
        self.B0, self.Bpi = hm.sector_basis(Tm, n, +1), hm.sector_basis(Tm, n, -1)

    def _basis(self, perm, m: int):
        n, D2 = self.n, self.D ** 2
        seen = np.zeros(D2, bool)
        rows, cols, vals = [], [], []
        col = 0
        for r in range(D2):
            if seen[r]:
                continue
            orb = [r]
            seen[r] = True
            s = perm[r]
            while s != r:
                orb.append(s)
                seen[s] = True
                s = perm[s]
            ell = len(orb)
            if (m * ell) % n:
                continue
            ph = np.exp(-2j * np.pi * m * np.arange(ell) / n) / np.sqrt(ell)
            rows.extend(orb)
            cols.extend([col] * ell)
            vals.extend(ph)
            col += 1
        return sp.csr_matrix((vals, (rows, cols)), shape=(D2, col), dtype=complex)

    def lindbladian(self, m: int, d: float, w: float, g: float):
        c_hop, c_num, c_drv, diss = self.sector[m][1]
        return -1j * (c_hop - d * c_num + 0.5 * w * c_drv) + g * diss

    def hamiltonian(self, d: float, w: float) -> np.ndarray:
        return self.hop - d * self.num + 0.5 * w * self.drv

    def steady_state(self, d: float, w: float, g: float):
        L = self.lindbladian(0, d, w, g)
        rhs = np.zeros(L.shape[0], complex)
        rhs[0] = 1.0
        if sp.issparse(L) and L.shape[0] <= 12000:      # N = 8: a dense solve is 20 x faster
            L = np.asarray(L.todense())
        if sp.issparse(L):
            L = L.tolil()
            L[0, :] = self.trace_row.conj()[None, :]
            x = spla.spsolve(L.tocsc(), rhs)
        else:
            L = L.copy()
            L[0, :] = self.trace_row.conj()
            x = np.linalg.solve(L, rhs)
        rho = np.asarray(self.sector[0][0] @ x).reshape(self.D, self.D)
        return 0.5 * (rho + rho.conj().T)


def hm_site_c(op, k, n):
    out = np.array([[1.0 + 0j]])
    for s in range(n):
        out = np.kron(out, op if s == k else np.eye(2))
    return out


def expect(O, rho) -> float:
    return float(np.real(O.multiply(rho.T).sum()))


def observables(R: Ring, d: float, w: float, g: float, spectral: bool) -> dict:
    n, D = R.n, R.D
    rho = R.steady_state(d, w, g)
    out = {'trace_err': abs(np.trace(rho) - 1.0)}
    ev = np.linalg.eigvalsh(rho)
    out['min_eig'] = float(ev[0])
    p = ev[ev > 1e-14]
    out['entropy'] = float(-(p * np.log(p)).sum() / n)
    out['n'] = expect(R.n0, rho)
    one = {k: expect(R.site[k], rho) for k in PAULI}
    for k in PAULI:
        out[k] = one[k]
        s = 1.0 - one[k] ** 2
        for r in range(1, n // 2 + 1):
            c = expect(R.pair[(k, r)], rho) - one[k] ** 2
            out[f'c{k}{k}_{r}'] = c
            mult = 1 if r == n // 2 else 2
            s += mult * (-1) ** r * c
        out[f's{k}{k}_pi'] = s
    # nearest-neighbour pair: negativity
    r2 = np.einsum('aibi->ab', rho.reshape(4, D // 4, 4, D // 4))
    pt = r2.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    e = np.linalg.eigvalsh(0.5 * (pt + pt.conj().T))
    out['neg_nn'] = float(-e[e < 0].sum())
    # energy and the highest level
    H = R.hamiltonian(d, w)
    hv = np.linalg.eigvalsh(H)
    en = float(np.real(np.sum(H * rho.T)))
    out['e_frac'] = (en - hv[0]) / (hv[-1] - hv[0])
    for name, B in (('p_top0', R.B0), ('p_toppi', R.Bpi)):
        val, vec = np.linalg.eigh(B.T @ H @ B)
        v = B @ vec[:, -1]
        out[name] = float(np.real(v.conj() @ rho @ v))
    if spectral:
        for m in sorted(R.sector):
            L = R.lindbladian(m, d, w, g)
            lam = np.linalg.eigvals(np.asarray(L.todense()) if sp.issparse(L) else L)
            if m == 0:
                lam = np.delete(lam, np.argmin(np.abs(lam)))
            k = int(np.argmax(lam.real))
            out[f'gap_{m}'] = float(-lam[k].real)
            out[f'freq_{m}'] = float(abs(lam[k].imag))
    return out


_RING = {}


def _init(ns, spec_max_n):
    for n in ns:
        _RING[n] = Ring(n, spectral=n <= spec_max_n)


def _work(task):
    n, d, w, g, spectral = task
    return observables(_RING[n], d, w, g, spectral)


def run_points(n: int, pts, g: float, args) -> dict:
    spectral = n <= args.spec_max_n
    tasks = [(n, float(d), float(w), g, spectral) for d, w in pts]
    t0 = time.time()
    jobs = args.jobs if n < 8 else min(args.jobs, args.jobs8)
    if jobs > 1 and len(tasks) > 1:
        with Pool(jobs, initializer=_init, initargs=((n,), args.spec_max_n)) as pool:
            res = pool.map(_work, tasks, chunksize=max(1, len(tasks) // (8 * jobs)))
    else:
        if n not in _RING:
            _init((n,), args.spec_max_n)
        res = [_work(t) for t in tasks]
    print(f'  N = {n}: {len(tasks)} points in {time.time() - t0:.0f} s', flush=True)
    return {k: np.array([r[k] for r in res]) for k in res[0]}


# ---------------------------------------------------------------------------
#  Point sets
# ---------------------------------------------------------------------------
def cut_points(axis: str, fixed: float, step: float, args):
    if axis == 'w':
        x = np.round(np.arange(args.w_min, args.w_max + 1e-9, step), 10)
        return x, [(fixed, v) for v in x]
    x = np.round(np.arange(args.d_min, args.d_max + 1e-9, step), 10)
    return x, [(v, fixed) for v in x]


def cut_marks(axis: str, fixed: float):
    """(ellipse, lobe upper edge, classical ellipse) positions on the cut."""
    if axis == 'w':
        d = fixed
        ell = [np.sqrt(2 * (1 - d * d))] if abs(d) < 1 else []
        cla = [2 * np.sqrt(1 - d * d)] if abs(d) < 1 else []
        lobe = [np.sqrt(8 * d * (1 - d))] if 0 < d < 1 else []
        return ell, lobe, cla
    w = fixed
    ell = [s * np.sqrt(1 - w * w / 2) for s in (-1, 1)] if w * w < 2 else []
    cla = [s * np.sqrt(1 - w * w / 4) for s in (-1, 1)] if w * w < 4 else []
    disc = 1 - w * w / 2
    lobe = [0.5 * (1 - np.sqrt(disc)), 0.5 * (1 + np.sqrt(disc))] if disc >= 0 else []
    return ell, lobe, cla


# ---------------------------------------------------------------------------
#  Self-test
# ---------------------------------------------------------------------------
def selftest(args) -> None:
    g = 0.1
    for n in (2, 4):
        R = Ring(n, spectral=True)
        D = R.D
        dims = {m: V.shape[1] for m, (V, _) in R.sector.items()}
        # brute force: full Lindbladian, null vector
        d, w = 0.4, 0.9
        H = R.hamiltonian(d, w)
        I = np.eye(D)
        Lf = -1j * (np.kron(H, I) - np.kron(I, H.T))
        for k in range(n):
            b = hm._site(hm._SM, k, n)
            nb = b.T @ b
            Lf = Lf + g * (np.kron(b, b) - 0.5 * (np.kron(nb, I) + np.kron(I, nb.T)))
        lam, vec = np.linalg.eig(Lf)
        k0 = int(np.argmin(np.abs(lam)))
        rho_b = vec[:, k0].reshape(D, D)
        rho_b = rho_b / np.trace(rho_b)
        rho = R.steady_state(d, w, g)
        gap_b = -np.max(np.delete(lam, k0).real)
        o = observables(R, d, w, g, True)
        gap_s = min(o[f'gap_{m}'] for m in R.sector)
        res = np.abs(Lf @ rho.reshape(-1)).max()
        print(f'N = {n}: sector dims {dims}; |rho - brute| = {np.abs(rho - rho_b).max():.2e}; '
              f'|L rho| = {res:.2e}; min eig {o["min_eig"]:.2e}; gap sectors {gap_s:.6f} '
              f'vs brute {gap_b:.6f}')
        o0 = observables(R, 0.3, 0.0, g, False)
        print(f'   w = 0: n = {o0["n"]:.2e} (vacuum), entropy {o0["entropy"]:.2e}')
    for n in (6, 8):
        t0 = time.time()
        R = Ring(n, spectral=n <= args.spec_max_n)
        t1 = time.time()
        o = observables(R, 0.4, 0.9, g, n <= args.spec_max_n)
        print(f'N = {n}: sector dims { {m: V.shape[1] for m, (V, _) in R.sector.items()} }; '
              f'setup {t1 - t0:.0f} s, one point {time.time() - t1:.1f} s; trace err '
              f'{o["trace_err"]:.1e}, min eig {o["min_eig"]:.2e}, n = {o["n"]:.4f}, '
              f'syy_pi = {o["syy_pi"]:.4f}', flush=True)


# ---------------------------------------------------------------------------
#  Report and figures
# ---------------------------------------------------------------------------
CUT_KEYS = ('n', 'syy_pi', 'szz_pi', 'cyy_1', 'czz_1', 'neg_nn', 'entropy', 'e_frac',
            'p_top0', 'p_toppi')
CUT_LABELS = {'n': 'density n', 'syy_pi': r'$S_{yy}(\pi)$', 'szz_pi': r'$S_{zz}(\pi)$',
              'cyy_1': r'$C_{yy}(1)$', 'czz_1': r'$C_{zz}(1)$', 'neg_nn': 'negativity (nn)',
              'entropy': 'entropy / site', 'e_frac': 'energy fraction',
              'p_top0': r'$p_{top}(k=0)$', 'p_toppi': r'$p_{top}(k=\pi)$'}


def sharpest(x, y):
    """Position and size of the largest |second difference| / step."""
    if len(x) < 3:
        return np.nan, np.nan
    h = x[1] - x[0]
    c = np.abs(y[2:] - 2 * y[1:-1] + y[:-2]) / h
    k = int(np.argmax(c))
    return float(x[k + 1]), float(c[k])


def report_cuts(o: dict, args) -> None:
    for ci, (axis, fixed) in enumerate(CUTS):
        ell, lobe, cla = cut_marks(axis, fixed)
        other = 'd' if axis == 'w' else 'w'
        print(f'\ncut along {axis} at {other} = {fixed:g}: ellipse at '
              f'{np.round(ell, 3).tolist()}, lobe upper edge (small g) at '
              f'{np.round(lobe, 3).tolist()}, classical at {np.round(cla, 3).tolist()}')
        print('  position of the largest slope change [size] / of the extremum (max |value|)')
        for key in CUT_KEYS + ('gap_min',):
            row = []
            for n in args.cut_rings:
                if f'cut{ci}_N{n}_coord' not in o:
                    continue
                x = o[f'cut{ci}_N{n}_coord']
                if key == 'gap_min':
                    gk = [k for k in o if k.startswith(f'cut{ci}_N{n}_gap_')]
                    if not gk:
                        continue
                    y = np.min([o[k] for k in gk], axis=0)
                else:
                    y = o[f'cut{ci}_N{n}_{key}']
                xs, cs = sharpest(x, y)
                xe = x[int(np.argmax(np.abs(y)))]
                row.append(f'N={n}: {xs:5.2f} [{cs:7.3f}] / {xe:5.2f}')
            print(f'  {key:8s} ' + '   '.join(row))
        # which momentum sector holds the slowest mode
        for n in args.cut_rings:
            gk = sorted(k for k in o if k.startswith(f'cut{ci}_N{n}_gap_'))
            if not gk:
                continue
            x = o[f'cut{ci}_N{n}_coord']
            G = np.array([o[k] for k in gk])
            sec = np.argmin(G, axis=0)
            ch = np.nonzero(np.diff(sec))[0]
            items = [f'{0.5 * (x[k] + x[k + 1]):.2f} ({sec[k]}->{sec[k + 1]})' for k in ch]
            print(f'  slowest-mode sector m (k = 2 pi m / N), N = {n}: starts at m = {sec[0]}; '
                  f'changes at ' + (', '.join(items) if items else 'none'))


def plot_cuts(o: dict, args, path: Path, g: float) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    keys = CUT_KEYS + ('gap_min',)
    fig, axes = plt.subplots(len(keys), len(CUTS), figsize=(4.2 * len(CUTS), 1.9 * len(keys)),
                             sharex='col', squeeze=False)
    colors = {4: 'tab:blue', 6: 'tab:orange', 8: 'tab:green', 2: 'tab:gray'}
    for ci, (axis, fixed) in enumerate(CUTS):
        ell, lobe, cla = cut_marks(axis, fixed)
        other = r'\Delta/zJ' if axis == 'w' else r'\Omega/zJ'
        for ri, key in enumerate(keys):
            ax = axes[ri, ci]
            for n in args.cut_rings:
                if f'cut{ci}_N{n}_coord' not in o:
                    continue
                x = o[f'cut{ci}_N{n}_coord']
                if key == 'gap_min':
                    gk = [k for k in o if k.startswith(f'cut{ci}_N{n}_gap_')]
                    if not gk:
                        continue
                    y = np.min([o[k] for k in gk], axis=0)
                else:
                    y = o[f'cut{ci}_N{n}_{key}']
                ax.plot(x, y, color=colors.get(n, 'k'), lw=1.1, label=f'N = {n}')
            for v in ell:
                ax.axvline(v, color='k', lw=0.9)
            for v in lobe:
                ax.axvline(v, color='m', lw=0.9, ls='--')
            for v in cla:
                ax.axvline(v, color='0.5', lw=0.8, ls=':')
            if ci == 0:
                ax.set_ylabel(CUT_LABELS.get(key, 'Liouvillian gap'), fontsize=8)
            if ri == 0:
                ax.set_title(rf'${other}$ = {fixed:g}', fontsize=10)
                ax.legend(fontsize=7)
            if ri == len(keys) - 1:
                ax.set_xlabel(r'$\Omega/zJ$' if axis == 'w' else r'$\Delta/zJ$')
    fig.suptitle(rf'exact ring steady state, $\gamma/zJ$ = {g:g}; black: ellipse, magenta '
                 r'dashed: mean-field staggered edge $\Omega^2=8\Delta(zJ-\Delta)$, grey dotted: '
                 'classical line', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_map(o: dict, n: int, args, path: Path, g: float) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ds, ws = o['map_d'], o['map_w']
    shape = (len(ds), len(ws))
    ext = [ds[0], ds[-1], ws[0], ws[-1]]

    def F(key):
        return o[f'map_N{n}_{key}'].reshape(shape)

    panels = [(F('syy_pi'), r'$S_{yy}(\pi)$', 'viridis'), (F('szz_pi'), r'$S_{zz}(\pi)$', 'viridis'),
              (F('cyy_1'), r'$C_{yy}(1)$', 'RdBu_r'), (F('neg_nn'), 'negativity (nn)', 'magma'),
              (F('e_frac'), 'energy fraction', 'viridis'),
              (F('p_top0') + F('p_toppi'), 'population of the two highest levels', 'magma'),
              (F('entropy'), 'entropy / site', 'viridis')]
    gk = sorted(k for k in o if k.startswith(f'map_N{n}_gap_'))
    if gk:
        G = np.array([o[k].reshape(shape) for k in gk])
        panels.append((G.min(axis=0), 'Liouvillian gap', 'viridis'))
        panels.append((G.argmin(axis=0).astype(float), 'sector m of the slowest mode', 'tab10'))
        Fq = np.array([o[k.replace('gap_', 'freq_')].reshape(shape) for k in gk])
        ii, jj = np.indices(shape)
        panels.append((Fq[G.argmin(axis=0), ii, jj], 'frequency of the slowest mode', 'viridis'))
    ncol = 5
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.6 * nrow), sharex=True,
                             sharey=True, squeeze=False)
    dd = np.linspace(-1, 1, 401)
    d2 = np.linspace(0, 1, 201)
    for ax, (A, title, cmap) in zip(axes.ravel(), panels):
        kw = {}
        if cmap == 'RdBu_r':
            v = np.nanmax(np.abs(A))
            kw = dict(vmin=-v, vmax=v)
        im = ax.imshow(A.T, origin='lower', extent=ext, aspect='auto', cmap=cmap,
                       interpolation='nearest', **kw)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.plot(dd, np.sqrt(2 * (1 - dd ** 2)), color='w', lw=1.0)
        ax.plot(d2, np.sqrt(8 * d2 * (1 - d2)), color='m', lw=1.0, ls='--')
        ax.set_title(title, fontsize=10)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    for ax in axes.ravel()[len(panels):]:
        ax.axis('off')
    fig.suptitle(rf'exact steady state of the N = {n} ring, $\gamma/zJ$ = {g:g}; white: ellipse, '
                 'magenta dashed: mean-field staggered edge', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def replot(args, root: Path) -> None:
    """Merge stored files (e.g. the N <= 6 file and the N = 8 file).  The cut
    coordinate is rebuilt from the grid: files written before 2026-12-26 21:00
    stored it under a key that the observable <X> overwrote."""
    o = {}
    for f in args.replot:
        with np.load(f) as z:
            o.update({k: z[k] for k in z.files})
    g = float(o['g'])
    rings = sorted({int(k.split('_')[1][1:]) for k in o if k.startswith('cut')})
    for ci, (axis, fixed) in enumerate(CUTS):
        for n in rings:
            if f'cut{ci}_N{n}_n' not in o:
                continue
            size = len(o[f'cut{ci}_N{n}_n'])
            for step in (args.cut_step, args.cut_step8):
                x, _ = cut_points(axis, fixed, step, args)
                if len(x) == size:
                    o[f'cut{ci}_N{n}_coord'] = x
    args.cut_rings = rings
    tag = f'hcb_ring_g{g:g}'.replace('.', 'p') + args.tag
    report_cuts(o, args)
    plot_cuts(o, args, root / f'{tag}_cuts.png', g)
    for n in sorted({int(k.split('_')[1][1:]) for k in o if k.startswith('map_N')}):
        plot_map(o, n, args, root / f'{tag}_map_N{n}.png', g)
    print(f'wrote {root / tag}_cuts.png')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--g', type=float, nargs='+', default=[0.1])
    p.add_argument('--d_min', type=float, default=-1.6)
    p.add_argument('--d_max', type=float, default=1.6)
    p.add_argument('--w_min', type=float, default=0.0)
    p.add_argument('--w_max', type=float, default=2.4)
    p.add_argument('--map_step', type=float, default=0.05)
    p.add_argument('--map_rings', type=int, nargs='*', default=[4, 6])
    p.add_argument('--cut_step', type=float, default=0.02)
    p.add_argument('--cut_step8', type=float, default=0.05)
    p.add_argument('--cut_rings', type=int, nargs='*', default=[4, 6, 8])
    p.add_argument('--spec_max_n', type=int, default=6,
                   help='largest ring whose Liouvillian spectrum is computed')
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--jobs8', type=int, default=3, help='processes for N = 8')
    p.add_argument('--tag', default='', help='suffix of the output file names')
    p.add_argument('--replot', nargs='+', metavar='NPZ',
                   help='merge stored files, rebuild the cut coordinates, report and plot')
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--out_root', default='results_hcb_predict')
    args = p.parse_args()
    if args.selftest:
        selftest(args)
        return

    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    if args.replot:
        replot(args, root)
        return
    for g in args.g:
        tag = f'hcb_ring_g{g:g}'.replace('.', 'p') + args.tag
        print(f'\n=== exact rings, g = {g:g} ===', flush=True)
        o = {'g': float(g)}
        for ci, (axis, fixed) in enumerate(CUTS):
            for n in args.cut_rings:
                x, pts = cut_points(axis, fixed, args.cut_step8 if n >= 8 else args.cut_step, args)
                print(f' cut {ci} ({axis}-cut at {fixed:g})', flush=True)
                res = run_points(n, pts, float(g), args)
                o[f'cut{ci}_N{n}_coord'] = x
                for k, v in res.items():
                    o[f'cut{ci}_N{n}_{k}'] = v
            np.savez(root / f'{tag}.npz', **o)
        if args.cut_rings:
            report_cuts(o, args)
            plot_cuts(o, args, root / f'{tag}_cuts.png', float(g))
        if args.map_rings:
            ds = np.round(np.arange(args.d_min, args.d_max + 1e-9, args.map_step), 10)
            ws = np.round(np.arange(args.w_min, args.w_max + 1e-9, args.map_step), 10)
            o['map_d'], o['map_w'] = ds, ws
            pts = [(d, w) for d in ds for w in ws]
            for n in args.map_rings:
                print(f' map {len(ds)} x {len(ws)}', flush=True)
                res = run_points(n, pts, float(g), args)
                for k, v in res.items():
                    o[f'map_N{n}_{k}'] = v
                np.savez(root / f'{tag}.npz', **o)
                plot_map(o, n, args, root / f'{tag}_map_N{n}.png', float(g))
        print(f'wrote {root / tag}.npz and figures', flush=True)


if __name__ == '__main__':
    main()

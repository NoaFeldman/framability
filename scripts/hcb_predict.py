"""
Predicted kink lines of the framability rate for the driven-dissipative
Bose-Hubbard lattice in the hard-core limit -- BEFORE any frame optimisation.

Model (rotating frame of the drive; b = |0><1| = S^-, n = |1><1|):
    H = -J sum_<ij> (b_i^dag b_j + h.c.) - Delta sum_i n_i + (Omega/2) sum_i (b_i + b_i^dag)
      = -(J/2) sum_<ij> (XX + YY) + (Delta/2) sum Z + (Omega/2) sum X + const,
    jump sqrt(gamma) b_i.
No two-site term other than the hopping, so (as model17 / xyz) the bond
generator depends only on
    d = Delta/zJ,   w = Omega/zJ,   g = gamma/zJ
for every lattice (z = coordination number).  build(d, w, g) returns the terms
of a z = 2 chain with J = 1, Delta = 2d, Omega = 2w, gamma = 2g.

What is computed on the (d, w) map for each g (seconds to minutes, local):

  ledger     plain Pauli rate, its binding column, and the rescaled Pauli rate
             (exact product-weight optimum).  Their kinks are cost-ledger
             kinks: expected in the optimised rate, but they fail filter
             test 3.  Hand prediction for plain Pauli (checked here, see
             'hand ledger check' in the output): binding columns
                 ZI = w + 2            XY = -g + 2|d| + w + 2
                 YY = -g + 2|d| + 2w   YZ = -g/2 + |d| + 2w + 1    ZZ = 2w
             with switch lines |d| = g/2, w = 2, |d| + w - g/2 = 1.
  spectrum   of the bond generator A: number of complex eigenvalue pairs
             (changes at exceptional points) and the oscillation lower bound
             max_l [Re l + tan(pi/2N) |Im l|] for N in --n_frames.
  levels     smallest spacing of the bond Hamiltonian levels (rotating frame):
             resonances.  At w = 0 the levels are 0, -d -/+ 1 (in zJ/z units),
             -2d: crossings at d = -1 (|00> <-> symmetric mode), d = 0
             (two-photon |00> <-> |11>), d = +1 (|+> <-> |11>, and the dark
             crossing |00> <-> |->).
  mean field number of steady states of the product-state (Gutzwiller) Bloch
             equations: roots in (0, 1] of
                 mz ((d + mz)^2 + g^2/4 + w^2/2) = (d + mz)^2 + g^2/4,
             mz = <Z> = 1 - 2n; 3 roots = bistable.  Effective detuning
             d + mz, so the bistable window lies in -1 < d < 0.

Kink maps: |jump of the slope| along d and along w (second difference / step)
of the rescaled Pauli rate and of the oscillation bound.

Predictions to compare with the later rate map (hand-derived 2026-12-26):
  * dips of the optimised rate on d = -1, 0, +1, rounded over ~max(w, g),
    with the gain over rescaled Pauli switching on at their edges;
  * Pauli-type frames are symmetric under d -> -d, the true rate is not
    (only (J, Delta) -> (-J, -Delta) is a symmetry): any +-d asymmetry of the
    optimised rate is a non-Pauli effect;
  * the rate should mark the edges d = -1 and d = 0 of the bistable window,
    not the bistability boundary in w;
  * a feature at the single-site exceptional point w = g/4 near d = 0.

Outputs (--out_root, default results_hcb_predict/):
    hcb_predict_g<g>.npz, hcb_predict_g<g>.png

Usage:
    python scripts/hcb_predict.py                       # g = 0.1, 0.25, 1
    python scripts/hcb_predict.py --g 0.1 --step 0.025 --jobs 8
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import (_I2, MODEL_HCB_Z, hcb_terms,           # noqa: E402
                                      build_bond_lindbladian)
from framability_rate_frames import pauli_rate                             # noqa: E402
from framability_rate_global import product_weight_optimum                 # noqa: E402

HCB_Z = MODEL_HCB_Z                    # the chain used to carry the bond generator
PAULI_LABELS = [a + b for a in 'IXYZ' for b in 'IXYZ']


# ---------------------------------------------------------------------------
#  Model
# ---------------------------------------------------------------------------
def build(d: float, w: float, g: float):
    """Terms of the z = 2 chain with J = 1 whose bond generator is that of any
    lattice at Delta/zJ = d, Omega/zJ = w, gamma/zJ = g (the model hcb_g01 of
    trotter_lindbladian_scan at g = 0.1)."""
    return hcb_terms(d, w, g)


def bond_lindbladian(d: float, w: float, g: float) -> np.ndarray:
    """16 x 16 real bond Lindbladian L in the two-qubit Pauli basis (A = L^T)."""
    return build_bond_lindbladian(*build(d, w, g), HCB_Z // 2).real


def bond_hamiltonian(d: float, w: float) -> np.ndarray:
    H1, H2, _, _ = build(d, w, 0.0)
    f1 = 1.0 / HCB_Z
    return H2 + f1 * (np.kron(H1, _I2) + np.kron(_I2, H1))


# ---------------------------------------------------------------------------
#  Per-point quantities
# ---------------------------------------------------------------------------
def hand_ledger(d: float, w: float, g: float) -> float:
    """Hand-derived plain Pauli rate: the largest of the nine column costs."""
    a = abs(d)
    return max(0.0,                       # II
               -g / 2 + a + 1,            # XI
               -g / 2 + a + w + 1,        # YI, XZ
               w + 2,                     # ZI
               -g + 2 * a,                # XX
               -g + 2 * a + 2 * w,        # YY
               -g + 2 * a + w + 2,        # XY
               2 * w,                     # ZZ
               -g / 2 + a + 2 * w + 1)    # YZ


def oscillation_bound(ev: np.ndarray, n_frame: int) -> float:
    return float(np.max(ev.real + np.tan(np.pi / (2 * n_frame)) * np.abs(ev.imag)))


def mean_field_roots(d: float, w: float, g: float) -> np.ndarray:
    """Steady-state <Z> values in (0, 1] of the product-state Bloch equations."""
    c = d * d + g * g / 4
    r = np.roots([1.0, 2 * d - 1.0, c + w * w / 2 - 2 * d, -c])
    r = r[np.abs(r.imag) < 1e-9].real
    return np.sort(r[(r > 1e-12) & (r <= 1 + 1e-12)])


def point(task):
    d, w, g, n_frames, with_weights = task
    L = bond_lindbladian(d, w, g)
    pv, cols = pauli_rate(L, return_cols=True)
    wv = float(product_weight_optimum(L.T)[0]) if with_weights else np.nan
    ev = np.linalg.eigvals(L)
    n_cplx = int(np.sum(ev.imag > 1e-7))
    bounds = [oscillation_bound(ev, n) for n in n_frames]
    lev = np.sort(np.linalg.eigvalsh(bond_hamiltonian(d, w)))
    gap = float(np.min(np.diff(lev)))
    roots = mean_field_roots(d, w, g)
    return (pv, int(np.argmax(cols)), wv, n_cplx, bounds, gap, len(roots),
            float(roots[-1]) if len(roots) else np.nan, hand_ledger(d, w, g))


# ---------------------------------------------------------------------------
#  Map
# ---------------------------------------------------------------------------
def slope_jumps(F: np.ndarray, step: float):
    """|second difference| / step along axis 0 (d) and axis 1 (w); nan at the rim."""
    Jd = np.full(F.shape, np.nan)
    Jw = np.full(F.shape, np.nan)
    Jd[1:-1, :] = np.abs(F[2:, :] - 2 * F[1:-1, :] + F[:-2, :]) / step
    Jw[:, 1:-1] = np.abs(F[:, 2:] - 2 * F[:, 1:-1] + F[:, :-2]) / step
    return Jd, Jw


def compute(g: float, args) -> dict:
    ds = np.round(np.arange(args.d_min, args.d_max + 1e-9, args.step), 10)
    ws = np.round(np.arange(args.w_min, args.w_max + 1e-9, args.step), 10)
    tasks = [(float(d), float(w), g, tuple(args.n_frames), not args.no_weights)
             for d in ds for w in ws]
    if args.jobs > 1:
        with Pool(args.jobs) as pool:
            res = pool.map(point, tasks, chunksize=max(1, len(tasks) // (8 * args.jobs)))
    else:
        res = [point(t) for t in tasks]
    shape = (len(ds), len(ws))

    def grid(k, dtype=float):
        return np.array([r[k] for r in res], dtype=dtype).reshape(shape)

    out = {'d_vals': ds, 'w_vals': ws, 'g': g, 'n_frames': np.asarray(args.n_frames),
           'rate_pauli': grid(0), 'pauli_col': grid(1, int), 'rate_weights': grid(2),
           'n_complex': grid(3, int), 'level_gap': grid(5), 'mf_n_roots': grid(6, int),
           'mf_mz': grid(7), 'hand_pauli': grid(8)}
    B = np.array([r[4] for r in res], dtype=float).reshape(shape + (len(args.n_frames),))
    for k, n in enumerate(args.n_frames):
        out[f'bound_{n}'] = B[:, :, k]
    main = out['rate_pauli'] if args.no_weights else out['rate_weights']
    out['kink_d_ledger'], out['kink_w_ledger'] = slope_jumps(main, args.step)
    out['kink_d_bound'], out['kink_w_bound'] = slope_jumps(out[f'bound_{args.n_frames[0]}'],
                                                           args.step)
    return out


def report(o: dict, args) -> None:
    g = float(o['g'])
    ds, ws = o['d_vals'], o['w_vals']
    print(f'\n=== g = gamma/zJ = {g:g}: {len(ds)} x {len(ws)} points, '
          f'd in [{ds[0]:g}, {ds[-1]:g}], w in [{ws[0]:g}, {ws[-1]:g}] ===')
    dev = np.abs(o['hand_pauli'] - o['rate_pauli'])
    i, j = np.unravel_index(int(np.nanargmax(dev)), dev.shape)
    print(f'hand ledger check: max |hand - computed plain Pauli| = {dev[i, j]:.2e} '
          f'at (d, w) = ({ds[i]:g}, {ws[j]:g})'
          + ('' if dev[i, j] < 1e-9 else '   <-- the hand formula is WRONG here'))
    used = sorted({int(c) for c in np.unique(o['pauli_col'])})
    print('plain Pauli binding columns: '
          + ', '.join(f'{PAULI_LABELS[c]} ({np.mean(o["pauli_col"] == c) * 100:.0f} %)'
                      for c in used))
    if not args.no_weights:
        gain = o['rate_pauli'] - o['rate_weights']
        print(f'rescaled Pauli: {np.nanmin(o["rate_weights"]):.4f} .. '
              f'{np.nanmax(o["rate_weights"]):.4f}; gain over plain Pauli up to '
              f'{np.nanmax(gain):.4f}')
        asym = np.abs(o['rate_weights'] - o['rate_weights'][::-1, :])
        if np.allclose(ds, -ds[::-1]):
            print(f'rescaled Pauli asymmetry d <-> -d: max {np.nanmax(asym):.2e} '
                  '(expected 0: Pauli-type frames cannot tell the sign of d)')
    for n in o['n_frames']:
        b = o[f'bound_{int(n)}']
        print(f'oscillation bound N = {int(n)}: {np.nanmin(b):.4f} .. {np.nanmax(b):.4f}')
    print('complex eigenvalue pairs of the bond generator: '
          + ', '.join(f'{k} ({np.mean(o["n_complex"] == k) * 100:.0f} %)'
                      for k in sorted(np.unique(o['n_complex']))))
    bi = o['mf_n_roots'] >= 3
    if bi.any():
        dd, ww = np.meshgrid(ds, ws, indexing='ij')
        print(f'mean-field bistable region: {bi.mean() * 100:.1f} % of the map, '
              f'd in [{dd[bi].min():g}, {dd[bi].max():g}], '
              f'w in [{ww[bi].min():g}, {ww[bi].max():g}]')
    else:
        print('mean-field bistable region: none on this map')


def plot(o: dict, args, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    g = float(o['g'])
    ds, ws = o['d_vals'], o['w_vals']
    ext = [ds[0], ds[-1], ws[0], ws[-1]]
    n0 = int(o['n_frames'][0])
    ledger = o['rate_pauli'] if args.no_weights else o['rate_weights']
    kink_l = np.fmax(o['kink_d_ledger'], o['kink_w_ledger'])
    kink_b = np.fmax(o['kink_d_bound'], o['kink_w_bound'])
    panels = [
        (ledger, 'plain Pauli rate' if args.no_weights else 'rescaled Pauli rate', 'viridis'),
        (kink_l, 'ledger kinks: |slope jump|', 'magma'),
        (o['pauli_col'].astype(float), 'plain Pauli binding column', 'tab20'),
        (o[f'bound_{n0}'], f'oscillation bound, N = {n0}', 'viridis'),
        (kink_b, 'oscillation-bound kinks: |slope jump|', 'magma'),
        (o['n_complex'].astype(float), 'complex eigenvalue pairs of the bond generator', 'cividis'),
        (o['level_gap'], 'smallest bond level spacing (resonances)', 'viridis_r'),
        (o['mf_n_roots'].astype(float), 'mean-field steady states (3 = bistable)', 'cividis'),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.2), sharex=True, sharey=True)
    for ax, (F, title, cmap) in zip(axes.ravel(), panels):
        im = ax.imshow(F.T, origin='lower', extent=ext, aspect='auto', cmap=cmap,
                       interpolation='nearest')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set_title(title, fontsize=10)
        for x in (-1.0, 0.0, 1.0):                           # resonances
            ax.axvline(x, color='w', lw=0.8, ls=':')
        ax.axhline(g / 4, color='c', lw=0.8, ls='--')        # single-site exceptional point
        for s in (-1, 1):                                    # ledger switch lines
            ax.axvline(s * g / 2, color='r', lw=0.6, ls='-.')
            ww = 1 + g / 2 - np.abs(ds)
            ax.plot(ds[ds * s >= 0], ww[ds * s >= 0], color='r', lw=0.6, ls='-.')
        ax.axhline(2.0, color='r', lw=0.6, ls='-.')
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    for ax in axes[-1]:
        ax.set_xlabel(r'$\Delta/zJ$')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$\Omega/zJ$')
    fig.suptitle(rf'hard-core driven-dissipative Bose-Hubbard, $\gamma/zJ$ = {g:g}: predicted '
                 r'kink lines (white dotted: resonances $\Delta/zJ=-1,0,1$; cyan dashed: '
                 r'$\Omega=\gamma/4$; red: plain Pauli ledger switches)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--g', type=float, nargs='+', default=[0.1, 0.25, 1.0],
                   help='gamma/zJ values (one map each)')
    p.add_argument('--d_min', type=float, default=-2.0)
    p.add_argument('--d_max', type=float, default=2.0)
    p.add_argument('--w_min', type=float, default=0.0)
    p.add_argument('--w_max', type=float, default=2.5)
    p.add_argument('--step', type=float, default=0.05)
    p.add_argument('--n_frames', type=int, nargs='+', default=[8, 12],
                   help='frame sizes N of the oscillation bound (first one is plotted)')
    p.add_argument('--no_weights', action='store_true',
                   help='skip the rescaled Pauli optimum (the slow part)')
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--out_root', default='results_hcb_predict')
    args = p.parse_args()

    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    for g in args.g:
        o = compute(float(g), args)
        report(o, args)
        tag = f'hcb_predict_g{g:g}'.replace('.', 'p')
        np.savez(root / f'{tag}.npz', **o)
        plot(o, args, root / f'{tag}.png')
        print(f'wrote {root / tag}.npz and .png')


if __name__ == '__main__':
    main()

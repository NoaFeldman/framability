"""
Collect of scripts/rydberg_cuts_worker.py: the rate along every cut of the
Rydberg-chain map at d_ext 4, 8 and 12 (best certified value over every file
of a point; running minimum over d_ext), next to the Pauli and rescaled-Pauli
rates and to the d_ext 8 value of the first run.

Outputs (in --out_root):
    rydberg_cuts.npz   per cut k: cut_<k> (its name), x_<k> (the swept
                       parameter), pauli_<k>, weights_<k>, stab3_<k>,
                       rate4_<k>, rate8_<k>, rate12_<k>, first8_<k> (d_ext 8
                       before this run)
    rydberg_cuts.png   top row: the rates along each cut; bottom row: their
                       slope along the cut (dephasing cuts: -d mu/d gamma_phi,
                       1 = every unit of dephasing lowers the rate by one
                       unit; detuning cuts: d mu/d Delta)
and printed, per cut: the table of rates, where the one-for-one credit of the
dephasing ends at each d_ext (next to the estimate (V/2) tan(pi/(2(d_ext-2)))
- 0.85, a one-constant fit to the first run), the rate minus the clock cost
(V/2) tan(pi/(2(d_ext-2))) on the detuning cuts, the difference between the
two V at equal parameters, and the mirror asymmetry of ryd_V3.

Driver queries (print and exit):
    --count_cold           "<cut points with first-run files> <cut points>"
    --count_seed           "<cut points with a d12 seed file> <cut points>"
    --last_round D_EXT     highest refine round on disk (0 if none)
    --round_gain D_EXT R   "<largest drop> <files>" of round R

Usage:
    python scripts/rydberg_cuts_collect.py
    python scripts/rydberg_cuts_collect.py --round_gain 12 1
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import MODELS, MODEL_RYDC_V, MODEL_RYDC_Z    # noqa: E402
import rate_complex_worker as rcw                                          # noqa: E402
import rydberg_rate_worker as rw                                           # noqa: E402
from rydberg_cuts_worker import (D_ALL, DEFAULT_CUTS, cut_lines,           # noqa: E402
                                 cut_points, mirror_index)

SCALARS = ('rate_pauli', 'rate_weights', 'rate_stab3')
C_FIT = 0.85          # one-constant fit to the first run (V = 3, d_ext = 4)
COLORS = {4: 'C0', 8: 'C1', 12: 'C3'}


def clock_cost(V: float, m: int) -> float:
    """Cost of the ZZ part of V n n in a frame with m - 2 phase operators."""
    return 0.5 * V * np.tan(np.pi / (2 * (m - 2)))


# ---------------------------------------------------------------------------
#  Driver queries
# ---------------------------------------------------------------------------
def folders(args) -> list:
    return sorted({rw.model_dir(args.out_root, mdl, args.stride)
                   for mdl, _, _ in cut_lines(args.cuts, args.stride)})


def count_cold(args) -> tuple[int, int]:
    pts = cut_points(args.cuts, args.stride)
    return sum(rw.cold_done(rw.model_dir(args.out_root, mdl, args.stride)
                            / f'pt_{ix:03d}_{iy:03d}.npz') for mdl, ix, iy in pts), len(pts)


def count_seed(args) -> tuple[int, int]:
    pts = cut_points(args.cuts, args.stride)
    return sum((rw.model_dir(args.out_root, mdl, args.stride)
                / f'pt_{ix:03d}_{iy:03d}_d12.npz').exists() for mdl, ix, iy in pts), len(pts)


def refine_files(args, m: int, r: int | None = None) -> list:
    tag = f'_cut_d{m}_r' + ('[0-9][0-9]' if r is None else f'{r:02d}')
    return [f for folder in folders(args) for f in sorted(folder.glob(f'pt_*{tag}.npz'))
            if '.tmp' not in f.name]


def last_round(args, m: int) -> int:
    return max((int(re.search(r'_r(\d\d)\.npz$', f.name).group(1))
                for f in refine_files(args, m)), default=0)


def round_gain(args, m: int, r: int) -> tuple[float, int]:
    mx, n = 0.0, 0
    for f in refine_files(args, m, r):
        try:
            d = np.load(f, allow_pickle=True)
            new, prev = float(d[f'rate_{m}']), float(d[f'rate_{m}_prev'])
        except Exception:                                   # noqa: BLE001
            continue
        n += 1
        if np.isfinite(new) and np.isfinite(prev):
            mx = max(mx, prev - new)
    return mx, n


# ---------------------------------------------------------------------------
#  Reading
# ---------------------------------------------------------------------------
def read_point(folder: Path, ix: int, iy: int) -> dict:
    """Scalars, the best rate per d_ext over all files (rate_<m>) and over
    the first run's files only (first_<m>); nan where nothing is stored."""
    out = {k: np.nan for k in SCALARS}
    best = {m: np.inf for m in D_ALL}
    first = {m: np.inf for m in D_ALL}
    for f in rcw.point_files(folder, ix, iy):
        new = '_cut_' in f.name or f.name.endswith('_d12.npz')
        try:
            d = np.load(f, allow_pickle=True)
        except Exception:                                   # noqa: BLE001
            continue
        for k in SCALARS:
            if k in d.files:
                out[k] = float(d[k])
        for m in D_ALL:
            if f'rate_{m}' in d.files:
                v = float(d[f'rate_{m}'])
                if np.isfinite(v):
                    best[m] = min(best[m], v)
                    if not new:
                        first[m] = min(first[m], v)
    run = run_first = np.inf                    # a padded frame is a larger frame
    for m in D_ALL:
        run, run_first = min(run, best[m]), min(run_first, first[m])
        out[f'rate_{m}'] = run if np.isfinite(run) else np.nan
        out[f'first_{m}'] = run_first if np.isfinite(run_first) else np.nan
    return out


def read_cut(args, spec: str, line: tuple) -> dict:
    model, axis, idx = line
    spec_m = MODELS[model]
    p1, p2 = rw.grid(model, args.stride)
    pts = rw.line_points(model, axis, idx, args.stride)
    folder = rw.model_dir(args.out_root, model, args.stride)
    rows = [read_point(folder, ix, iy) for ix, iy in pts]
    c = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    dephasing = axis == 'y'                     # column: gamma_phi is swept
    c.update(spec=spec, model=model, V=float(MODEL_RYDC_V.get(model, np.nan)),
             dephasing=dephasing, pts=pts,
             x=np.array([p2[iy] if dephasing else p1[ix] for ix, iy in pts], float),
             xlabel=spec_m.p2_label if dephasing else spec_m.p1_label,
             fixed=(f'{spec_m.p1_label} = {p1[idx]:g}' if dephasing
                    else f'{spec_m.p2_label} = {p2[idx]:g}'))
    return c


def slope(c: dict, key: str):
    """(midpoints, d rate / d x) along the cut."""
    x, y = c['x'], c[key]
    if len(x) < 2:
        return np.array([]), np.array([])
    return 0.5 * (x[1:] + x[:-1]), np.diff(y) / np.diff(x)


def credit_end(c: dict, m: int) -> float:
    """Dephasing cut: the largest gamma_phi up to which the rate falls one
    for one (slope <= -0.9 on every interval from the first one); nan if not
    even the first interval does, or if data are missing."""
    xm, s = slope(c, f'rate_{m}')
    end = np.nan
    for k in range(len(s)):
        if not np.isfinite(s[k]) or s[k] > -0.9:
            break
        end = c['x'][k + 1]
    return end


# ---------------------------------------------------------------------------
#  Figure
# ---------------------------------------------------------------------------
def plot(cuts: list, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(cuts)
    fig, axs = plt.subplots(2, n, figsize=(3.9 * n, 6.6), squeeze=False,
                            constrained_layout=True)
    for k, c in enumerate(cuts):
        ax, bx = axs[0, k], axs[1, k]
        x, V = c['x'], c['V']
        ax.plot(x, c['rate_pauli'], color='0.6', ls=':', lw=1.2, label='Pauli')
        ax.plot(x, c['rate_weights'], color='0.4', ls='--', lw=1.2, label='rescaled Pauli')
        ax.plot(x, c['first_8'], color=COLORS[8], ls=':', lw=1.0, label='d8, first run')
        for m in D_ALL:
            ax.plot(x, c[f'rate_{m}'], color=COLORS[m], marker='o', ms=3.5, lw=1.4,
                    label=rf'$d_{{\rm ext}}={m}$')
            xm, s = slope(c, f'rate_{m}')
            bx.plot(xm, -s if c['dephasing'] else s, color=COLORS[m], marker='o',
                    ms=3.5, lw=1.4)
        top = np.nanmax(c['rate_4']) if np.isfinite(c['rate_4']).any() else 1.0
        ax.set_ylim(0, 1.15 * top)
        ax.set_title(f'{c["model"]} ($V={V:g}$), {c["fixed"]}', fontsize=10)
        if c['dephasing']:
            bx.axhline(1.0, color='k', lw=0.6)
            for m in D_ALL:                    # estimated end of the one-for-one credit
                g = clock_cost(V, m) - C_FIT
                if x[0] < g < x[-1]:
                    bx.axvline(g, color=COLORS[m], ls='--', lw=0.9)
            bx.set_ylabel(r'$-\partial\mu/\partial\gamma_\phi$' if k == 0 else '')
        else:
            bx.axhline(0.0, color='k', lw=0.6)
            for xv in (0.0, MODEL_RYDC_Z * V / 2.0, MODEL_RYDC_Z * V):
                if x[0] < xv < x[-1]:
                    for a in (ax, bx):
                        a.axvline(xv, color='0.75', ls='-', lw=0.8, zorder=0)
            bx.set_ylabel(r'$\partial\mu/\partial\Delta$' if k == 0 else '')
        bx.set_xlabel(c['xlabel'])
        if k == 0:
            ax.set_ylabel(r'rate $\mu$')
            ax.legend(fontsize=7, loc='best')
    fig.suptitle('Rydberg chain: rate along cuts at three frame sizes '
                 r'(dashed vertical: estimated end of the one-for-one dephasing credit; '
                 r'grey vertical: $\Delta = 0,\ V,\ 2V$)', fontsize=10)
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Report
# ---------------------------------------------------------------------------
def report(cuts: list, args) -> None:
    for c in cuts:
        print(f'\n=== {c["spec"]}  ({c["fixed"]}, V = {c["V"]:g})')
        print(f'{"x":>7} {"Pauli":>8} {"resc.":>8} {"d4":>8} {"d8 1st":>8} {"d8":>8} '
              f'{"d12":>8} {"d12/d8":>7}')
        for i, x in enumerate(c['x']):
            r8, r12 = c['rate_8'][i], c['rate_12'][i]
            print(f'{x:7.2f} {c["rate_pauli"][i]:8.4f} {c["rate_weights"][i]:8.4f} '
                  f'{c["rate_4"][i]:8.4f} {c["first_8"][i]:8.4f} {r8:8.4f} {r12:8.4f} '
                  f'{r12 / r8 if r8 > 0 else np.nan:7.3f}')
        gain = c['first_8'] - c['rate_8']
        if np.isfinite(gain).any():
            print(f'  d8 lowered by this run: mean {np.nanmean(gain):.4f}, '
                  f'max {np.nanmax(gain):.4f}')
        print(f'  missing: ' + ', '.join(f'd{m} {int(np.isnan(c[f"rate_{m}"]).sum())}'
                                         for m in D_ALL))
        if c['dephasing']:
            print('  one-for-one credit of the dephasing ends at gamma_phi '
                  '(data | estimate (V/2) tan(pi/(2(d-2))) - 0.85):')
            for m in D_ALL:
                est = clock_cost(c['V'], m) - C_FIT
                print(f'    d{m:<2}: {credit_end(c, m):5.2f} | '
                      + (f'{est:5.2f}' if est > 0 else ' none'))
        else:
            print('  rate minus the clock cost (V/2) tan(pi/(2(d-2))):')
            for m in D_ALL:
                print(f'    d{m:<2} (cost {clock_cost(c["V"], m):.3f}): '
                      + ' '.join(f'{v:6.3f}' for v in c[f'rate_{m}'] - clock_cost(c['V'], m)))
            jx = [mirror_index(c['model'], ix, args.stride) for ix, _ in c['pts']]
            if all(j is not None for j in jx):
                print('  mirror asymmetry |mu(Delta) - mu(2V - Delta)| (exact symmetry; '
                      'a noise estimate):')
                for m in D_ALL:
                    a = np.abs(c[f'rate_{m}'] - c[f'rate_{m}'][::-1])
                    if np.isfinite(a).any():
                        print(f'    d{m:<2}: mean {np.nanmean(a):.4f}, max {np.nanmax(a):.4f}')
    # the two V at equal parameters: does V enter only through the clock cost?
    det = [c for c in cuts if not c['dephasing']]
    for a in det:
        for b in det:
            if a['V'] < b['V'] and a['fixed'] == b['fixed'] and np.array_equal(a['x'], b['x']):
                print(f'\n=== {b["spec"]} minus {a["spec"]}')
                for m in D_ALL:
                    diff = b[f'rate_{m}'] - a[f'rate_{m}']
                    print(f'    d{m:<2} (clock-cost difference '
                          f'{clock_cost(b["V"], m) - clock_cost(a["V"], m):.3f}): '
                          + ' '.join(f'{v:6.3f}' for v in diff))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--out_root', default='results_rate_rydberg')
    p.add_argument('--cuts', nargs='+', default=list(DEFAULT_CUTS))
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--count_cold', action='store_true')
    p.add_argument('--count_seed', action='store_true')
    p.add_argument('--last_round', type=int, metavar='D_EXT')
    p.add_argument('--round_gain', type=int, nargs=2, metavar=('D_EXT', 'ROUND'))
    args = p.parse_args()
    if args.count_cold:
        print(*count_cold(args))
        return
    if args.count_seed:
        print(*count_seed(args))
        return
    if args.last_round is not None:
        print(last_round(args, args.last_round))
        return
    if args.round_gain:
        print(*round_gain(args, *args.round_gain))
        return

    lines = cut_lines(args.cuts, args.stride)
    cuts = [read_cut(args, spec, line) for spec, line in zip(args.cuts, lines)]
    if not any(np.isfinite(c['rate_4']).any() for c in cuts):
        sys.exit(f'no Rydberg results for these cuts under {args.out_root}')
    out = {'cuts': np.array(args.cuts), 'stride': args.stride}
    for k, c in enumerate(cuts):
        out[f'cut_{k}'], out[f'x_{k}'] = c['spec'], c['x']
        out[f'pauli_{k}'], out[f'weights_{k}'] = c['rate_pauli'], c['rate_weights']
        out[f'stab3_{k}'], out[f'first8_{k}'] = c['rate_stab3'], c['first_8']
        for m in D_ALL:
            out[f'rate{m}_{k}'] = c[f'rate_{m}']
    root = Path(args.out_root)
    np.savez(root / 'rydberg_cuts.npz', **out)
    plot(cuts, root / 'rydberg_cuts.png')
    print(f'wrote {root}/rydberg_cuts.{{npz,png}}')
    report(cuts, args)


if __name__ == '__main__':
    main()

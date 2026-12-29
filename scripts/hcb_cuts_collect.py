"""
Collect the converged cuts of the hard-core Bose-Hubbard rate
(scripts/hcb_cuts_worker.py): rate at d_ext 6, 8, 10 along each cut, slopes,
and a one-break (hinge) fit per cut and frame size.

Test: a kink on the line d^2 + w^2 / 2 = 1 counts only if the hinge break sits
within --tol of the line crossing at two or more frame sizes, with a slope
change above the noise (the hinge rms and the control cuts set the scale), and
is not a kink of the rescaled-Pauli frame.  The control cuts (w = 1.6) never
meet the line; they cross a frame-switch kink of the d4 map near |d| = 0.92
and show how such a kink moves with d_ext.

Reference positions on the Delta > 0 cuts (from the exact rings and the
mean-field stability check, results_hcb_predict/): edge of the mean-field
antiferromagnetic region at d = 0.934 (row w = 0.7) and w = 1.414 (column
d = 0.5).

    python scripts/hcb_cuts_collect.py                   # table, npz, figure
    python scripts/hcb_cuts_collect.py --count           # seeded / total points
    python scripts/hcb_cuts_collect.py --round_gain 8 3  # largest drop of round 3 at d8

Output: <out_root>/hcb_cuts_<model>.{npz,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from framability_rate_frames import pauli_rate                            # noqa: E402
from framability_rate_global import product_weight_optimum                # noqa: E402
import rate_complex_worker as rcw                                          # noqa: E402
import hcb_cuts_worker as cw                                               # noqa: E402
from rydberg_trace_collect import hinge_fit                                # noqa: E402

MF_EDGE = {0: 0.934, 2: 1.414}        # mean-field antiferromagnetic edge on the Delta > 0 cuts
D4_KINK = {4: 0.92, 5: -0.92}         # frame-switch kink of the d4 map on the control cuts


def count(args) -> tuple[int, int]:
    pts = cw.point_list(args)
    fold = cw.folder(args)
    done = sum(all((fold / f'pt_{i:03d}_{c:03d}_seed_d{m}.npz').exists() for m in args.d_exts)
               for i, c in pts)
    return done, len(pts)


def round_gain(args, m: int, rd: int) -> tuple[float, int]:
    mx, n = 0.0, 0
    for f in sorted(cw.folder(args).glob(f'pt_*_ref_d{m}_r{rd:02d}.npz')):
        if '.tmp' in f.name:
            continue
        try:
            d = np.load(f, allow_pickle=True)
            mx = max(mx, float(d[f'rate_{m}_prev']) - float(d[f'rate_{m}']))
            n += 1
        except Exception:                                   # noqa: BLE001
            continue
    return mx, n


def last_round(args, m: int) -> int:
    rounds = [int(f.stem.rsplit('_r', 1)[1]) for f in cw.folder(args).glob(f'pt_*_ref_d{m}_r*.npz')
              if '.tmp' not in f.name]
    return max(rounds) if rounds else 0


def read_cut(c: int, args) -> dict:
    x = cw.cut_coords(c)
    out = {'x': x, 'pauli': np.full(len(x), np.nan), 'weights': np.full(len(x), np.nan)}
    for m in args.d_exts:
        out[m] = np.full(len(x), np.nan)
        out[f'seed{m}'] = np.full(len(x), np.nan)
    fold = cw.folder(args)
    for i in range(len(x)):
        A = rcw.generator(args.model, *cw.point_dw(i, c))
        out['pauli'][i] = pauli_rate(A.T)
        out['weights'][i] = float(product_weight_optimum(A)[0])
        for m in args.d_exts:
            out[m][i] = rcw.best_in(fold, i, c, m)[0]
            f = fold / f'pt_{i:03d}_{c:03d}_seed_d{m}.npz'
            if f.exists():
                out[f'seed{m}'][i] = float(np.load(f, allow_pickle=True)[f'rate_{m}'])
    return out


def slope(x, y):
    """Slope on the midpoints, with respect to |coordinate| (so partner cuts
    compare directly)."""
    return 0.5 * (np.abs(x[1:]) + np.abs(x[:-1])), np.diff(y) / np.diff(np.abs(x))


def main() -> None:
    p = cw.build_parser()
    p.description = __doc__
    p.add_argument('--count', action='store_true')
    p.add_argument('--round_gain', type=int, nargs=2, metavar=('D_EXT', 'ROUND'))
    p.add_argument('--window', type=float, default=0.25,
                   help='half-width of the hinge window around the reference position')
    p.add_argument('--tol', type=float, default=0.0375,
                   help='a break within this distance of the line counts as on the line')
    p.add_argument('--b_step', type=float, default=0.005)
    p.add_argument('--min_t', type=float, default=0.05,
                   help='smallest slope change that counts (also > 12 rms / window: the break\n                   must lift the fit by 3 rms)')
    args = p.parse_args()
    if args.count:
        print(*count(args))
        return
    if args.round_gain:
        print(*round_gain(args, *args.round_gain))
        return
    if not cw.folder(args).is_dir():
        sys.exit(f'no folder {cw.folder(args)}')

    done, total = count(args)
    print(f'{args.model} cuts: {done} of {total} points seeded at d_ext {args.d_exts}')
    for m in args.d_exts:
        rd = last_round(args, m)
        if rd:
            gains = [round_gain(args, m, r) for r in range(1, rd + 1)]
            print(f'  d{m}: largest drop per refine round: '
                  + ', '.join(f'r{r + 1} {g[0]:.4f} ({g[1]})' for r, g in enumerate(gains)))

    data = {c: read_cut(c, args) for c in args.cuts}
    out = {'cuts': np.array(args.cuts), 'd_exts': np.array(args.d_exts)}
    fam = ['weights'] + list(args.d_exts)
    print('\nhinge fit in a window around the reference position (|coordinate|; t = slope change, '
          'rms = fit residual)')
    print(f'{"cut":>4} {"fixed":>9} {"ref":>7} {"what":>10} | '
          + ' | '.join(f'{("d" + str(k)) if k != "weights" else "resc.Pauli":>24}' for k in fam))
    verdicts = []
    for c in args.cuts:
        fixed, val, _, _ = cw.CUTS[c]
        d = data[c]
        xa = np.abs(d['x'])
        xc = cw.line_crossing(c)
        ref, what = (abs(xc), 'line') if np.isfinite(xc) else (abs(D4_KINK.get(c, np.nan)), 'd4 kink')
        win = (ref - args.window, ref + args.window) if np.isfinite(ref) else (xa.min(), xa.max())
        cells, hits = [], []
        for k in fam:
            b, t, rms = hinge_fit(xa, d[k], win, args.b_step)
            out[f'cut{c}_{k}_hinge'] = np.array([b, t, rms])
            cells.append(f'b {b:6.3f} t {t:+7.3f} rms {rms:6.4f}')
            if k != 'weights' and np.isfinite(b) and abs(b - ref) <= args.tol and abs(t) > max(args.min_t, 12 * rms / args.window):
                hits.append(k)
        print(f'{c:>4} {fixed + "=" + format(val, "g"):>9} {ref:7.3f} {what:>10} | ' + ' | '.join(cells))
        b_w, t_w, rms_w = out[f'cut{c}_weights_hinge']
        pauli_like = np.isfinite(b_w) and abs(b_w - ref) <= args.tol and abs(t_w) > args.min_t
        if what == 'line':
            verdicts.append((c, hits, pauli_like))
        out[f'cut{c}_coord'] = d['x']
        out[f'cut{c}_pauli'] = d['pauli']
        for k in fam:
            out[f'cut{c}_rate_{k}'] = d[k]
        for m in args.d_exts:
            out[f'cut{c}_seed_{m}'] = d[f'seed{m}']

    print('\nverdict per line-crossing cut (kink on the line = break within '
          f'{args.tol:g} of the crossing at >= 2 frame sizes, not shared with rescaled Pauli)')
    for c, hits, pauli_like in verdicts:
        fixed, val, _, _ = cw.CUTS[c]
        tag = 'KINK ON THE LINE' if len(hits) >= 2 and not pauli_like else 'no certified kink'
        print(f'  cut {c} ({fixed} = {val:g}, crossing at {cw.line_crossing(c):+.3f}): on the line at '
              f'd_ext {hits or "none"}' + (', rescaled Pauli has a kink there too' if pauli_like else '')
              + f'  -> {tag}')
        if c in MF_EDGE:
            print(f'      mean-field antiferromagnetic edge on this cut: {MF_EDGE[c]:g}')

    print('\npartner cuts (Delta -> -Delta): mean and largest |rate difference|, and gain d6 -> d10')
    for c in args.cuts[::2]:
        if c + 1 not in data:
            continue
        for m in args.d_exts:
            diff = data[c][m] - data[c + 1][m]
            if np.isfinite(diff).any():
                print(f'  cuts {c}/{c + 1} d{m}: mean |diff| {np.nanmean(np.abs(diff)):.4f}, '
                      f'max {np.nanmax(np.abs(diff)):.4f}')
    for c in args.cuts:
        lo, hi = min(args.d_exts), max(args.d_exts)
        g = data[c][lo] - data[c][hi]
        if np.isfinite(g).any():
            print(f'  cut {c}: d{lo} - d{hi}: mean {np.nanmean(g):.4f}, max {np.nanmax(g):.4f}; '
                  f'gain of d{hi} over rescaled Pauli: mean {np.nanmean(data[c]["weights"] - data[c][hi]):.4f}')

    np.savez(Path(args.out_root) / f'hcb_cuts_{args.model}.npz', **out)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(args.cuts)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 6.4), squeeze=False, sharex='col')
    for j, c in enumerate(args.cuts):
        fixed, val, _, _ = cw.CUTS[c]
        run = 'd' if fixed == 'w' else 'w'
        d = data[c]
        xa = np.abs(d['x'])
        for k, col in zip(fam, ('0.6', 'C0', 'C1', 'C3')):
            lab = 'rescaled Pauli' if k == 'weights' else f'd{k}'
            ax[0, j].plot(xa, d[k], '.-', color=col, ms=3, lw=0.8, label=lab)
            xm, s = slope(d['x'], d[k])
            ax[1, j].plot(xm, s, '.-', color=col, ms=3, lw=0.8)
        xc = cw.line_crossing(c)
        for a in ax[:, j]:
            if np.isfinite(xc):
                a.axvline(abs(xc), color='k', lw=0.8)
            if c in MF_EDGE:
                a.axvline(MF_EDGE[c], color='m', lw=0.8, ls=':')
            if c in D4_KINK:
                a.axvline(abs(D4_KINK[c]), color='c', lw=0.8, ls=':')
        sign = '-' if d['x'][0] < 0 else ''
        ax[0, j].set_title(f'{fixed} = {val:g}, {run} = {sign}|{run}|', fontsize=9)
        ax[1, j].set_xlabel(f'|{run}|')
    ax[0, 0].set_ylabel('rate')
    ax[1, 0].set_ylabel('slope along the cut')
    ax[0, 0].legend(fontsize=7)
    fig.suptitle(f'{args.model}: rate on cuts; black: line $d^2 + w^2/2 = 1$, magenta: mean-field '
                 'antiferromagnetic edge, cyan: d4 frame-switch kink', fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(args.out_root) / f'hcb_cuts_{args.model}.png', dpi=150)
    print(f'\nwrote {args.out_root}/hcb_cuts_{args.model}.{{npz,png}}')


if __name__ == '__main__':
    main()

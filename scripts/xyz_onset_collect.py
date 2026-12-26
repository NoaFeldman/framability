"""
Collect of the onset run of the dissipative XYZ rate
(scripts/xyz_rows_worker.py --preset onset; model xyz_g1, rows Jy = 1.125 .. 3,
Jx 0.4 .. 1.15 step 0.025, d8).

Question: the gain of the optimised d8 frame over rescaled Pauli switches on
at an onset Jx_on(Jy).  Does Jx_on follow the mean-field FM boundary
    Jx_c(Jy) = Jz - (g/4)^2 / (Jy - Jz)      (0.5 .. 0.969 on these rows)
or does it sit at a Jy-independent Jx (a frame effect)?

Per row:
    gain        rescaled Pauli - rate_8 (rescaled Pauli = exact product-weight
                optimum, recomputed from the generator; so is plain Pauli)
    onset       MAIN: hinge fit of the gain (continuous one-break fit, break b)
                in [t - --hinge_left, t + --hinge_right] around the threshold
                onset t (no threshold bias); cross-checks: for each threshold in
                --thresholds the Jx where the gain first exceeds it, linearly
                interpolated (biased right by about thr / slope)
    pauli kinks Jx of the slope jumps of rescaled Pauli itself (|jump| >
                --kink_jump): an onset within one step of one fails filter
                test 3
Third hypothesis, generator structure (scripts/xyz_onset_spectrum.py): along
each row the exceptional points (ep), real-part crossings of the slow modes
(cross) and switches of the oscillation-bound maximiser (bound) of the bond
generator.  Per kind: rms of (onset - nearest event of the row) and the
chance level (same rms for a uniform random onset in the window); a kind
matches if rms <= 1.5 grid steps and rms <= chance / 2.  Off with
--no_spectrum; a failure there is reported and the rest goes on.

d12 rows (worker --d12_rows): per such row the d8 and d12 onsets (hinge and
thresholds, d12 subset window only) and their shift (filter test 1).

Fit over rows (main onset = hinge):
    MF          rms of Jx_on - Jx_c(Jy) (no free parameter)
    const       rms of Jx_on - mean(Jx_on)
    shift       rms after the best common shift of the MF curve, and the shift
Verdict: 'follows MF' if rms_MF <= 1.5 grid steps and rms_const >= 2 rms_MF;
'Jy-independent' if rms_const <= 1.5 steps and rms_MF >= 2 rms_const; else
'undecided'.

Outputs (--out_root): xyz_onset_<model>.npz, xyz_onset_<model>.png (onset vs
Jy with MF curve; gain per row; slope per row).

Driver queries (print and exit), as in xyz_rows_collect.py:
    --count               "<points with every seed file> <points>"
    --round_gain D_EXT R  "<largest drop> <files>" of round R

Usage:
    python scripts/xyz_onset_collect.py --preset onset
    python scripts/xyz_onset_collect.py --preset onset --count
"""
from __future__ import annotations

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
from xyz_rows_collect import count, round_gain, mf_jx                     # noqa: E402
from rydberg_trace_collect import hinge_fit                                # noqa: E402


def read(args):
    jxs, jys = xw.fine_grid(args)
    fold = xw.folder(args)
    shape = (len(jys), len(jxs))
    dl = sorted(set(args.d_exts) | ({12} if args.d12_rows else set()))
    R = {m: np.full(shape, np.nan) for m in dl}
    pauli, weights = np.full(shape, np.nan), np.full(shape, np.nan)
    for i, r in xw.point_list(args):
        A = xw.generator(i, r, args)
        pauli[r, i] = pauli_rate(A.T)
        weights[r, i] = float(product_weight_optimum(A)[0])
        run = np.inf
        for m in dl:
            run = min(run, rcw.best_in(fold, i, r, m)[0])
            R[m][r, i] = run if np.isfinite(run) else np.nan
    return jxs, jys, R, pauli, weights


def onset_interp(x, gain, thr: float) -> float:
    """Jx where the gain first exceeds thr, interpolated linearly from the last
    finite point at or below thr before it; nan if never, or if the row
    starts above thr (the onset is left of the window)."""
    ok = np.isfinite(gain)
    hit = np.flatnonzero(ok & (gain > thr))
    if not len(hit):
        return np.nan
    k = int(hit[0])
    low = np.flatnonzero(ok[:k] & (gain[:k] <= thr))
    if not len(low):
        return np.nan
    j = int(low[-1])
    if gain[k] == gain[j]:
        return float(x[k])
    return float(x[j] + (thr - gain[j]) * (x[k] - x[j]) / (gain[k] - gain[j]))


def onset_hinge(x, gain, thr: float, left: float, right: float, b_step: float):
    """Break of the best continuous one-break fit of the gain around the
    threshold onset: (b, slope change, rms); nans if no onset."""
    t = onset_interp(x, gain, thr)
    if not np.isfinite(t):
        return np.nan, np.nan, np.nan
    return hinge_fit(x, gain, (t - left, t + right), b_step)


def kinks(x, y, jump: float) -> list:
    """Jx of the slope jumps of y larger than `jump` (grid-point positions)."""
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return []
    s = np.diff(y) / np.diff(x)
    d = np.diff(s)
    return [float(x[k + 1]) for k in np.flatnonzero(np.abs(d) > jump)]


def fits(jys, on, g: float, step: float) -> dict:
    ok = np.isfinite(on)
    out = {'n': int(ok.sum())}
    if ok.sum() < 3:
        out['verdict'] = f'undecided (only {ok.sum()} rows with an onset)'
        return out
    xc = np.array([mf_jx(float(y), g) for y in jys])
    res = on[ok] - xc[ok]
    out['rms_mf'] = float(np.sqrt(np.mean(res ** 2)))
    out['shift'] = float(np.mean(res))
    out['rms_shift'] = float(np.std(res))
    out['const'] = float(np.mean(on[ok]))
    out['rms_const'] = float(np.std(on[ok]))
    tol = 1.5 * step
    if out['rms_mf'] <= tol and out['rms_const'] >= 2 * out['rms_mf']:
        out['verdict'] = 'follows MF'
    elif out['rms_const'] <= tol and out['rms_mf'] >= 2 * out['rms_const']:
        out['verdict'] = 'Jy-independent'
    else:
        out['verdict'] = 'undecided'
    return out


def plot(jxs, jys, R, weights, ons, thresholds, pk, g: float, m: int, path: Path,
         hinge=None, plane=None) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    ax, gx, bx = axs
    yy = np.linspace(min(jys) - 0.05, max(jys) + 0.2, 400)
    yy = yy[yy > MODEL_XYZ_JZ + 0.06]
    ax.plot([mf_jx(float(y), g) for y in yy], yy, 'k:', lw=1.2, label='mean-field FM boundary')
    ax.axvline(MODEL_XYZ_JZ, color='0.75', lw=0.8, label=r'$J_x = J_z$')
    step = float(jxs[1] - jxs[0])
    for t, thr in enumerate(thresholds):
        ax.errorbar(ons[t], jys, xerr=step / 2, fmt='o', ms=4, capsize=2,
                    label=f'onset (gain > {thr:g})', color=f'C{t}')
    if hinge is not None:
        ax.plot(hinge, jys, 'D', color='k', ms=5, mfc='none', label='onset (hinge fit, main)')
    if plane:
        for k, (mk, col) in {'ep': ('s', 'C3'), 'cross': ('.', 'C4'), 'bound': ('^', 'C5')}.items():
            if k in plane and len(plane[k]):
                ax.plot(plane[k][:, 0], plane[k][:, 1], mk, color=col, ms=2.5, alpha=0.6,
                        label=f'generator {k}')
    for r, jy in enumerate(jys):
        for x in pk[r]:
            ax.plot(x, jy, 'x', color='0.5', ms=5)
    ax.plot([], [], 'x', color='0.5', label='rescaled-Pauli kink')
    ax.set_xlim(jxs[0] - step, jxs[-1] + step)
    ax.set_xlabel(r'$J_x/J_z$')
    ax.set_ylabel(r'$J_y/J_z$')
    ax.set_title('onset of the gain over rescaled Pauli', fontsize=10)
    ax.legend(fontsize=7)
    cmap = plt.get_cmap('viridis')
    for r, jy in enumerate(jys):
        c = cmap(r / max(len(jys) - 1, 1))
        gain = weights[r] - R[m][r]
        gx.plot(jxs, gain, marker='o', ms=2, lw=1, color=c, label=f'$J_y={jy:g}$')
        xc = mf_jx(float(jy), g)
        if jxs[0] <= xc <= jxs[-1]:
            gx.axvline(xc, color=c, ls=':', lw=0.8)
        bx.plot(0.5 * (jxs[1:] + jxs[:-1]), np.diff(R[m][r]) / np.diff(jxs),
                marker='o', ms=2, lw=1, color=c)
    gx.axhline(0, color='k', lw=0.6)
    for t, thr in enumerate(thresholds):
        gx.axhline(thr, color=f'C{t}', lw=0.6, ls='--')
    gx.set_xlabel(r'$J_x/J_z$')
    gx.set_ylabel(f'gain over rescaled Pauli (d{m})')
    gx.legend(fontsize=7, ncol=2)
    gx.set_title('dotted: mean-field boundary of each row', fontsize=10)
    bx.set_xlabel(r'$J_x/J_z$')
    bx.set_ylabel(rf'$\partial\mu_{{{m}}}/\partial J_x$')
    fig.suptitle(rf'dissipative XYZ, $\gamma/z = {g:g}$: onset of the optimised-frame gain vs '
                 'the mean-field transition', fontsize=11)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    p = xw.build_parser()
    p.description = __doc__
    p.add_argument('--count', action='store_true')
    p.add_argument('--round_gain', type=int, nargs=2, metavar=('D_EXT', 'ROUND'))
    p.add_argument('--thresholds', type=float, nargs='+', default=[0.01, 0.003])
    p.add_argument('--kink_jump', type=float, default=0.3)
    p.add_argument('--hinge_left', type=float, default=0.15)
    p.add_argument('--hinge_right', type=float, default=0.1)
    p.add_argument('--b_step', type=float, default=0.0025)
    p.add_argument('--no_spectrum', action='store_true')
    p.add_argument('--spec_dx', type=float, default=5e-4)
    args = xw.parse(p)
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
    m = max(args.d_exts)               # main d_ext of the full grid (8)
    jxs, jys, R, pauli, weights = read(args)
    step = float(args.jx_step)
    print(f'{args.model} onset run (g = {g:g}, d{m}): {int(np.isfinite(R[m]).sum())} of '
          f'{R[m].size} points have a rate; grid step {step:g}')
    ons = np.full((len(args.thresholds), len(jys)), np.nan)
    hin = np.full((3, len(jys)), np.nan)          # b, slope change, rms
    pk = []
    out = {'jx_vals': jxs, 'jy_rows': jys, 'g': g, 'thresholds': np.asarray(args.thresholds),
           'rate_pauli': pauli, 'rate_weights': weights}
    for mm in args.d_exts:
        out[f'rate_{mm}'] = R[mm]
        out[f'gain_{mm}'] = weights - R[mm]
    print(f'\n{"Jy":>6} {"MF Jx_c":>8} {"hinge":>8} ' + ' '.join(f'{"on>" + format(t, "g"):>9}' for t in args.thresholds)
          + f' {"max gain":>9}  rescaled-Pauli kinks')
    for r, jy in enumerate(jys):
        gain = weights[r] - R[m][r]
        for t, thr in enumerate(args.thresholds):
            ons[t, r] = onset_interp(jxs, gain, thr)
        hin[:, r] = onset_hinge(jxs, gain, args.thresholds[0], args.hinge_left,
                                args.hinge_right, args.b_step)
        pk.append(kinks(jxs, weights[r], args.kink_jump))
        flag = ''
        main_on = hin[0, r] if np.isfinite(hin[0, r]) else ons[0, r]
        if np.isfinite(main_on) and any(abs(main_on - x) <= step + 1e-9 for x in pk[-1]):
            flag = '  <- onset within one step of a rescaled-Pauli kink'
        mg = f'{np.nanmax(gain):9.4f}' if np.isfinite(gain).any() else f'{"no data":>9}'
        print(f'{jy:6g} {mf_jx(float(jy), g):8.4f} {hin[0, r]:8.4f} '
              + ' '.join(f'{v:9.4f}' for v in ons[:, r]) + f' {mg}  '
              + (', '.join(f'{x:g}' for x in pk[-1]) or '-') + flag)
    out['onset'] = ons
    out['onset_hinge'], out['onset_hinge_t'], out['onset_hinge_rms'] = hin
    main_on = np.where(np.isfinite(hin[0]), hin[0], ons[0])
    out['onset_main'] = main_on
    out['mf_jx'] = np.array([mf_jx(float(y), g) for y in jys])
    out['pauli_kinks'] = np.array([', '.join(f'{x:g}' for x in k) for k in pk])
    sets = [('hinge (main)', 'h', main_on)] + [(f'threshold {thr:g}', str(t), ons[t])
                                              for t, thr in enumerate(args.thresholds)]
    for name, t, on in sets:
        f = fits(jys, on, g, step)
        line = f'\n{name}: {f["n"]} rows; '
        if 'rms_mf' in f:
            line += (f'rms vs MF {f["rms_mf"]:.4f} (shifted by {f["shift"]:+.4f}: {f["rms_shift"]:.4f}), '
                     f'rms vs constant Jx {f["const"]:.4f}: {f["rms_const"]:.4f}; ')
        print(line + f'verdict: {f["verdict"]}')
        for k in ('rms_mf', 'shift', 'rms_shift', 'const', 'rms_const'):
            out[f'{k}_{t}'] = f.get(k, np.nan)
        out[f'verdict_{t}'] = f['verdict']
    # --- third hypothesis: generator structure -------------------------------
    plane = None
    if not args.no_spectrum:
        try:
            import xyz_onset_spectrum as xs
            lo, hi = float(jxs[0]), float(jxs[-1])
            ev_rows = [xs.row_events(args.model, float(y), lo, hi, dx=args.spec_dx) for y in jys]
            print(f'\ngenerator structure (events per row, dx {args.spec_dx:g}):')
            for kind in xs.KINDS:
                evs = [e[kind] for e in ev_rows]
                rms, n_used = xs.nearest_rms(main_on, jys, evs)
                ch = xs.chance_rms(evs, lo, hi)
                ok = np.isfinite(rms) and rms <= 1.5 * step and rms <= ch / 2
                print(f'  {kind:5s}: {sum(len(e) for e in evs)} events on {len(jys)} rows; '
                      f'rms (onset - nearest) {rms:.4f} on {n_used} rows, chance {ch:.4f} -> '
                      f'{"MATCHES" if ok else "no match"}')
                out[f'spec_{kind}_rms'], out[f'spec_{kind}_chance'] = rms, ch
                for r in range(len(jys)):
                    out[f'spec_{kind}_row{r}'] = evs[r]
            dense = np.arange(max(MODEL_XYZ_JZ + 0.02, float(min(jys)) - 0.1),
                              float(max(jys)) + 0.2, 0.02)
            plane = xs.plane_events(args.model, dense, lo, hi, dx=2 * args.spec_dx)
        except Exception as e:                              # noqa: BLE001
            print(f'\ngenerator structure: FAILED ({type(e).__name__}: {e}); rest unaffected')

    # --- d12 rows: filter test 1 ---------------------------------------------
    if args.d12_rows and 12 in R:
        print('\nd8 vs d12 on the d12 rows (window '
              f'{args.d12_jx[0]:g} .. {args.d12_jx[1]:g}):')
        win = (jxs >= args.d12_jx[0] - 1e-9) & (jxs <= args.d12_jx[1] + 1e-9)
        for r, jy in enumerate(jys):
            if not any(abs(jy - z) < 1e-9 for z in args.d12_rows):
                continue
            res = {}
            for mm in (m, 12):
                gain = np.where(win, weights[r] - R[mm][r], np.nan)
                hb = onset_hinge(jxs, gain, args.thresholds[0], args.hinge_left,
                                 args.hinge_right, args.b_step)[0]
                res[mm] = [hb] + [onset_interp(jxs, gain, thr) for thr in args.thresholds]
                out[f'd12row{r}_onsets_d{mm}'] = np.asarray(res[mm])
            n12 = int(np.isfinite(R[12][r][win]).sum())
            sh = res[12][0] - res[m][0]
            print(f'  Jy {jy:g}: hinge d{m} {res[m][0]:.4f}, d12 {res[12][0]:.4f} (shift {sh:+.4f}); '
                  + '; '.join(f'thr {thr:g}: {a:.4f} -> {b:.4f}' for thr, a, b in
                              zip(args.thresholds, res[m][1:], res[12][1:]))
                  + f'; {n12} d12 points; max d12 gain over d{m} '
                  + (f'{np.nanmax(R[m][r][win] - R[12][r][win]):.4f}' if n12 else 'n/a')
                  + ('  -> onset STABLE (<= 1 step)' if np.isfinite(sh) and abs(sh) <= step + 1e-9
                     else '  -> onset MOVES' if np.isfinite(sh) else ''))

    root = Path(args.out_root)
    tag = f'xyz_onset_{args.model}'
    np.savez(root / f'{tag}.npz', **out)
    plot(jxs, jys, R, weights, ons, args.thresholds, pk, g, m, root / f'{tag}.png',
         hinge=out['onset_hinge'], plane=plane)
    print(f'\nwrote {root}/{tag}.npz and {tag}.png')


if __name__ == '__main__':
    main()

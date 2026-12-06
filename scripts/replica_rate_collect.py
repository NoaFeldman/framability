"""
Collect scripts/replica_rate_worker.py and draw the two-replica rate figures.

Reads   <out_dir>/<model>_dim<d>/grid/pt_<ix>_<iy>.npz, .../line_<kind>/v_*.npz
        (the plan of the worker: pass the same --model --dims --stride
        --line_vals --line_fixed --out_dir)
Writes, per dim,
        <out_dir>/<model>_dim<d>_replica.npz
            grid_<key> (nx x ny), p1_vals, p2_vals, grid_label,
            line_<name>_x, line_<name>_<key>   (name: diag, p1_at_<c>,
            p2_at_<c>; grid points on the line included)
        <out_dir>/<model>_dim<d>_replica_grid.png
            row 1: Pauli (x) Pauli | exact weighted Pauli | exact weights on
                   the noise / field eigenbasis | best two-replica frame
            row 2: mean (single replica) | gain over one realisation
                   (2 x noise-free rate - two-replica rate) | two replicas -
                   mean | two replicas / (2 x noise-free rate)
        <out_dir>/<model>_dim<d>_replica_lines.png
            every line on log-log axes: two-replica rates, the level
            2 x (noise-free rate), a 1/x guide
and prints the checks: generator residuals, plain rate = 2 x noise-free Pauli
rate, mean in the marginal frame <= two-replica rate (with the status text of
the points that have no value), what the cross-evaluation stage
(scripts/replica_rate_xeval.py) changed, the power law on the lines.

All rates are per bond.  Derived keys:
    mu_w_eig         min(mu_w_noise, mu_w_field)
    mean_best        min(mean_pauli, mean_w4, mean_d4, best stored panel rate)
    real2            2 x min(real_pauli, real_w4, real_d4): lower bound on the
                     cost of two copies of ONE noise realisation
    gain             real2 - rate_replica_16
    ratio            rate_replica_16 / real2
    excess_mean      rate_replica_16 - mean_best
    excess_marginal  rate_replica_16 - mean_marginal_16   (>= 0 when chk_lemma = 0)

Usage:
    python scripts/replica_rate_collect.py
    python scripts/replica_rate_collect.py --dims 1 --stride 5 --no_plot
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import MODELS                              # noqa: E402
from rate_gopt_collect import _panel, CONTOUR_TOL                        # noqa: E402
from replica_rate_worker import (add_plan_args, build_plan, point_file,  # noqa: E402
                                 dim_tag, line_specs)

SCALARS = ('rate_replica_16', 'mu_plain', 'mu_bell', 'mu_noise', 'mu_field',
           'mu_prod', 'mu_w_pauli', 'mu_w_bell', 'mu_w_noise', 'mu_w_field',
           'mu_w_prod', 'mu_rw', 'mu_seed', 'mu_polish', 'mu_reference',
           'mean_pauli', 'mean_w4', 'mean_d4', 'mean_stab3', 'mean_marginal_16',
           'real_pauli', 'real_w4', 'real_d4', 'chk_independent',
           'chk_embedding', 'chk_trace', 'chk_lemma', 't_ref', 't_replica',
           # written by scripts/replica_rate_xeval.py (absent before that stage)
           'rate_first_16', 'mu_xeval', 'marginal_cols_16', 'xeval_rounds',
           't_xeval')
DERIVED = ('stored_mean_best', 'mu_w_eig', 'mean_best', 'real2', 'gain', 'ratio',
           'excess_mean', 'excess_marginal')
KEYS = SCALARS + DERIVED
NAN = float('nan')


def _fmin(*vals) -> float:
    v = [float(x) for x in vals if x is not None and np.isfinite(x)]
    return min(v) if v else NAN


def line_name(kind: str, fixed) -> str:
    return kind if fixed is None else f'{kind}_at_{fixed:g}'


def read_point(f: Path) -> dict:
    d = np.load(f, allow_pickle=True)
    rec: dict = {}
    for k in SCALARS:
        if k in d.files:
            try:
                rec[k] = float(d[k])
            except (TypeError, ValueError):
                pass
    stored = []
    for k in d.files:
        if k.startswith('stored_mean_'):
            try:
                stored.append(float(d[k]))
            except (TypeError, ValueError):
                pass
    rec['stored_mean_best'] = _fmin(*stored)
    rec['label'] = str(d['label_16']) if 'label_16' in d.files else ''
    rec['marginal_status'] = (str(d['marginal_status_16'])
                              if 'marginal_status_16' in d.files else '')
    g = rec.get
    rate = g('rate_replica_16', NAN)
    rec['mu_w_eig'] = _fmin(g('mu_w_noise'), g('mu_w_field'))
    rec['mean_best'] = _fmin(g('mean_pauli'), g('mean_w4'), g('mean_d4'),
                             rec['stored_mean_best'])
    rec['real2'] = 2.0 * _fmin(g('real_pauli'), g('real_w4'), g('real_d4'))
    rec['gain'] = rec['real2'] - rate
    rec['ratio'] = rate / rec['real2'] if rec['real2'] > 1e-12 else NAN
    rec['excess_mean'] = rate - rec['mean_best']
    rec['excess_marginal'] = rate - g('mean_marginal_16', NAN)
    return rec


def load_dim(model: str, dim: float, plan, out_dir):
    """[(plan point, record)] of every point of this dim found on disk."""
    recs = []
    n_plan = 0
    for pt in plan:
        if pt['dim'] != dim:
            continue
        n_plan += 1
        f = point_file(out_dir, model, pt)
        if not f.exists():
            continue
        try:
            recs.append((pt, read_point(f)))
        except Exception as e:                              # noqa: BLE001
            print(f'  warning: {f}: {e}', flush=True)
    return recs, n_plan


def grid_arrays(model: str, recs, stride: int) -> dict:
    spec = MODELS[model]
    gix = list(range(0, spec.N_X, stride))
    giy = list(range(0, spec.N_Y, stride))
    nx, ny = len(gix), len(giy)
    g = {k: np.full((nx, ny), NAN) for k in KEYS}
    label = np.full((nx, ny), '', dtype=object)
    status = np.full((nx, ny), '', dtype=object)
    for pt, rec in recs:
        if pt['kind'] != 'grid':
            continue
        i, j = gix.index(pt['ix']), giy.index(pt['iy'])
        for k in KEYS:
            if k in rec:
                g[k][i, j] = rec[k]
        label[i, j] = rec['label']
        status[i, j] = rec.get('marginal_status', '')
    g['p1_vals'] = np.asarray(spec.p1_vals[gix], float)
    g['p2_vals'] = np.asarray(spec.p2_vals[giy], float)
    g['label'] = label.astype(str)
    g['marginal_status'] = status.astype(str)
    return g


def line_arrays(recs, kind: str, fixed) -> dict:
    """Every point on the line (grid points included), sorted by its value."""
    pts = {}
    for pt, rec in recs:
        p1, p2 = pt['p1'], pt['p2']
        if kind == 'diag':
            on, x = abs(p1 - p2) < 1e-9, p1
        elif kind == 'p1':
            on, x = abs(p2 - fixed) < 1e-9, p1
        else:
            on, x = abs(p1 - fixed) < 1e-9, p2
        if on:
            pts.setdefault(round(float(x), 9), rec)
    xs = sorted(pts)
    out = {'x': np.array(xs, float)}
    for k in KEYS:
        out[k] = np.array([pts[x].get(k, NAN) for x in xs], float)
    return out


def power_law(x, y, x_min: float = 8.0) -> float:
    """Slope of log y against log x over x >= x_min, y > 0 (nan if < 3 points)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y) & (y > 1e-9) & (x >= x_min)
    if ok.sum() < 3:
        return NAN
    return float(np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0])


LATTICE = {1.0: '1D chain', 2.0: '2D square lattice', 3.0: '3D cubic lattice'}


def model_title(spec, dim) -> str:
    """spec.title with its lattice wording replaced by the lattice of this
    run (the titles of the chain models say '1D chain' whatever --dims is)."""
    name = LATTICE.get(float(dim), f'lattice dimension {float(dim):g}')
    title = spec.title
    for old in LATTICE.values():
        if old in title:
            return title.replace(old, name)
    return title


def line_title(spec, kind: str, fixed, tex: bool = False) -> str:
    n1, n2 = (spec.p1_label, spec.p2_label) if tex else (spec.p1_name, spec.p2_name)
    if kind == 'diag':
        return f'{n1} = {n2} = x'
    if kind == 'p1':
        return f'{n1} = x,  {n2} = {fixed:g}'
    return f'{n2} = x,  {n1} = {fixed:g}'


def summary(model: str, dim: float, recs, n_plan: int, lines: dict, specs) -> None:
    spec = MODELS[model]
    print(f'[{model} {dim_tag(dim)}] {len(recs)}/{n_plan} points', flush=True)
    if not recs:
        return
    R = {k: np.array([rec.get(k, NAN) for _, rec in recs], float) for k in KEYS}
    for k in ('chk_independent', 'chk_embedding', 'chk_trace', 'chk_lemma'):
        if np.isfinite(R[k]).any():
            print(f'  {k}: max {np.nanmax(R[k]):.2e}', flush=True)
    d = np.abs(R['mu_plain'] - 2.0 * R['real_pauli'])
    if np.isfinite(d).any():
        print(f'  plain two-replica Pauli vs 2 x noise-free Pauli: max |diff| '
              f'{np.nanmax(d):.2e} (exact for Pauli-term models)', flush=True)
    lem = np.isfinite(R['excess_marginal']) & (R['chk_lemma'] < 1e-9)
    if lem.any():
        bad = int((R['excess_marginal'][lem] < -1e-6).sum())
        print(f'  mean in the marginal frame <= two-replica rate: violated at '
              f'{bad}/{int(lem.sum())} points (min margin '
              f'{R["excess_marginal"][lem].min():.3e})', flush=True)
    # why the lemma check has no value where it has none (status text of
    # marginal_mean_rate; files of the first run carry none)
    stat: dict = {}
    for _, rec in recs:
        s = rec.get('marginal_status', '')
        key = 'no status stored' if not s else s.split(':')[0].split(' (')[0]
        stat[key] = stat.get(key, 0) + 1
    print('  lemma check status: ' + ', '.join(
        f'{k} {v}' for k, v in sorted(stat.items(), key=lambda t: -t[1])),
        flush=True)
    for _, rec in recs:
        s = rec.get('marginal_status', '')
        if s and not s.startswith('ok'):
            print(f'    first failure: {s}', flush=True)
            break
    # the cross-evaluation stage (scripts/replica_rate_xeval.py)
    first = R['rate_first_16']
    seen = np.isfinite(R['xeval_rounds'])
    if seen.any():
        better = np.isfinite(first) & (first - R['rate_replica_16'] > 1e-6)
        drop = (first - R['rate_replica_16'])[better]
        print(f'  cross-evaluation: {int(seen.sum())}/{len(recs)} points handled '
              f'(last round {int(np.nanmax(R["xeval_rounds"]))}), frame replaced '
              f'at {int(better.sum())}'
              + (f', rate lowered by up to {drop.max():.4f} (median '
                 f'{np.median(drop):.4f})' if better.any() else ''), flush=True)
    else:
        print('  cross-evaluation: not run on these files', flush=True)
    rate, real2, mean = R['rate_replica_16'], R['real2'], R['mean_best']
    ok = np.isfinite(rate) & np.isfinite(real2)
    if ok.any():
        gain = real2[ok] - rate[ok]
        print(f'  two replicas vs one realisation (2 x noise-free): lower at '
              f'{int((gain > 1e-6).sum())}/{int(ok.sum())} points, max gain '
              f'{gain.max():.4f}, smallest ratio {np.nanmin(R["ratio"][ok]):.4f}, '
              f'at floor (rate < {CONTOUR_TOL:g}) at '
              f'{int((np.abs(rate[ok]) < CONTOUR_TOL).sum())} points', flush=True)
    ok = np.isfinite(rate) & np.isfinite(mean)
    if ok.any():
        ex = rate[ok] - mean[ok]
        print(f'  two replicas vs mean (best d4 / stored): above at '
              f'{int((ex > 1e-6).sum())}/{int(ok.sum())} points, below at '
              f'{int((ex < -1e-6).sum())} (possible only against references '
              f'with fewer than 16 elements), median excess {np.median(ex):.4f}',
              flush=True)
    labels: dict = {}
    for _, rec in recs:
        key = rec['label'].split('+')[0].split('~')[0]
        labels[key] = labels.get(key, 0) + 1
    print('  best frame grew from: ' + ', '.join(
        f'{k} {v}' for k, v in sorted(labels.items(), key=lambda t: -t[1])),
        flush=True)
    for kind, fixed in specs:
        L = lines[line_name(kind, fixed)]
        if len(L['x']) == 0:
            continue
        print(f'  line {line_title(spec, kind, fixed)}: slope of log rate vs '
              f'log x (x >= 8): best frame '
              f'{power_law(L["x"], L["rate_replica_16"]):.3f}, weighted '
              f'eigenbasis {power_law(L["x"], L["mu_w_eig"]):.3f}, weighted '
              f'Pauli {power_law(L["x"], L["mu_w_pauli"]):.3f}', flush=True)
        print('          x     best   x*best  w.eigen  w.Pauli    plain     '
              'mean   2*real', flush=True)
        for i, x in enumerate(L['x']):
            b = L['rate_replica_16'][i]
            print(f'    {x:7.3f} {b:8.5f} {x * b:8.4f} {L["mu_w_eig"][i]:8.5f} '
                  f'{L["mu_w_pauli"][i]:8.5f} {L["mu_plain"][i]:8.5f} '
                  f'{L["mean_best"][i]:8.5f} {L["real2"][i]:8.5f}', flush=True)


def plot_grid(model: str, dim: float, g: dict, n_found: int, n_plan: int,
              png: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    spec = MODELS[model]
    xv, yv = g['p1_vals'], g['p2_vals']
    if len(xv) < 2 or len(yv) < 2:
        return
    fig, ax = plt.subplots(2, 4, figsize=(22.4, 9.6), constrained_layout=True)
    fig.suptitle(f'{model_title(spec, dim)}\ntwo-replica noise average, lattice '
                 f'dimension {float(dim):g}, per-bond rates (white: rate $=0$; '
                 f'{n_found}/{n_plan} points)', fontsize=12)
    F = g['rate_replica_16']
    n0 = int((np.abs(F) < CONTOUR_TOL).sum())
    _panel(fig, ax[0, 0], spec, xv, yv, g['mu_plain'],
           r'two replicas: Pauli $\otimes$ Pauli')
    _panel(fig, ax[0, 1], spec, xv, yv, g['mu_w_pauli'],
           'two replicas: weighted Pauli (exact)')
    _panel(fig, ax[0, 2], spec, xv, yv, g['mu_w_eig'],
           'two replicas: weighted noise / field eigenbasis')
    _panel(fig, ax[0, 3], spec, xv, yv, F,
           f'two replicas: best frame, $m=16$  ({n0} pts at floor)')
    _panel(fig, ax[1, 0], spec, xv, yv, g['mean_best'],
           r'mean (one replica): best of $d_{\rm ext}=4$ and stored')
    _panel(fig, ax[1, 1], spec, xv, yv, g['gain'],
           r'gain over one realisation: $2\mu_{\rm free}-\mu_{\rm rep}$',
           floor=None, cmap='coolwarm', symmetric=True)
    _panel(fig, ax[1, 2], spec, xv, yv, g['excess_mean'],
           r'price of the second moment: $\mu_{\rm rep}-\mu_{\rm mean}$',
           floor=None, cmap='coolwarm', symmetric=True)
    _panel(fig, ax[1, 3], spec, xv, yv, g['ratio'],
           r'$\mu_{\rm rep}\,/\,2\mu_{\rm free}$', floor=None)
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f'  wrote {png}', flush=True)


def plot_lines(model: str, dim: float, lines: dict, specs, png: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    spec = MODELS[model]
    specs = [s for s in specs if len(lines[line_name(*s)]['x']) > 0]
    if not specs:
        return
    ncol = min(3, len(specs))
    nrow = (len(specs) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.8 * ncol, 4.8 * nrow),
                             constrained_layout=True, squeeze=False)
    fig.suptitle(f'{model_title(spec, dim)}\ntwo-replica noise average, lattice '
                 f'dimension {float(dim):g}, per-bond rates along lines',
                 fontsize=12)
    flat = list(axes.ravel())
    for ax in flat[len(specs):]:
        ax.set_axis_off()
    for ax, (kind, fixed) in zip(flat, specs):
        L = lines[line_name(kind, fixed)]
        x = L['x']
        ax.set_title(line_title(spec, kind, fixed, tex=True), fontsize=10)
        ax.set_xlabel('x')
        ax.set_ylabel('rate per bond')
        pos = x > 0
        for key, style, lab in (
                ('rate_replica_16', 'o-', 'two replicas, best frame'),
                ('mu_w_eig', '^--', 'two replicas, weighted eigenbasis'),
                ('mu_w_pauli', 's--', 'two replicas, weighted Pauli'),
                ('mu_plain', ':', r'two replicas, Pauli $\otimes$ Pauli'),
                ('real2', '-.', r'one realisation: $2\times$ noise-free rate'),
                ('mean_best', 'x', 'mean (zero where not shown)')):
            y = L[key]
            # the mean is zero up to the optimiser's residual: below the zero
            # tolerance of the panels it is not drawn ("zero where not shown")
            floor = CONTOUR_TOL if key == 'mean_best' else 1e-12
            ok = pos & np.isfinite(y) & (y > floor)
            if ok.any():
                ax.loglog(x[ok], y[ok], style, label=lab, markersize=5)
        y = L['rate_replica_16']
        ok = pos & np.isfinite(y) & (y > 1e-12)
        if ok.any():
            x0, y0 = x[ok][-1], y[ok][-1]
            xs = np.array([x[ok].min(), x0])
            ax.loglog(xs, y0 * x0 / xs, color='gray', linewidth=0.8,
                      label=r'$\propto 1/x$')
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(fontsize=7)
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f'  wrote {png}', flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    add_plan_args(p)
    p.add_argument('--no_plot', action='store_true')
    args = p.parse_args()
    plan = build_plan(args.model, args.dims, args.stride, args.line_vals,
                      args.line_fixed)
    specs = line_specs(args.line_fixed)
    out_dir = Path(args.out_dir)
    any_found = False
    for dim in [float(d) for d in args.dims]:
        recs, n_plan = load_dim(args.model, dim, plan, out_dir)
        g = grid_arrays(args.model, recs, args.stride)
        lines = {line_name(k, c): line_arrays(recs, k, c) for k, c in specs}
        summary(args.model, dim, recs, n_plan, lines, specs)
        if not recs:
            continue
        any_found = True
        base = out_dir / f'{args.model}_{dim_tag(dim)}_replica'
        save = {f'grid_{k}': g[k] for k in KEYS}
        save.update(p1_vals=g['p1_vals'], p2_vals=g['p2_vals'],
                    grid_label=g['label'],
                    grid_marginal_status=g['marginal_status'])
        for name, L in lines.items():
            save[f'line_{name}_x'] = L['x']
            for k in KEYS:
                save[f'line_{name}_{k}'] = L[k]
        np.savez(f'{base}.npz', model=args.model, dim=dim, stride=args.stride,
                 line_fixed=np.asarray(args.line_fixed, float), **save)
        print(f'  wrote {base}.npz', flush=True)
        if not args.no_plot:
            n_grid = sum(1 for pt, _ in recs if pt['kind'] == 'grid')
            n_grid_plan = sum(1 for pt in plan
                              if pt['dim'] == dim and pt['kind'] == 'grid')
            plot_grid(args.model, dim, g, n_grid, n_grid_plan,
                      Path(f'{base}_grid.png'))
            plot_lines(args.model, dim, lines, specs, Path(f'{base}_lines.png'))
    if not any_found:
        sys.exit('no points found')


if __name__ == '__main__':
    main()

"""
Rate vs d_ext from the framability-rate package, test of run_dext_scan
against the research run (models, points and variants: dextpkg_config.py).

    python scripts/dextpkg.py reference                    (local, once)
    python scripts/dextpkg.py plan
    python scripts/dextpkg.py run --stage full --variant default --task_id 0
    python scripts/dextpkg.py collect --stage full --workers 4

run: one chain (default) or one d_ext (global) per task; every d_ext is written as soon as it is done, so a
resubmitted chain resumes.  collect: loads the chains through run_dext_scan, REFINE neighbour
passes along d_ext, checks the best frames with the independent solver of the
package tests, writes results_dextpkg/<stage>/{<panel>_<variant>.json,
summary.txt, rate_vs_dext_{package,compare}.{png,pdf}}.  It never computes a
missing point.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                                       # noqa: E402

import dextpkg_config as cfg                                             # noqa: E402

TOL_ABS, TOL_REL = 1e-3, 0.01         # "reaches" the research value within these
CHECK_COMPLEX_D = 6                   # independent bracket of complex frames up to here


def _generator(panel, point):
    from framability_rate import bond_generator
    from framability_rate.sweep import _build
    P = cfg.PANELS[panel]
    return np.real(bond_generator(**_build(P['model'], dict(P['fixed'], **point)))).T


def _check(job):
    """(panel, point index, d_ext index, difference to the independent
    solver); nan for a complex frame that is too large to check."""
    panel, p, j, point, S, rate = job
    sys.path.insert(0, str(cfg.ROOT / 'framability-rate' / 'tests'))
    from conftest import independent_rate
    S = np.asarray(S)
    if np.iscomplexobj(S) and np.max(np.abs(S.imag)) < 1e-14:
        S = S.real
    A = _generator(panel, point)
    if np.iscomplexobj(S):
        if S.shape[1] > CHECK_COMPLEX_D:
            return panel, p, j, np.nan
        lo, up = independent_rate(np.kron(S, S), A, n_phase=32)
    else:
        lo, up = independent_rate(np.kron(S, S), A)
    return panel, p, j, max(lo - rate, rate - up, 0.0)


def cmd_reference(_):
    root = cfg.ROOT / 'results_dext_reference_20261231'
    src = {'model10': cfg.ROOT / 'results_model10_rate/model10_dext_scan/summary.npz'}
    out = {}
    for panel in cfg.PANELS:
        z = np.load(src.get(panel, root / panel / 'summary.npz'), allow_pickle=True)
        out[panel] = dict(points=np.column_stack([z['p1'], z['p2']]).tolist(),
                          d_ext=z['d_ext'].tolist(), rate=z['rate'].tolist(),
                          converged=z['converged'].tolist())
    cfg.REFERENCE.write_text(json.dumps(out))
    for panel in cfg.PANELS:
        print(panel, np.round(cfg.reference(panel, 'full'), 4).tolist())


def cmd_plan(_):
    for stage in cfg.D_EXTS:
        for v in cfg.VARIANTS:
            c = cfg.jobs(stage, v)
            print(f'{stage} {v}: {len(c)} array tasks, {sum(len(t) for *_, t in c)} points')


def cmd_run(a):
    from framability_rate.sweep import _task_file, _write_json, evaluate_chain, evaluate_task
    todo = [j for v in ([a.variant] if a.variant else cfg.VARIANTS)
            for j in cfg.jobs(a.stage, v)]
    name, od, tasks = todo[a.task_id]
    od.mkdir(parents=True, exist_ok=True)
    print(f'[dextpkg {a.stage}] task {a.task_id}: {name}', flush=True)
    t = time.time()
    # one d_ext more at a time: finished ones are reloaded from od
    for n in range(1, len(tasks) + 1):
        f = _task_file(od, tasks[n - 1])
        if tasks[0]['chain'] is not None:
            r = evaluate_chain({'tasks': tasks[:n], 'out_dir': str(od)})[-1]
        elif f.exists():
            print(f'  {f} exists, skipped', flush=True)
            continue
        else:
            r = evaluate_task(tasks[0])
            _write_json(f, r)
        print(f'  d_ext {tasks[n - 1]["d_ext"]:2d}: rate {r["rate"]:.6f}  start '
              f'{(r.get("info") or {}).get("start")}  {time.time() - t:.0f} s', flush=True)


def _missing(stage):
    from framability_rate.sweep import _task_file
    return [f'{name}, d_ext {t["d_ext"]}' for v in cfg.VARIANTS
            for name, od, ts in cfg.jobs(stage, v) for t in ts if not _task_file(od, t).exists()]


def cmd_collect(a):
    from framability_rate import plot_dext_panels, run_dext_scan
    miss = _missing(a.stage)
    if miss:
        raise SystemExit(f'{len(miss)} points are missing, resubmit the arrays:\n  '
                         + '\n  '.join(miss))
    root = cfg.OUT_ROOT / a.stage
    d = np.array(cfg.D_EXTS[a.stage])
    res, jobs, lines = {}, [], []
    for panel in cfg.PANELS:
        for variant in cfg.VARIANTS:
            pos, kw = cfg.scan_args(panel, variant, a.stage)
            r = run_dext_scan(*pos, **kw, refine_passes=a.refine_passes,
                              max_workers=a.workers, progress=True,
                              out_dir=cfg.out_dir(panel, variant, a.stage))
            r.save(root / f'{panel}_{variant}.json')
            res[panel, variant] = r
            jobs += [(panel, p, j, q, r.frames[0][p][j], float(r.rates[0, p, j]))
                     for p, q in enumerate(r.points) for j in range(len(r.d_exts))]
    with ProcessPoolExecutor(a.workers) as ex:
        checks = [(*k[:3], k[3]) for k in ex.map(_check, jobs)]
    diffs = np.array([c[3] for c in checks])
    lines += [f'stage {a.stage}, d_ext {d.tolist()}, refinement passes {a.refine_passes}',
              f'independent solver: {np.sum(np.isfinite(diffs))} of {diffs.size} frames '
              f'checked, largest difference {np.nanmax(diffs):.1e}', '']
    best, reach, bad = {}, {}, float(np.nanmax(diffs)) > 1e-5
    for panel in cfg.PANELS:
        # every run on the d_ext grid of the default one, nested in d_ext
        runs = {}
        for v in cfg.VARIANTS:
            r = res[panel, v]
            full = np.full((len(r.points), len(d)), np.inf)
            full[:, [d.tolist().index(m) for m in r.d_exts]] = r.rates[0]
            runs[v] = np.fmin.accumulate(full, axis=1)
        ref = cfg.reference(panel, a.stage)
        best[panel] = C = np.fmin.reduce(list(runs.values()))
        reach[panel] = C <= ref + np.maximum(TOL_ABS, TOL_REL * ref)
        lines += [f'== {panel}: {int(reach[panel].sum())} of {C.size} values reach the '
                  f'research value; package - research: min {np.min(C - ref):+.4f}, '
                  f'median {np.median(C - ref):+.4f}, max {np.max(C - ref):+.4f}']
        bad |= bool(np.any(C > 2 * ref + 0.05))          # broken, not just less converged
        for p in range(len(C)):
            lines.append('  ' + res[panel, 'default'].point_label(p))
            for lab, row in (('research', ref), *runs.items()):
                lines.append(f'    {lab:9s}' + ' '.join(f'{v:8.4f}' for v in row[p]))
        for v in cfg.VARIANTS:
            if cfg.scan_args(panel, v, a.stage)[1]['restarts'] > 1:
                lines.append(f'  {v}: restarts agree (converged) {res[panel, v].converged[0].tolist()}')
            lines.append(f'  {v}: refine log {res[panel, v].refine}, hours per d_ext '
                         f'{np.round(res[panel, v].times[0].sum(0) / 3600, 2).tolist()}')
        lines.append('')
    (root / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [cfg.PANELS[k]['names'] for k in cfg.PANELS]
    titles = [cfg.PANELS[k]['title'] for k in cfg.PANELS]
    fig, _ = plot_dext_panels([res[k, 'default'] for k in cfg.PANELS], titles=titles, names=names)
    figs = {'rate_vs_dext_package': fig}
    # filled marker: reaches the research value, open: above it
    fig, axes = plt.subplots(1, len(best), figsize=(4.6 * len(best), 4.0),
                             constrained_layout=True)
    for ax, panel in zip(axes, cfg.PANELS):
        ref = cfg.reference(panel, a.stage)
        for p, row in enumerate(best[panel]):
            c, ok = f'C{p}', reach[panel][p]
            ax.plot(d, ref[p], '--x', color=c, lw=1.0, ms=5, alpha=0.6)
            ax.plot(d, row, '-', color=c, lw=1.4,
                    label=res[panel, 'default'].point_label(p, cfg.PANELS[panel]['names']))
            ax.plot(d[ok], row[ok], 'o', color=c, ms=5.5)
            ax.plot(d[~ok], row[~ok], 'o', mfc='white', mec=c, ms=5.5)
        ax.set_title(cfg.PANELS[panel]['title'], fontsize=10)
        ax.set_xlabel(r'$d_{\rm ext}$')
        ax.set_xticks(d)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel(r'$\mu^*$ (package: solid, research: dashed)')
    figs['rate_vs_dext_compare'] = fig
    for k, f in figs.items():
        for ext in ('png', 'pdf'):
            f.savefig(root / f'{k}.{ext}', dpi=200)
    print(f'wrote {root}/rate_vs_dext_*.png/.pdf')
    if bad:
        raise SystemExit('CHECK FAILED: a rate disagrees with the independent solver or is '
                         'far above the research value')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('reference').set_defaults(fn=cmd_reference)
    sub.add_parser('plan').set_defaults(fn=cmd_plan)
    s = sub.add_parser('run')
    s.add_argument('--stage', choices=list(cfg.D_EXTS), required=True)
    s.add_argument('--variant', choices=cfg.VARIANTS, default=None,
                   help='default: the tasks of all variants, one after the other')
    s.add_argument('--task_id', type=int, required=True)
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser('collect')
    s.add_argument('--stage', choices=list(cfg.D_EXTS), required=True)
    s.add_argument('--workers', type=int, default=1)
    s.add_argument('--refine_passes', type=int, default=1)
    s.set_defaults(fn=cmd_collect)
    a = ap.parse_args()
    a.fn(a)


if __name__ == '__main__':
    main()

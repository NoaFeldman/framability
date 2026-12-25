"""
Stage 2 of the model10 package test (scripts/m10pkg_config.py): one job on
one node.  For every scan, the package driver (run_panel, run_sweep,
run_dext_scan, run_norm_scan) is called with the out_dir of stage 1: the
finished points are loaded (a missing point or chain is computed here), then
the neighbour-refinement passes run on --workers processes (refinement files
are written as well, so a killed collect job resumes).  Writes

    results_m10pkg/<scan>.json                       (the result object)
    results_m10pkg/figures/m10_panel.{png,pdf}        zero-rate diagram
    results_m10pkg/figures/m10_line.{png,pdf}         rate along Delta2 = 1.5
    results_m10pkg/figures/m10_line_logy.{png,pdf}
    results_m10pkg/figures/m10_dext.{png,pdf}         rate vs d_ext at (0.45, 1.5)
    results_m10pkg/figures/m10_dext_logy.{png,pdf}
    results_m10pkg/figures/m10_norm.{png,pdf}         rate | exponent | N mu* vs w_min

and prints a short summary (zero-rate counts, the d_ext convergence flags,
the norm-scan exponents).

Usage (normally from scripts/m10pkg_collect.slurm.sh):
    python scripts/m10pkg_collect.py --workers 32 --refine_passes 3
    python scripts/m10pkg_collect.py --scans dext norm --workers 8
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m10pkg_config as cfg                                              # noqa: E402

import matplotlib                                                        # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402

from framability_rate import (plot_dext_panels, plot_norm_panels,       # noqa: E402
                              plot_panels, run_dext_scan, run_norm_scan, run_panel,
                              run_sweep)

ZERO_TOL = 1e-5
RESULT_DIR = cfg.OUT_ROOT          # --result_dir: json files and figures go there


def save(fig, name):
    d = RESULT_DIR / 'figures'
    d.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(d / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {d / name}.png/.pdf', flush=True)


def run(name, args):
    kw = dict(cfg.scan_kwargs(name), refine_passes=args.refine_passes,
              refine_tol=args.refine_tol, max_workers=args.workers,
              out_dir=cfg.out_dir(name), progress=args.progress)
    runner = {'panel': run_panel, 'line': run_sweep, 'dext': run_dext_scan,
              'norm': run_norm_scan}[name]
    print(f'[{name}] loading stage 1, refining ({args.refine_passes} passes)', flush=True)
    res = runner(**kw)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    res.save(RESULT_DIR / f'{name}.json')
    if res.refine:
        print(f'  refine: {res.refine}', flush=True)
    return res


def figures_panel(res):
    best = res.nested_rates()
    for lab, r in zip(res.labels, best):
        print(f'  {lab}: {int(np.sum(r <= ZERO_TOL))} of {r.size} points at zero', flush=True)
    paper = [s for s in res.labels if not s.startswith('Weighted')]
    fig, axes = plot_panels([res], titles=[r'model 10, $J=h=1$, square lattice'],
                            ncols=1, panel_size=4.0, letters=False,
                            xlabels=[r'$\Delta_1$'], ylabels=[r'$\Delta_2$'],
                            series=paper, zero_tol=ZERO_TOL)
    save(fig, 'm10_panel')


def figures_line(res):
    for logy, tag in ((False, ''), (True, '_logy')):
        fig, ax = res.plot(logy=logy,
                           title=rf'model 10, $\Delta_2={cfg.LINE_DELTA2:g}$, $J=h=1$')
        ax.set_xlabel(r'$\Delta_1$')
        ax.legend(fontsize=7, frameon=False)
        save(fig, f'm10_line{tag}')


def figures_dext(res):
    print(f'  rates (nested): {np.round(res.nested_rates()[0, 0], 5)}', flush=True)
    print(f'  converged:      {res.nested_converged()[0, 0]}', flush=True)
    for logy, tag in ((False, ''), (True, '_logy')):
        fig, axes = plot_dext_panels([res], titles=['model 10'], names=cfg.TEX, logy=logy)
        save(fig, f'm10_dext{tag}')


def figures_norm(res):
    zw = res.zero_w(zero_tol=ZERO_TOL)
    tail = res.tail_exponent(n_tail=4, zero_tol=ZERO_TOL)
    for i, lab in enumerate(res.labels):
        print(f'  {lab}: rate(w_min=1) {res.rates[i, 0, 0]:.5g}, '
              f'rate(w_min={res.w_mins[-1]:.0e}) {res.nested_rates()[i, 0, -1]:.5g}, '
              f'zero from w_min {zw[i, 0]:.3g}, tail exponent {tail[i, 0]:.3g}, '
              f'smallest norm used {np.nanmin(res.min_norms[i, 0]):.3g}', flush=True)
    fig, axes = plot_norm_panels([res], kinds=('rate', 'exponent', 'extensive'),
                                 titles=['model 10'], names=cfg.TEX, zero_tol=ZERO_TOL)
    save(fig, 'm10_norm')


def check_complete():
    """Stop unless every stage-1 point and cross-seeding round is on disk (the
    drivers would otherwise compute what is missing inside this job)."""
    import m10pkg_plan as plan                                           # noqa: E402
    items, n_stale = plan.stage1_remaining()
    left = sum(n for _, _, n in items)
    if left or n_stale:
        raise SystemExit(f'[m10pkg collect] stage 1 is not finished: {left} points '
                         f'missing, {n_stale} of them from an older search revision')
    for rnd in range(3):
        n = len(plan.cross_remaining(rnd))
        if n:
            raise SystemExit(f'[m10pkg collect] cross round {rnd} is not finished: '
                             f'{n} points missing')
    print('[m10pkg collect] all points and cross rounds are on disk', flush=True)


def main():
    global RESULT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--scans', nargs='*', default=list(cfg.SCANS), choices=cfg.SCANS)
    ap.add_argument('--workers', type=int,
                    default=int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    ap.add_argument('--refine_passes', type=int, default=3)
    ap.add_argument('--refine_tol', type=float, default=1e-6)
    ap.add_argument('--progress', action='store_true')
    ap.add_argument('--result_dir', default=None,
                    help='folder of the json files and figures (default results_m10pkg)')
    ap.add_argument('--require_complete', action='store_true',
                    help='exit at once if any point or cross round is missing')
    args = ap.parse_args()
    if args.result_dir:
        RESULT_DIR = Path(args.result_dir)
    if args.require_complete:
        check_complete()
    draw = {'panel': figures_panel, 'line': figures_line, 'dext': figures_dext,
            'norm': figures_norm}
    for name in args.scans:
        res = run(name, args)
        draw[name](res)


if __name__ == '__main__':
    main()

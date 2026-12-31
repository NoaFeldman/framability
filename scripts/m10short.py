"""
Targeted check of the short-axis frames (framability_rate.fit_short_axis,
package commit e3dab1b or later) on the zero-rate lines of model 10 on the
square lattice, Fig. examples (b): instead of a full panel, only the points
that can move a line are computed.

    round 1  the points whose d_ext <= 12 rate is zero in the research run but
             not in the package run (missed zeros), and every non-zero point
             next to the known zero region (8 neighbours)
    round 2  the untested non-zero neighbours of the zeros found in round 1

At every point: fit_short_axis at d_ext 8 and 12 and the rate of both frames
by the independent LP of the package tests (tests/conftest.py).  Known rates
(research and package, minimum over the frame sizes up to d_ext) are in
scripts/m10short_known.json.  Results: results_m10short/points/<i>_<j>.json,
finished points are skipped, so resubmitting resumes.

    python scripts/m10short.py known                      (local: writes the json)
    python scripts/m10short.py smoke --task_id 0          (3 tasks)
    python scripts/m10short.py run --round 1 --task_id 0 --n_tasks 92
    python scripts/m10short.py collect
    python scripts/m10short.py figure                     (local: Fig. 1)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np                                                       # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KNOWN = HERE / 'm10short_known.json'
OUT = ROOT / 'results_m10short'
TOL = 1e-5                      # zero-rate tolerance of the figure
GRID = np.round(np.arange(51) * 0.05, 10)
D_EXTS = (8, 12)
# (i, j) -> d_ext 12 rate of the same fit on the PC, 2026-12-29
SMOKE = [((42, 16), 0.0), ((21, 19), 0.08692), ((22, 19), 0.07624)]
SMOKE_RATE_TOL = 0.01           # Nelder-Mead paths differ slightly between machines
SMOKE_MAX_SECONDS = 1800.0      # 1/6 of the 3 h limit of the array


def load_known() -> dict:
    """{'research' | 'package': {8 | 12: 51 x 51 rates}}, 'best' = minimum."""
    d = json.loads(KNOWN.read_text())
    k = {s: {m: np.array(d[s][str(m)], float) for m in D_EXTS}
         for s in ('research', 'package')}
    k['best'] = {m: np.minimum(k['research'][m], k['package'][m]) for m in D_EXTS}
    return k


def neighbours(mask: np.ndarray) -> np.ndarray:
    """Points outside mask with one of their 8 neighbours inside."""
    n, m = mask.shape
    pad = np.zeros((n + 2, m + 2), bool)
    for a in (0, 1, 2):
        for b in (0, 1, 2):
            pad[a:a + n, b:b + m] |= mask
    return pad[1:-1, 1:-1] & ~mask


def missed_points(known) -> list:
    m = (known['research'][12] <= TOL) & (known['package'][12] > TOL)
    return [tuple(map(int, p)) for p in np.argwhere(m)]


def round1_points(known) -> list:
    edge = neighbours(known['best'][12] <= TOL)
    return missed_points(known) + [tuple(map(int, p)) for p in np.argwhere(edge)]


def point_file(p) -> Path:
    return OUT / 'points' / f'{p[0]:02d}_{p[1]:02d}.json'


def load_results(points=None) -> dict:
    files = [point_file(p) for p in points] if points is not None \
        else sorted((OUT / 'points').glob('??_??.json'))
    out = {}
    for f in files:
        if f.exists():
            r = json.loads(f.read_text())
            out[tuple(r['point'])] = r
    return out


def is_zero(r, m) -> bool:
    """Zero in the package and confirmed by the independent solver."""
    e = r['d'][str(m)]
    return e['rate'] <= TOL and e['independent'][1] <= TOL


def round2_points(known) -> list:
    """Uses the files of round-1 points only, so every task of round 2 gets
    the same list."""
    first = round1_points(known)
    zero = known['best'][12] <= TOL
    new = np.zeros_like(zero)
    for p, r in load_results(first).items():
        new[p] = not zero[p] and any(is_zero(r, m) for m in D_EXTS)
    return [tuple(map(int, p)) for p in np.argwhere(neighbours(new) & ~zero)
            if tuple(map(int, p)) not in set(first)]


def generator(p) -> np.ndarray:
    """Heisenberg-picture bond generator at grid point p."""
    sys.path.insert(0, str(HERE))
    import m10pkg_config as cfg
    from framability_rate import bond_generator
    from framability_rate.sweep import _build
    terms = _build(cfg.MODEL, dict(cfg.FIXED, Delta1=float(GRID[p[0]]),
                                   Delta2=float(GRID[p[1]])))
    return np.real(bond_generator(**terms)).T


def compute(p, d_exts=D_EXTS) -> dict:
    A = generator(p)
    from framability_rate import fit_short_axis
    sys.path.insert(0, str(ROOT / 'framability-rate' / 'tests'))
    from conftest import independent_rate
    res = {'point': list(p), 'Delta1': float(GRID[p[0]]), 'Delta2': float(GRID[p[1]]), 'd': {}}
    for m in d_exts:
        t = time.time()
        v, S, par = fit_short_axis(A, m)
        t1 = time.time() - t
        lo, up = independent_rate(np.kron(S, S), A)
        res['d'][str(m)] = dict(rate=float(v), independent=[float(lo), float(up)],
                                axis=par[0], axis_length=float(par[3]),
                                frame=np.asarray(S).tolist(), seconds=round(t1, 1),
                                seconds_check=round(time.time() - t - t1, 1))
        print(f'({res["Delta1"]:.2f}, {res["Delta2"]:.2f}) d{m}: rate {v:.4e}  independent '
              f'[{lo:.4e}, {up:.4e}]  axis {par[0]} x {par[3]:.3f}  {t1:.0f} s', flush=True)
    return res


def run_point(p) -> dict:
    f = point_file(p)
    if f.exists():
        print(f'{f} exists, skipped', flush=True)
        return json.loads(f.read_text())
    r = compute(p)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f'{f.name}.tmp{os.getpid()}_{os.environ.get("SLURM_JOB_ID", "")}')
    tmp.write_text(json.dumps(r))
    os.replace(tmp, f)
    return r


def cmd_known(_) -> None:
    d = json.loads((ROOT / 'results_m10pkg_final_20261225/final_20261225/panel.json').read_text())
    z = np.load(ROOT / 'results_model10_rate_dim2/model10_dim2_rate_panels.npz')
    assert np.allclose(d['x_values'], GRID) and np.allclose(z['delta1_vals'], GRID)
    assert np.allclose(d['y_values'], GRID) and np.allclose(z['delta2_vals'], GRID)
    R = [np.array(r, float) for r in d['rates']]            # Pauli, weighted, d4, d8, d12
    src = {'research': [z['rate_pauli']] + [z[f'panel_rate_heis_{m}'] for m in (4, 8, 12)],
           'package': [R[0], R[2], R[3], R[4]]}
    out = {s: {str(m): [[float(f'{v:.4g}') for v in row]
                        for row in np.fmin.reduce(a[:n])]
               for m, n in ((8, 3), (12, 4))} for s, a in src.items()}
    KNOWN.write_text(json.dumps(out))
    k = load_known()
    print(f'{KNOWN}: {len(missed_points(k))} missed zeros, '
          f'{len(round1_points(k))} points in round 1')


def cmd_smoke(a) -> None:
    p, want = SMOKE[a.task_id]
    t = time.time()
    r = run_point(p)
    e = r['d']['12']
    lo, up = e['independent']
    sec = sum(x['seconds'] + x['seconds_check'] for x in r['d'].values())
    ok = {'rate as on the PC': abs(e['rate'] - want) <= SMOKE_RATE_TOL,
          'independent solver agrees': lo - 1e-6 <= e['rate'] <= up + 1e-6,
          'time': sec <= SMOKE_MAX_SECONDS}
    print(f'smoke {p}: {ok}, {sec:.0f} s computing, {time.time() - t:.0f} s now', flush=True)
    if not all(ok.values()):
        sys.exit('smoke test failed')


def cmd_run(a) -> None:
    k = load_known()
    pts = round1_points(k) if a.round == 1 else round2_points(k)
    mine = pts[a.task_id::a.n_tasks]
    print(f'round {a.round}: {len(pts)} points, {len(mine)} in this task', flush=True)
    for p in mine:
        run_point(p)


def cmd_collect(_) -> None:
    k = load_known()
    first, res = round1_points(k), load_results()
    missed, second = missed_points(k), round2_points(k)
    zero = k['best'][12] <= TOL
    lines = [f'round 1: {sum(p in res for p in first)} of {len(first)} points, '
             f'round 2: {sum(p in res for p in second)} of {len(second)}']
    lines += [f'  MISSING ({GRID[p[0]]:.2f}, {GRID[p[1]]:.2f})'
              for p in first + second if p not in res]
    bad = [p for p, r in res.items() for e in r['d'].values()
           if not e['independent'][0] - 1e-6 <= e['rate'] <= e['independent'][1] + 1e-6]
    lines.append(f'rates outside the independent bounds: {len(bad)} {bad}')
    for m in D_EXTS:
        z8 = [p for p in missed if p in res and is_zero(res[p], m)]
        new = [p for p in res if not zero[p] and is_zero(res[p], m)]
        lower = [p for p in res if p not in missed
                 and res[p]['d'][str(m)]['rate'] < k['best'][m][p] - 1e-4]
        lines += [f'd_ext {m}: missed zeros found {len(z8)} of {len(missed)}; '
                  f'new zeros outside the known region {len(new)}; '
                  f'rate below both runs at {len(lower)} edge points']
    lines.append('Delta1 Delta2 | known d8 d12 | short axis d8 d12 | axis length d12 | seconds')
    for p in sorted(res):
        d = res[p]['d']
        lines.append(f'{GRID[p[0]]:.2f} {GRID[p[1]]:.2f} | {k["best"][8][p]:.4f} '
                     f'{k["best"][12][p]:.4f} | {d["8"]["rate"]:.4f} {d["12"]["rate"]:.4f} | '
                     f'{d["12"]["axis"]} {d["12"]["axis_length"]:.3f} | '
                     f'{d["8"]["seconds"] + d["12"]["seconds"]:.0f}'
                     + ('  missed' if p in missed else ''))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    if any(p not in res for p in first + second):
        sys.exit('points are missing')


def cmd_figure(a) -> None:
    """Fig. 1 with, in panel (b), the lowest rate of the research run, the
    package run and the points of this check (confirmed zeros included)."""
    sys.path.insert(0, str(HERE))
    import paper_examples_plot as plot
    k, res, old = load_known(), load_results(), plot.panel_data

    def panel_data(case, *args):
        o = old(case, *args)
        if case == 'model10_dim2':
            c8, c12 = (k['best'][m].copy() for m in D_EXTS)
            for p, r in res.items():
                c8[p] = min(c8[p], max(r['d']['8']['rate'], r['d']['8']['independent'][1]))
                c12[p] = min(c12[p], max(r['d']['12']['rate'], r['d']['12']['independent'][1]))
            o['cum'][8] = np.fmin(o['cum'][8], c8)
            o['cum'][12] = o['best'] = np.fmin(np.fmin(o['cum'][12], c12), o['cum'][8])
        return o
    plot.panel_data = panel_data
    sys.argv = ['m10short', '--out_name', a.out_name]
    plot.main()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('known').set_defaults(fn=cmd_known)
    s = sub.add_parser('smoke')
    s.add_argument('--task_id', type=int, required=True)
    s.set_defaults(fn=cmd_smoke)
    s = sub.add_parser('run')
    s.add_argument('--round', type=int, choices=(1, 2), required=True)
    s.add_argument('--task_id', type=int, required=True)
    s.add_argument('--n_tasks', type=int, required=True)
    s.set_defaults(fn=cmd_run)
    sub.add_parser('collect').set_defaults(fn=cmd_collect)
    s = sub.add_parser('figure')
    s.add_argument('--out_name', default='examples_rate_panels_m10short')
    s.set_defaults(fn=cmd_figure)
    a = ap.parse_args()
    a.fn(a)


if __name__ == '__main__':
    main()

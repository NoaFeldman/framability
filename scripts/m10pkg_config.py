"""
model10 figures from the framability-rate package (a large end-to-end test):
the scans that scripts/m10pkg_worker.py (stage 1, Slurm array) and
scripts/m10pkg_collect.py (refinement + figures, one node) share.

Model 10 (Shibata-Katsura chain, here on the square lattice as in the paper's
Fig. examples (b)):
    H = -J sum ZZ - h sum X,  jumps sqrt(Delta1) X_i,  sqrt(Delta2) Z_i Z_j,
    J = h = 1, Delta1, Delta2 in [0, 2.5] step 0.05 (the research grid).

Scans (each in its own folder OUT_ROOT/<name>/, one JSON per point):
    panel  Delta1 x Delta2 grid (51 x 51): Pauli, weighted Pauli, Heisenberg
           d_ext 4, 8, 12 (chains along Delta2 at fixed Delta1, PANEL_SEGMENTS
           pieces per grid line)
    line   Delta2 = 1.5, Delta1 on the grid (51 points): Pauli, weighted Pauli,
           stabilizer, product (chi = 10), Heisenberg d_ext 4, 8, 12,
           Schroedinger d_ext 6
    dext   the point (Delta1, Delta2) = (0.45, 1.5), d_ext 4 .. 16,
           DEXT_RESTARTS restarts
    norm   the same point, weighted Pauli + Heisenberg d_ext 4 and 8, w_min
           from 1 to 1e-4 (17 values), NORM_RESTARTS restarts
The point (0.45, 1.5) is on the line, one grid step outside the zero-rate
region of the earlier 2D run (results_model10_rate_dim2: d4 0.193, d8 0.042,
d12 0.021; zero from Delta1 = 0.5 at d8 / d12).

The scan settings must be identical in the worker and the collect job (the
task fingerprints must match), so both build them here.  The package is
taken from ./framability-rate (a clone of github.com/NoaFeldman/framability-rate)
unless it is installed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_PKG = ROOT / 'framability-rate' / 'src'
if _PKG.is_dir():
    sys.path.insert(0, str(_PKG))

from framability_rate import (LinearModel, make_dext_tasks, make_norm_tasks,  # noqa: E402
                              make_panel_tasks, make_tasks)

OUT_ROOT = ROOT / 'results_m10pkg'
SCANS = ('panel', 'line', 'dext', 'norm')

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)
ZZ = np.kron(Z, Z)

DIM = 2                                  # square lattice (paper Fig. examples (b))
MODEL = LinearModel(H1=[((-1.0, 'h'), X)], H2=[((-1.0, 'J'), ZZ)],
                    jumps1=[('Delta1', X)], jumps2=[('Delta2', ZZ)], dim=DIM)
FIXED = {'J': 1.0, 'h': 1.0}
GRID = np.round(np.arange(0.0, 2.5 + 1e-9, 0.05), 10)          # 51 values
LINE_DELTA2 = 1.5
POINT = {'Delta1': 0.45, 'Delta2': 1.5}
TEX = {'Delta1': r'\Delta_1', 'Delta2': r'\Delta_2'}

PANEL_FRAMES = ['pauli', 'weighted_pauli', 'heisenberg:4', 'heisenberg:8',
                'heisenberg:12']
PANEL_SEGMENTS = 4                       # chains per grid line (load balance)
LINE_FRAMES = ['pauli', 'weighted_pauli', 'stabilizer', 'product:10',
               'heisenberg:4', 'heisenberg:8', 'heisenberg:12', 'schroedinger:6']
LINE_SEGMENTS = 3
DEXT_FRAMES = 'heisenberg'
DEXT_D_EXTS = (4, 6, 8, 10, 12, 14, 16)
DEXT_RESTARTS = 3
NORM_FRAMES = ['weighted_pauli', 'heisenberg:4', 'heisenberg:8']
NORM_W_MINS = tuple(float(10.0 ** (-k / 4)) for k in range(17))  # 1 ... 1e-4
NORM_RESTARTS = 2


def out_dir(name: str) -> Path:
    return OUT_ROOT / name


def scan_kwargs(name: str) -> dict:
    """Keyword arguments shared by make_*_tasks and run_* (minus the
    refinement / executor arguments)."""
    if name == 'panel':
        return dict(model=MODEL, x=('Delta1', GRID), y=('Delta2', GRID),
                    frames=PANEL_FRAMES, fixed=FIXED, chain_axis='y',
                    segments=PANEL_SEGMENTS)
    if name == 'line':
        return dict(model=MODEL, parameter='Delta1', values=GRID, frames=LINE_FRAMES,
                    fixed=dict(FIXED, Delta2=LINE_DELTA2), segments=LINE_SEGMENTS)
    if name == 'dext':
        return dict(model=MODEL, points=[POINT], frames=DEXT_FRAMES, fixed=FIXED,
                    d_exts=DEXT_D_EXTS, restarts=DEXT_RESTARTS)
    if name == 'norm':
        return dict(model=MODEL, points=[POINT], frames=NORM_FRAMES, fixed=FIXED,
                    w_mins=NORM_W_MINS, restarts=NORM_RESTARTS)
    raise ValueError(f'unknown scan {name!r}; choose from {SCANS}')


def scan_tasks(name: str) -> list:
    """The point tasks of a scan (the same tasks, and fingerprints, as the
    run_* driver of the collect job builds)."""
    kw = scan_kwargs(name)
    if name == 'panel':
        frames = kw.pop('frames')
        return make_panel_tasks(kw.pop('model'), kw.pop('x'), kw.pop('y'), frames,
                                kw.pop('fixed'), **kw)[0]
    if name == 'line':
        return make_tasks(kw.pop('model'), kw.pop('parameter'), kw.pop('values'),
                          kw.pop('frames'), kw.pop('fixed'), **kw)[0]
    if name == 'dext':
        return make_dext_tasks(kw.pop('model'), kw.pop('points'), kw.pop('frames'),
                               **kw)[0]
    return make_norm_tasks(kw.pop('model'), kw.pop('points'), kw.pop('frames'), **kw)[0]


# measured seconds per point on the cluster (run of 2026-12-19/20, package
# f107fb8): (full search at a chain start, warm-started chain point)
HEIS_SECONDS = {4: (61.0, 32.0), 8: (1550.0, 1020.0), 12: (3650.0, 3030.0)}


def heis_seconds(d: int, first: bool) -> float:
    """Seconds of one Heisenberg point at d_ext d (measured at 4, 8, 12;
    power law (d / 4)^4.1 from d_ext = 4 otherwise)."""
    if d in HEIS_SECONDS:
        return HEIS_SECONDS[d][0 if first else 1]
    base = HEIS_SECONDS[4][0 if first else 1]
    return base * (d / 4.0) ** 4.1


def task_cost(t: dict) -> float:
    """Estimated seconds of one point (load balancing; measured on the
    cluster, see HEIS_SECONDS)."""
    s = t['series']
    if s.frame in ('pauli', 'weighted_pauli'):
        return 0.1
    if s.frame == 'stabilizer':
        return 20.0
    if s.frame == 'product':
        return 1.0
    d = t.get('d_ext') or s.d_ext
    if s.frame == 'schroedinger':
        return 90.0 * (d / 6.0) ** 2
    return heis_seconds(d, t.get('chain_pos') in (0, None))

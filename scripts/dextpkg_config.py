"""
Rate vs d_ext from the framability-rate package (run_dext_scan): the uniform
models and points of the paper figure rate_vs_dext, shared by the worker and
the collect job (scripts/dextpkg.py).

    panel               parameters                                  points
    model4              J ZZ + h X, pump, dephasing (h = 1.5, 2D)   gamma 2, 4 x gamma' 2, 3
    model10             -J ZZ - h X, X and ZZ jumps (chain)         Delta1 = Delta2 = 0.5, 0.6, 0.7
    dicke_dec_N100      open Dicke pair patch, kappa = 1            lam/lam_c 0.5, 1, 1.5, gamma_down 0.1
    dicke_dec_k025_N100 the same, kappa = 0.25                      (same)

(The disordered Dicke lines of the figure use one frame per species, which
the package does not have.)

Variants:
    default  the package's warm start along d_ext, one chain per point.  Its
             winning starts are fitted polygons, which do not depend on the
             seed, so extra restarts give the same numbers (test of 2026-12-26)
             and say nothing about convergence.
    global   warm_start=False: the full independent search (differential
             evolution at d_ext 4, then the ladder with the growth step) at
             every d_ext, Hermitian frames (3 x faster than complex ones and
             not worse at d_ext 4).  The check of `default`.  RESTARTS seeds in
             the smoke stage, to test `restarts`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_PKG = ROOT / 'framability-rate' / 'src'
if _PKG.is_dir():
    sys.path.insert(0, str(_PKG))

from framability_rate import LinearModel, SignedJump, make_dext_tasks      # noqa: E402

OUT_ROOT = ROOT / 'results_dextpkg'
REFERENCE = HERE / 'dextpkg_reference.json'
D_EXTS = {'smoke': (4, 6), 'full': (4, 6, 8, 10, 12, 14, 16)}
GLOBAL_D_EXTS = {'smoke': (4, 6), 'full': (4, 6, 8, 12)}
RESTARTS = {'smoke': 2, 'full': 1}                       # of the global variant
VARIANTS = ('default', 'global')

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
ZZ = np.kron(Z, Z)
MINUS_PLUS = 0.5 * np.array([[1, 1], [-1, -1]], dtype=complex)            # |-><+|
SM, SP = 0.5 * (X - 1j * Y), 0.5 * (X + 1j * Y)                            # |1><0|, |0><1|


def dicke_terms(lam_ratio, gamma_down, kappa, N=100, omega=1.0, omega0=0.1) -> dict:
    """Pair patch of the N-atom open Dicke model (cavity eliminated) with
    individual decay gamma_down: the terms of dicke_dec_N<N> in
    trotter_lindbladian_scan.py.  The single-atom counterterm has a negative
    weight (SignedJump)."""
    c_p = 1.0 / (kappa + 1j * (omega + omega0))
    c_m = 1.0 / (kappa + 1j * (omega - omega0))
    a, b = c_p + c_m, 1j * (c_p - c_m)
    lam2N = lam_ratio ** 2 * omega0 * (omega ** 2 + kappa ** 2) / (4.0 * omega) / N
    m = c_m * SM + c_p * SP
    m1, m2 = np.kron(m, I2), np.kron(I2, m)
    w = -2.0 * kappa * (N - 2) * lam2N
    return dict(H1=(0.5 * omega0 + 0.5 * lam2N * b.real) * Z,
                H2=(N - 1) * lam2N * (a.imag * np.kron(X, X)
                                      + 0.5 * b.imag * (np.kron(X, Y) + np.kron(Y, X))),
                jumps1=[np.sqrt(2.0 * gamma_down) * SM],
                jumps2=[np.sqrt(2.0 * kappa * (N - 1) * lam2N) * (m1 + m2),
                        SignedJump(w, m1), SignedJump(w, m2)], dim=0.5)


def dicke_dec_N100(lam_ratio, gamma_down) -> dict:
    return dicke_terms(lam_ratio, gamma_down, kappa=1.0)


def dicke_dec_k025_N100(lam_ratio, gamma_down) -> dict:
    return dicke_terms(lam_ratio, gamma_down, kappa=0.25)


_DICKE_POINTS = [{'lam_ratio': r, 'gamma_down': 0.1} for r in (0.5, 1.0, 1.5)]
_DICKE_TEX = {'lam_ratio': r'\lambda/\lambda_c', 'gamma_down': r'\gamma_\downarrow'}
# panel -> model, fixed, points, index of the smoke point, title, TeX names
PANELS = {
    'model4': dict(
        model=LinearModel(H1=[('h', X)], H2=[('J', ZZ)],
                          jumps1=[('gamma', MINUS_PLUS), ('gamma_p', Z)], dim=2),
        fixed={'J': 1.0, 'h': 1.5},
        points=[{'gamma': a, 'gamma_p': b} for a in (2.0, 4.0) for b in (2.0, 3.0)],
        smoke=3, title='Dissipative transverse-field Ising (2D)',
        names={'gamma': r'\gamma', 'gamma_p': r"\gamma'"}),
    'model10': dict(
        model=LinearModel(H1=[((-1.0, 'h'), X)], H2=[((-1.0, 'J'), ZZ)],
                          jumps1=[('Delta1', X)], jumps2=[('Delta2', ZZ)], dim=1),
        fixed={'J': 1.0, 'h': 1.0},
        points=[{'Delta1': a, 'Delta2': a} for a in (0.5, 0.6, 0.7)],
        smoke=2, title='Ising with bond dephasing (1D)',
        names={'Delta1': r'\Delta_1', 'Delta2': r'\Delta_2'}),
    'dicke_dec_N100': dict(model=dicke_dec_N100, fixed={}, points=_DICKE_POINTS, smoke=1,
                           title=r'Open Dicke, $\kappa=1$, $N=100$', names=_DICKE_TEX),
    'dicke_dec_k025_N100': dict(model=dicke_dec_k025_N100, fixed={}, points=_DICKE_POINTS,
                                smoke=1, title=r'Open Dicke, $\kappa=0.25$, $N=100$',
                                names=_DICKE_TEX),
}


def points(panel: str, stage: str) -> list:
    p = PANELS[panel]
    return p['points'] if stage == 'full' else [p['points'][p['smoke']]]


def scan_args(panel: str, variant: str, stage: str) -> tuple:
    """(positional, keyword) arguments shared by make_dext_tasks and
    run_dext_scan; the fingerprints of the point files depend on them."""
    p = PANELS[panel]
    if variant == 'default':
        frames = 'heisenberg'
        kw = dict(d_exts=D_EXTS[stage], restarts=1, warm_start=True)
    else:
        frames = {'frame': 'heisenberg', 'complex_frames': False}
        kw = dict(d_exts=GLOBAL_D_EXTS[stage], restarts=RESTARTS[stage], warm_start=False)
    return (p['model'], points(panel, stage), frames), dict(kw, fixed=p['fixed'])


def out_dir(panel: str, variant: str, stage: str) -> Path:
    return OUT_ROOT / stage / panel / variant


def jobs(stage: str, variant: str) -> list:
    """The array tasks of a stage and variant: [(name, out_dir, point tasks in
    order of d_ext)]; one chain (default) or one d_ext (global) per task."""
    out = []
    for panel in PANELS:
        pos, kw = scan_args(panel, variant, stage)
        groups: dict = {}
        for t in make_dext_tasks(*pos, **kw)[0]:
            groups.setdefault((t['i'], t['k'] if t['chain'] is None else t['chain']),
                              []).append(t)
        for (i, _), ts in groups.items():
            ts.sort(key=lambda t: t['d_ext'])
            out.append((f'{panel} {variant} restart {i} {ts[0]["params"]}',
                        out_dir(panel, variant, stage), ts))
    return out


def reference(panel: str, stage: str) -> np.ndarray:
    """n_points x n_d_ext rates of the research run (nested in d_ext)."""
    d = json.loads(REFERENCE.read_text())[panel]
    P = PANELS[panel]
    names = list(P['points'][0])
    rows = [[k for k, q in enumerate(d['points'])
             if np.allclose(q, [p[n] for n in names])][0] for p in points(panel, stage)]
    cols = [d['d_ext'].index(m) for m in D_EXTS[stage]]
    return np.array(d['rate'], float)[np.ix_(rows, cols)]

"""
Converged cuts of the framability rate of the hard-core driven-dissipative
Bose-Hubbard model (hcb_g01 of trotter_lindbladian_scan: hopping J, detuning
Delta, drive Omega, loss gamma; d = Delta/zJ, w = Omega/zJ, gamma/zJ = 0.1) at
d_ext = 6, 8, 10 (complex frames, D = S (x) S).

Question: does the optimised rate have a kink on the line
    Delta^2 + Omega^2 / 2 = (zJ)^2
(exact product eigenstate of H: the factorising line; exact rings show
steady-state antiferromagnetic correlations along it at Delta > 0 and a
transient feature at Delta < 0), at two or more frame sizes, at the same
place?  The first map (scripts/submit_hcb_rate.sh, stride 2) showed none at
d4; its d8 was not converged.

Cuts (step 0.025, 198 points, one per task):
  0, 1   row w = 0.7,  d = +-(0.475 .. 1.25)   crosses the line at |d| = 0.869
  2, 3   column d = +-0.5, w = 0.8 .. 1.65     crosses the line at w = 1.225
  4, 5   row w = 1.6,  d = +-(0.475 .. 1.25)   control: never meets the line;
         crosses a frame-switch kink of the d4 map near |d| = 0.92
Cut 2k + 1 is the Delta -> -Delta partner of cut 2k (not a symmetry of the
model; its frames are only starts).

Starts
  coarse   d4 / d8 frames of the first map (<coarse_root>/hcb_g01_s2/, read
           only) at the coarse points around (d, w) and around (-d, w)
  split    this point's smaller frames, extra columns = kicked copies (never a
           plain pad: duplicate columns are a stationary trap)
  product  frames built from the two single-site states a, b of the staggered
           product state |a b> closest to an eigenstate of the two-site
           Hamiltonian (exact on the line), at the point and at the cut's
           crossing of the line: {I, |a><a|, |b><b|, |a><b|, |b><a|, ...}
  library  the seed library with the clock ladders

Stages (--stage), one array over the points:
  seed    d6, then d8, then d10; the best --n_polish starts are polished, then
          --hops kicks, each followed by a polish
          -> pt_<i>_<c>_seed_d<m>.npz
  refine  one round (--round) at --d_ext: starts = own frame, the frames of the
          neighbours along the cut, of the partner cut, and this point's other
          frame sizes (smaller: split, larger: trimmed).  Written only if the
          certified rate drops by more than --min_gain
          -> pt_<i>_<c>_ref_d<m>_r<NN>.npz  (rate_<m>_prev = before)
Output: <out_root>/cuts_<model>/ (i = index along the cut, c = cut index).

Usage:
    python scripts/hcb_cuts_worker.py --stage seed --task_id 0 --n_chunks 198
    python scripts/hcb_cuts_worker.py --stage refine --d_ext 8 --round 1 --task_id 0 --n_chunks 198
    python scripts/hcb_cuts_worker.py --dry_run
    python scripts/hcb_cuts_worker.py --smoke --out_root results_rate_hcb/_smoke_cuts
"""
from __future__ import annotations

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trotter_lindbladian_scan import MODEL_HCB_G, _N_RYD, _SX, _SY, S_MINUS     # noqa: E402
from optimize_framability import _FIXED_COLS                                   # noqa: E402
from framability_rate import RATE_VERSION, project_frame_columns               # noqa: E402
from framability_rate_global import RATE_GLOBAL_VERSION                        # noqa: E402
import rate_complex_worker as rcw                                              # noqa: E402
import rydberg_rate_worker as rw                                               # noqa: E402
import rydberg_heavy12_worker as hw                                            # noqa: E402

PIPELINE_VERSION = '1.0'
D_EXTS = (6, 8, 10)
COARSE_D = (8, 4)
RATE_TOL = rcw.RATE_TOL
STEP = 0.025

# (fixed parameter, its value, first and last value of the running parameter)
CUTS = (
    ('w', 0.7, 0.475, 1.25),
    ('w', 0.7, -0.475, -1.25),
    ('d', 0.5, 0.8, 1.65),
    ('d', -0.5, 0.8, 1.65),
    ('w', 1.6, 0.475, 1.25),
    ('w', 1.6, -0.475, -1.25),
)


# ---------------------------------------------------------------------------
#  Cuts and points
# ---------------------------------------------------------------------------
def cut_coords(c: int) -> np.ndarray:
    """Running parameter along cut c (|step| = STEP; partner cuts run in the
    same order of |coordinate|, so index i of cut 2k and of 2k + 1 match)."""
    _, _, a, b = CUTS[c]
    n = int(round(abs(b - a) / STEP)) + 1
    return np.round(a + np.sign(b - a) * STEP * np.arange(n), 9)


def point_dw(i: int, c: int) -> tuple[float, float]:
    fixed, val, _, _ = CUTS[c]
    x = float(cut_coords(c)[i])
    return (x, val) if fixed == 'w' else (val, x)


def line_crossing(c: int) -> float:
    """Running parameter where cut c meets d^2 + w^2 / 2 = 1 (nan: never)."""
    fixed, val, a, _ = CUTS[c]
    if fixed == 'w':
        r = 1.0 - 0.5 * val ** 2
        return float(np.sign(a) * np.sqrt(r)) if r > 0 else np.nan
    r = 2.0 * (1.0 - val ** 2)
    return float(np.sqrt(r)) if r > 0 else np.nan


def point_list(args) -> list:
    """(i, c) cut by cut; task t takes points t, t + n_chunks, ..."""
    return [(i, c) for c in args.cuts for i in range(len(cut_coords(c)))]


def folder(args) -> Path:
    return Path(args.out_root) / f'cuts_{args.model}'


def coarse_folder(args) -> Path:
    return rw.model_dir(args.coarse_root, args.model, args.stride)


def header(i: int, c: int, args) -> dict:
    d, w = point_dw(i, c)
    return {'model': f'{args.model}_cuts', 'ix': i, 'iy': c, 'p1': d, 'p2': w, 'd': d, 'w': w,
            'cut': c, 'coord': float(cut_coords(c)[i]), 'g': MODEL_HCB_G[args.model],
            'step': STEP}


def generator(i: int, c: int, args) -> np.ndarray:
    return rcw.generator(args.model, *point_dw(i, c))


def save(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + '.tmp.npz')
    np.savez(tmp, rate_version=RATE_VERSION, rate_global_version=RATE_GLOBAL_VERSION,
             cuts_pipeline_version=PIPELINE_VERSION, **kw)
    os.replace(tmp, path)                      # never leave a half-written file


# ---------------------------------------------------------------------------
#  Starts
# ---------------------------------------------------------------------------
def _bracket(p: np.ndarray, v: float) -> list:
    """Coarse indices next to the value v (one if v is on the grid)."""
    j = int(np.searchsorted(p, v - 1e-9))
    out = {j} if j < len(p) and abs(p[j] - v) < 1e-9 else {j - 1, j}
    return sorted(k for k in out if 0 <= k < len(p))


def coarse_seeds(i: int, c: int, args) -> list:
    """Stored d8 / d4 frames of the first map at the coarse points around
    (d, w) and around the partner point (-d, w)."""
    d, w = point_dw(i, c)
    p1, p2 = rw.grid(args.model, args.stride)
    cf = coarse_folder(args)
    out = []
    for x, partner in ((d, False), (-d, True)):
        for jx in _bracket(p1, x):
            for jy in _bracket(p2, w):
                for k in COARSE_D:
                    S = rcw.best_in(cf, jx, jy, k)[1]
                    if S is not None:
                        out.append((f'coarse{" partner" if partner else ""} ({jx},{jy}) d{k}',
                                    np.asarray(S)))
    return out


def split_to(S, m: int, eps_list, n_draws: int, rng, lab: str) -> list:
    """Frames with m columns from a smaller frame S: extra columns are copies
    of free columns, kicked apart."""
    S = np.asarray(S, complex)
    k = S.shape[1]
    if k >= m:
        return []
    free = np.arange(1, k)
    out = []
    for eps in eps_list:
        for j in range(n_draws):
            pick = rng.choice(free, size=m - k, replace=len(free) < m - k)
            T = np.hstack([S, S[:, pick]])
            out.append((f'split {lab} eps{eps:g} #{j}',
                        hw.kick_columns(T, list(range(k, m)), eps, rng)))
    return out


_I2 = np.eye(2, dtype=complex)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
_SP = S_MINUS.conj().T


def two_site_h(d: float, w: float) -> np.ndarray:
    """Hamiltonian of one bond in units of J, single-site terms shared by the
    z bonds of a site: -(hop) - d (n1 + n2) + (w / 2) (X1 + X2)."""
    hop = np.kron(_SP, S_MINUS) + np.kron(S_MINUS, _SP)
    one = -d * _N_RYD + 0.5 * w * _SX
    return -hop + np.kron(one, _I2) + np.kron(_I2, one)


def staggered_states(d: float, w: float):
    """Single-site states (a, b) of the product state |a b> in the span of the
    antisymmetric state t and the symmetric eigenstate s of the bond
    Hamiltonian nearest in energy (degenerate, hence an exact eigenstate, on
    the line d^2 + w^2 / 2 = 1).  s + alpha t has matrix M_s + alpha T with
    det = det M_s + alpha^2 det T, so alpha = sqrt(-det M_s / det T)."""
    H = two_site_h(d, w)
    e0, e1 = np.array([1, 0], complex), np.array([0, 1], complex)
    t = (np.kron(e0, e1) - np.kron(e1, e0)) / np.sqrt(2.0)
    sym = np.array([np.kron(e0, e0), (np.kron(e0, e1) + np.kron(e1, e0)) / np.sqrt(2.0),
                    np.kron(e1, e1)]).T
    ev, U = np.linalg.eigh(sym.conj().T @ H @ sym)
    e_t = float(np.real(t.conj() @ H @ t))
    s = sym @ U[:, int(np.argmin(np.abs(ev - e_t)))]
    Ms, T = s.reshape(2, 2), t.reshape(2, 2)
    alpha = np.sqrt(complex(-np.linalg.det(Ms) / np.linalg.det(T)))
    u, _, vh = np.linalg.svd(Ms + alpha * T)
    return u[:, 0], vh[0, :]


def _pauli_vec(O) -> np.ndarray:
    return 0.5 * np.array([np.trace(O), np.trace(_SX @ O), np.trace(_SY @ O),
                           np.trace(_SZ @ O)], complex)


def product_frames(d: float, w: float, m: int, lab: str) -> list:
    """Two frames with m columns from the staggered product state at (d, w):
    'coh' leads with the projectors and coherences of a, b; 'lad' with the
    ladder operators of a."""
    a, b = staggered_states(d, w)
    ap = np.array([-a[1].conj(), a[0].conj()])
    bp = np.array([-b[1].conj(), b[0].conj()])
    ket = lambda x, y: np.outer(x, y.conj())                    # noqa: E731
    coh = [ket(a, a), ket(b, b), ket(a, b), ket(b, a), ket(ap, ap), ket(bp, bp),
           ket(a, ap), ket(ap, a), ket(b, bp), ket(bp, b)]
    lad = [ket(a, ap), ket(ap, a), ket(a, a), ket(b, b), ket(b, bp), ket(bp, b),
           ket(a, b), ket(b, a), ket(ap, ap), ket(bp, bp)]
    out = []
    for name, ops in (('coh', coh), ('lad', lad)):
        cols = project_frame_columns(np.array([_pauli_vec(O) for O in ops[:m - 1]]).T)
        out.append((f'product {name} {lab}', np.hstack([_FIXED_COLS.astype(complex), cols])))
    return out


def product_seeds(i: int, c: int, m: int) -> list:
    d, w = point_dw(i, c)
    out = product_frames(d, w, m, 'here')
    xc = line_crossing(c)
    if np.isfinite(xc):
        fixed, val, _, _ = CUTS[c]
        out += product_frames(*((xc, val) if fixed == 'w' else (val, xc)), m, 'on the line')
    return out


def run_search(A, m: int, seeds, args, rng, t_end: float, best=(np.inf, None, '')):
    cands = rcw.evaluate_seeds(A, m, seeds)
    if not cands and best[1] is None:
        return np.inf, None, 'none', 0
    if cands and cands[0][0] < best[0]:
        best = (cands[0][0], cands[0][2], cands[0][1])
    v, S, lab = hw.polish_and_hop(A, cands, args.n_polish, args.polish_iters, args.hops,
                                  args.scales, rng, t_end, best)
    return v, S, lab, len(cands)


# ---------------------------------------------------------------------------
#  Stages
# ---------------------------------------------------------------------------
def stage_seed(i: int, c: int, args) -> None:
    fold = folder(args)
    A = generator(i, c, args)
    hdr = header(i, c, args)
    for m in args.d_exts:
        out_f = fold / f'pt_{i:03d}_{c:03d}_seed_d{m}.npz'
        if out_f.exists() and not args.force:
            continue
        t0 = time.perf_counter()
        t_end = time.time() + getattr(args, f'max_seconds{m}')
        rng = np.random.default_rng([args.seed, i, c, m])
        seeds = coarse_seeds(i, c, args)
        for lab, S in list(seeds):
            seeds += split_to(S, m, args.split_eps[:2], 1, rng, lab)
        for k in D_EXTS:
            if k < m:
                S_k = rcw.best_in(fold, i, c, k)[1]
                if S_k is not None:
                    seeds += split_to(S_k, m, args.split_eps, args.split_draws, rng, f'own d{k}')
        seeds += product_seeds(i, c, m)
        seeds += rcw.library_seeds(A, m, True)
        v, S, lab, n_c = run_search(A, m, seeds, args, rng, t_end)
        mu = rcw.certify(S, A) if S is not None else np.inf
        mu = max(mu, v) if np.isfinite(mu) else mu
        save(out_f, **hdr, **{f'rate_{m}': mu, f'S_{m}': S, f'label_{m}': f'seed: {lab}',
                              f'imag_{m}': rcw.imag_fraction(S) if S is not None else np.nan,
                              'n_candidates': n_c, 't': time.perf_counter() - t0})
        print(f'  saved {out_f.name} (d {hdr["d"]:g}, w {hdr["w"]:g}): '
              f'd{m}={mu:.5f} [{lab}] ({n_c} starts, {time.perf_counter() - t0:.0f}s)', flush=True)


def neighbours(i: int, c: int, args) -> list:
    n = len(cut_coords(c))
    out = [(i + k, c) for k in range(-args.row_radius, args.row_radius + 1)
           if k and 0 <= i + k < n]
    p = c ^ 1                                   # the Delta -> -Delta partner cut
    if p in args.cuts:
        out += [(i + k, p) for k in (-1, 0, 1) if 0 <= i + k < n]
    return out


def stage_refine(i: int, c: int, args) -> None:
    m, rd = args.d_ext, args.round
    fold = folder(args)
    out_f = fold / f'pt_{i:03d}_{c:03d}_ref_d{m}_r{rd:02d}.npz'
    if out_f.exists() and not args.force:
        return
    own_v, own_S, own_lab = rcw.best_in(fold, i, c, m)
    if own_v <= RATE_TOL:
        return
    t0 = time.perf_counter()
    t_end = time.time() + getattr(args, f'max_seconds_ref{m}')
    A = generator(i, c, args)
    rng = np.random.default_rng([args.seed, i, c, m, rd, 7])
    seeds = [(own_lab, own_S)] if own_S is not None else []
    for a, b in neighbours(i, c, args):
        S = rcw.best_in(fold, a, b, m)[1]
        if S is not None:
            seeds.append((f'nb ({a},{b})', S))
    for k in D_EXTS:
        if k == m:
            continue
        S_k = rcw.best_in(fold, i, c, k)[1]
        if S_k is None:
            continue
        if k < m:
            seeds += split_to(S_k, m, args.split_eps[:2], 1, rng, f'own d{k}')
        else:
            seeds.append((f'own d{k} trimmed', np.asarray(S_k)[:, :m]))
    v, S, lab, _ = run_search(A, m, seeds, args, rng, t_end)
    if S is None or v >= own_v - args.min_gain:
        return
    mu = rcw.certify(S, A)
    if not np.isfinite(mu) or max(mu, v) >= own_v - args.min_gain:
        return
    mu = max(mu, v)
    save(out_f, **header(i, c, args),
         **{f'rate_{m}': mu, f'rate_{m}_prev': own_v, f'S_{m}': S, f'label_{m}': lab,
            f'imag_{m}': rcw.imag_fraction(S), 'round': rd, 't': time.perf_counter() - t0})
    print(f'  saved {out_f.name}: d{m} {own_v:.5f} -> {mu:.5f} [{lab}] '
          f'({time.perf_counter() - t0:.0f}s)', flush=True)


STAGES = {'seed': stage_seed, 'refine': stage_refine}


# ---------------------------------------------------------------------------
#  Smoke test
# ---------------------------------------------------------------------------
def smoke(args) -> None:
    """Two neighbouring points of the first cut and the matching point of its
    partner, budgets of seconds: seed at every d_ext, one refine round each.
    Reads the real coarse folder, writes only under --out_root.  Also checks
    that the staggered product state is an eigenstate on the line."""
    cf = coarse_folder(args)
    if not any(cf.glob('pt_*.npz')):
        raise RuntimeError(f'smoke: no coarse frames in {cf}')
    c0 = args.cuts[0]
    if not coarse_seeds(0, c0, args):
        raise RuntimeError(f'smoke: no coarse starts found for point (0, {c0})')
    for d in (0.5, -0.5, 0.869):
        w = float(np.sqrt(2.0 * (1.0 - d * d)))
        a, b = staggered_states(d, w)
        psi = np.kron(a, b)
        H = two_site_h(d, w)
        res = float(np.linalg.norm(H @ psi - (psi.conj() @ H @ psi) * psi))
        print(f'smoke: product eigenstate on the line at d = {d:g}: residual {res:.2e}, '
              f'|<a|b>| = {abs(np.vdot(a, b)):.3f}', flush=True)
        if res > 1e-8:
            raise RuntimeError('smoke: the staggered product state is not an eigenstate on the line')
    args.force = True
    args.split_draws, args.n_polish, args.polish_iters, args.hops = 1, 1, 2, 1
    for m in D_EXTS:
        setattr(args, f'max_seconds{m}', 300.0)
        setattr(args, f'max_seconds_ref{m}', 150.0)
    pts = [(0, c0), (1, c0)] + ([(0, c0 ^ 1)] if (c0 ^ 1) in args.cuts else [])
    for i, c in pts:
        stage_seed(i, c, args)
    for m in args.d_exts:
        args.d_ext, args.round = m, 1
        for i, c in pts:
            stage_refine(i, c, args)
    for i, c in pts:
        A = generator(i, c, args)
        n_prod = len(rcw.evaluate_seeds(A, max(args.d_exts), product_seeds(i, c, max(args.d_exts))))
        print(f'smoke: point ({i},{c}): {n_prod} product start(s) with a finite rate', flush=True)
        for m in args.d_exts:
            v = rcw.best_in(folder(args), i, c, m)[0]
            if not np.isfinite(v):
                raise RuntimeError(f'smoke: no finite d{m} rate at point ({i},{c})')
            print(f'smoke: point ({i},{c}) d{m} = {v:.5f}', flush=True)
    print('smoke: OK', flush=True)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=sorted(STAGES), default='seed')
    p.add_argument('--model', default='hcb_g01', choices=sorted(MODEL_HCB_G))
    p.add_argument('--cuts', type=int, nargs='+', default=list(range(len(CUTS))))
    p.add_argument('--d_exts', type=int, nargs='+', default=list(D_EXTS), choices=D_EXTS)
    p.add_argument('--out_root', default='results_rate_hcb')
    p.add_argument('--coarse_root', default='results_rate_hcb')
    p.add_argument('--stride', type=int, default=2, help='stride of the coarse map')
    p.add_argument('--task_id', type=int, default=0)
    p.add_argument('--n_chunks', type=int, default=1)
    p.add_argument('--point', default=None, help='i:c (index along the cut, cut index)')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--force', action='store_true')
    p.add_argument('--split_eps', type=float, nargs='+', default=[0.02, 0.05, 0.1, 0.2])
    p.add_argument('--split_draws', type=int, default=2)
    p.add_argument('--n_polish', type=int, default=6)
    p.add_argument('--polish_iters', type=int, default=120)
    p.add_argument('--hops', type=int, default=20)
    p.add_argument('--scales', type=float, nargs='+', default=[0.02, 0.06, 0.15, 0.3])
    p.add_argument('--max_seconds6', type=float, default=900.0)
    p.add_argument('--max_seconds8', type=float, default=1800.0)
    p.add_argument('--max_seconds10', type=float, default=3600.0)
    p.add_argument('--d_ext', type=int, choices=D_EXTS, default=8)
    p.add_argument('--round', type=int, default=1)
    p.add_argument('--max_seconds_ref6', type=float, default=600.0)
    p.add_argument('--max_seconds_ref8', type=float, default=1200.0)
    p.add_argument('--max_seconds_ref10', type=float, default=2400.0)
    p.add_argument('--min_gain', type=float, default=1e-6)
    p.add_argument('--row_radius', type=int, default=6,
                   help='refine: neighbours +-1 .. +-row_radius along the cut')
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.smoke:
        smoke(args)
        return
    pts = point_list(args)
    n = max(args.n_chunks, 1)
    if args.dry_run:
        sizes = [len(pts[t::n]) for t in range(n)]
        print(f'[dry run] {args.model}: {len(pts)} points on {len(args.cuts)} cuts over {n} tasks '
              f'({min(sizes)} to {max(sizes)} per task); d_ext {args.d_exts}')
        for c in args.cuts:
            x = cut_coords(c)
            fixed, val, _, _ = CUTS[c]
            run = 'd' if fixed == 'w' else 'w'
            print(f'  cut {c}: {fixed} = {val:g}, {run} = {x[0]:g} .. {x[-1]:g} ({len(x)} points); '
                  f'line at {run} = {line_crossing(c):.4f}')
        print(f'  coarse frames from {coarse_folder(args)}; output {folder(args)}')
        for t in list(range(min(n, 3))) + ([n - 1] if n > 3 else []):
            print(f'  task {t}: ' + ', '.join(f'(d {point_dw(i, c)[0]:g}, w {point_dw(i, c)[1]:g})'
                                             for i, c in pts[t::n]))
        i, c = pts[min(5, len(pts) - 1)]
        print(f'  refine neighbours of ({i},{c}): {neighbours(i, c, args)}')
        print(f'  coarse starts of ({i},{c}): '
              + (', '.join(lab for lab, _ in coarse_seeds(i, c, args)) or 'none (no coarse files here)'))
        return
    run = STAGES[args.stage]
    if args.point:
        i, c = (int(x) for x in args.point.split(':'))
        run(i, c, args)
        return
    if not (0 <= args.task_id < n):
        sys.exit(f'task_id must be in [0, {n})')
    mine = pts[args.task_id::n]
    print(f'[hcb cuts {args.stage}'
          + (f' d{args.d_ext} r{args.round}' if args.stage == 'refine' else '')
          + f'] chunk {args.task_id}/{n}: {len(mine)} of {len(pts)} points', flush=True)
    for i, c in mine:
        try:
            run(i, c, args)
        except Exception as e:                              # noqa: BLE001
            print(f'  ERROR point ({i},{c}): {type(e).__name__}: {e}', flush=True)


if __name__ == '__main__':
    main()

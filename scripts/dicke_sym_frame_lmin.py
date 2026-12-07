"""Lower bound for every symmetrised (occupation-number) product operator frame
of a given size on the homogeneous open Dicke model.

For a one-site frame S (4 x d, column 0 = identity) and pair decompositions, two
families of columns of the symmetrised generator are fixed by two-site linear
programs over the swap-symmetric pair elements e_cd = (s_c s_d + s_d s_c) / 2:

    bulk vertex   n = N e_a            total cost (N / 2) v_aa
    corner        n = (N - 1) e_0 + e_a   total cost v_0a   (independent of N)

with v_ab the cost of the column A e_ab.  Per pair, the symmetrised rate of S
is therefore at least

    J(S) = max( L(S), rho C(S) ),   L = max_a v_aa,  C = max_a v_0a,  rho = 2 / N.

This script minimises J over S and compares the minimum with the stored pair
optimum (the rate we use now).  If min J stays at the pair optimum, no
symmetrised frame of that size can gain.  If it drops, the upper estimate U of
dicke_sym_frame_screen.py is evaluated at the optimal frame to see how much of
the drop survives the mixed columns.

Normalisation.  Columns live in the ball w_floor <= ||s_a|| <= 1 (operator norm,
identity fixed at 1), so shrunk one-site weights are part of the search.  A small
weight w makes the transitions into identity-carrying elements cheap in the bulk
columns (factor w) and the transitions out of them expensive in the corner
columns (factor 1 / w).  In the pair picture both column families carry the same
factor N / 2; here the corner carries rho = 2 / N.  The smallest column norm at
the optimum and the corner cost C are reported, so one sees directly whether the
bound wants weights that shrink with N.  --rho 0 removes the corner (pure L);
--rho 1 gives it the pair-picture weight.

Caveats
  * Lower bound within pair decompositions (the class used everywhere in the
    project).  Decompositions that use N-body linear dependencies of an
    overcomplete frame are not covered.  For d = 4 (a basis) it is exact.
  * min J comes from a local search with several starts, so the reported minimum
    is an upper estimate of the true minimum of the bound.
  * Real frames only.

Input : results_dicke_disorder/<family>_N<N>_M<M>_w0.00/pt_*.npz   (S_shared_<d>)
Output: results_dicke_disorder/<family>_N<N>_sym_lmin[<tag>].npz and a printed summary.

Usage:
    python scripts/dicke_sym_frame_lmin.py --self_test_only
    python scripts/dicke_sym_frame_lmin.py --jobs 8
    python scripts/dicke_sym_frame_lmin.py --jobs 8 --rho 0 --tag _rho0
    python scripts/dicke_sym_frame_lmin.py --jobs 8 --w_floor 0.2 --tag _w0.2
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from framability_rate_disorder import build_ensemble      # noqa: E402
from framability_rate_global import seed_library          # noqa: E402
import dicke_sym_frame_screen as scr                      # noqa: E402

ZERO_TOL = 1e-5      # rates below this count as zero (paper convention)
GAIN_TOL = 1e-6      # differences below this count as no gain
G_CAP = 10.0         # lower bound -G_CAP on the diagonal of an interior column
IDENT = np.array([[1.0], [0.0], [0.0], [0.0]])


# ---------------------------------------------------------------------------
#  Swap-symmetric two-site space
# ---------------------------------------------------------------------------
def _sym_basis():
    rows = []
    for i in range(4):
        for j in range(i, 4):
            v = np.zeros(16)
            if i == j:
                v[i * 4 + j] = 1.0
            else:
                v[i * 4 + j] = v[j * 4 + i] = np.sqrt(0.5)
            rows.append(v)
    return np.array(rows)


P_SYM = _sym_basis()                 # 10 x 16, orthonormal rows


def column_norms(S):
    return np.abs(S[0]) + np.linalg.norm(S[1:], axis=0)


def project(S_free, w_floor):
    """Columns back into w_floor <= |c_I| + |bloch| <= 1."""
    nrm = column_norms(S_free)
    scale = np.ones_like(nrm)
    big = nrm > 1.0
    scale[big] = 1.0 / nrm[big]
    small = (nrm < w_floor) & (nrm > 1e-300)
    scale[small] = w_floor / nrm[small]
    return S_free * scale


def with_identity(S_free):
    return np.hstack([IDENT, S_free])


def sym_elements_pair(S):
    """(E16, ci, di): the swap-symmetric pair elements e_cd, c <= d, as 16-vectors."""
    d = S.shape[1]
    ci, di = np.triu_indices(d)
    K = np.einsum('ic,jd->ijcd', S, S).reshape(16, d, d)
    K = 0.5 * (K + K.transpose(0, 2, 1))
    return K[:, ci, di], ci, di


# ---------------------------------------------------------------------------
#  Column values and gradients
# ---------------------------------------------------------------------------
def _solve(cost, A_eq, b_eq, bounds):
    for opts in ({}, {'presolve': False}):
        try:
            r = linprog(cost, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs', options=opts)
        except Exception:                                   # noqa: BLE001
            continue
        if r.status == 0 and r.x is not None:
            return r
    return None


def evaluate(S, A, rho, *, grads=True):
    """Bulk-vertex and corner columns of the frame S.

    Returns None if an LP fails, else a dict with
      v_bulk (d-1,), v_corner (d-1,), L, C, J, sv (scaled values, 2(d-1) or d-1),
      G (len(sv), 4, d-1): gradients of sv w.r.t. the free columns (if grads)."""
    d = S.shape[1]
    E16, ci, di = sym_elements_pair(S)
    n_el = E16.shape[1]
    E = P_SYM @ E16
    index = -np.ones((d, d), int)
    index[ci, di] = np.arange(n_el)
    cols = [(a, a) for a in range(1, d)]
    if rho > 0:
        cols += [(0, a) for a in range(1, d)]
    cost = np.ones(1 + 2 * n_el)
    lo = np.zeros(1 + 2 * n_el)
    lo[0] = -G_CAP
    hi = np.full(1 + 2 * n_el, np.inf)
    vals = np.empty(len(cols))
    G = np.zeros((len(cols), 4, d - 1)) if grads else None
    for k, (a, b) in enumerate(cols):
        kk = int(index[a, b])
        target16 = A @ E16[:, kk]
        h = hi.copy()
        h[1 + kk] = 0.0
        h[1 + n_el + kk] = 0.0
        A_eq = np.hstack([E[:, [kk]], E, -E])
        r = _solve(cost, A_eq, P_SYM @ target16, np.column_stack([lo, h]))
        if r is None:
            return None
        vals[k] = float(r.fun)
        if not grads:
            continue
        m = r.x[1:1 + n_el] - r.x[1 + n_el:]
        m[kk] = r.x[0]
        y16 = P_SYM.T @ np.asarray(r.eqlin.marginals, float)
        Y = y16.reshape(4, 4)
        Y = 0.5 * (Y + Y.T)
        Mm = np.zeros((d, d))
        Mm[ci, di] = m
        Mm = Mm + Mm.T                        # diagonal doubled, as d(s_c Y s_c) needs
        g = -Y @ S @ Mm
        Z = (A.T @ y16).reshape(4, 4)
        Z = 0.5 * (Z + Z.T)
        g[:, a] += Z @ S[:, b]
        g[:, b] += Z @ S[:, a]
        G[k] = g[:, 1:]
    nb = d - 1
    v_bulk = vals[:nb]
    v_corner = vals[nb:] if rho > 0 else np.full(nb, np.nan)
    sv = vals.copy()
    if rho > 0:
        sv[nb:] *= rho
        if grads:
            G[nb:] *= rho
    out = {'v_bulk': v_bulk, 'v_corner': v_corner, 'sv': sv, 'G': G,
           'L': max(0.0, float(v_bulk.max())),
           'C': float(np.max(v_corner)) if rho > 0 else np.nan,
           'J': max(0.0, float(sv.max()))}
    return out


def corner_cost(S, A):
    """C = max_a v_0a (total-rate units), also when the search ran with rho = 0."""
    ev = evaluate(S, A, 1.0, grads=False)
    return np.nan if ev is None else ev['C']


# ---------------------------------------------------------------------------
#  Trust-region bundle descent on J
# ---------------------------------------------------------------------------
def descend(S0, A, rho, *, n_iter, w_floor, radius=0.1, shrink=0.5, grow=1.6,
            radius_max=0.5, tol=1e-9):
    """Minimise J(S) from S0.  Every step linearises all columns, solves the
    epigraph LP in an infinity-norm trust region, projects the columns back, and
    is accepted only if the true J decreases.  Returns (J, S) or (inf, S0)."""
    S = with_identity(project(np.asarray(S0, float)[:, 1:], w_floor))
    ev = evaluate(S, A, rho)
    if ev is None:
        return np.inf, S
    d = S.shape[1]
    nvar = 4 * (d - 1)
    c_lp = np.concatenate([np.zeros(nvar), [1.0]])
    for _ in range(n_iter):
        if ev['J'] <= tol or radius < 1e-7:
            break
        rows = np.hstack([ev['G'].reshape(len(ev['sv']), nvar), -np.ones((len(ev['sv']), 1))])
        try:
            res = linprog(c_lp, A_ub=rows, b_ub=-ev['sv'],
                          bounds=[(-radius, radius)] * nvar + [(0.0, None)], method='highs')
        except Exception:                                   # noqa: BLE001
            res = None
        if res is None or res.status != 0:
            radius *= shrink
            continue
        S_new = with_identity(project(S[:, 1:] + res.x[:nvar].reshape(4, d - 1), w_floor))
        ev_new = evaluate(S_new, A, rho)
        pred = ev['J'] - float(res.x[nvar])
        if (ev_new is not None and ev_new['J'] < ev['J'] - tol
                and (pred <= 0 or ev['J'] - ev_new['J'] >= 0.05 * pred)):
            S, ev = S_new, ev_new
            radius = min(radius * grow, radius_max)
        else:
            radius *= shrink
    return ev['J'], S


def random_frame(d, rng, w_floor):
    F = rng.standard_normal((4, d - 1))
    F = F / column_norms(F)
    F = F * rng.uniform(max(w_floor, 0.2), 1.0, size=d - 1)
    return with_identity(F)


def optimise_point(S_stored, A, rho, d, *, n_iter, n_rand, n_kicks, kick_scale, w_floor, rng):
    """Best (J, S, name) over the stored frame, the seed library, random frames
    and kicked restarts of the incumbent."""
    starts = [('stored', np.asarray(S_stored, float))]
    try:
        for name, S in seed_library(d, A=A, complex_frames=False).items():
            S = np.asarray(S)
            if not np.iscomplexobj(S) or not np.any(S.imag != 0):
                starts.append((f'lib_{name}', np.real(S).astype(float)))
    except Exception:                                       # noqa: BLE001
        pass
    for k in range(n_rand):
        starts.append((f'rand{k}', random_frame(d, rng, w_floor)))
    best_J, best_S, best_name = np.inf, starts[0][1], 'none'
    for name, S0 in starts:
        J, S = descend(S0, A, rho, n_iter=n_iter, w_floor=w_floor)
        if J < best_J:
            best_J, best_S, best_name = J, S, name
        if best_J <= ZERO_TOL:
            break
    for k in range(n_kicks):
        if not np.isfinite(best_J) or best_J <= ZERO_TOL:
            break
        S0 = best_S.copy()
        S0[:, 1:] += kick_scale * rng.standard_normal((4, d - 1))
        J, S = descend(S0, A, rho, n_iter=n_iter, w_floor=w_floor)
        if J < best_J:
            best_J, best_S, best_name = J, S, best_name + '+kick'
    return best_J, best_S, best_name


# ---------------------------------------------------------------------------
#  Self-test
# ---------------------------------------------------------------------------
def self_test(family, N_model, M_species, seed=0):
    rng = np.random.default_rng(seed)
    A = build_ensemble(family, N_model, 0.0, M_species, 0.7, 0.1).As[0]
    swap = np.arange(16).reshape(4, 4).T.ravel()
    if float(np.max(np.abs(A[np.ix_(swap, swap)] - A))) > 1e-12:
        raise SystemExit('self-test FAILED: pair patch not swap symmetric')
    d = 5
    S = random_frame(d, rng, 0.3)
    ev = evaluate(S, A, 1.0)
    if ev is None:
        raise SystemExit('self-test FAILED: LP did not solve')

    # (1) bulk columns against the pair LP of the screening script
    D2 = np.kron(S, S)
    cols, _ = scr.column_lps(D2, A @ D2)
    if cols is None:
        raise SystemExit('self-test FAILED: pair LP did not solve')
    diag = cols[np.arange(1, d) * d + np.arange(1, d)]
    dev_bulk = float(np.max(np.abs(diag - ev['v_bulk'])))
    over = float(np.max(ev['v_corner'] - cols[np.arange(1, d)]))      # merged <= unmerged
    print(f'  self-test bulk columns vs pair LP: {dev_bulk:.1e};  corner minus pair column (0, a): '
          f'max {over:.1e} (must be <= 0)')

    # (2) corner columns against a brute-force N = 3 generator
    N = 3
    A_full = sum(scr.embed_pair(A, i, j, N) for i in range(N) for j in range(i + 1, N)) / (N - 1)
    keys, Eb = scr.sym_elements(S, N)
    index = {k: i for i, k in enumerate(keys)}
    reach = [k for k in keys if k[0] >= N - 2]              # (N - 2) identities + two more
    dev_corner = 0.0
    for a in range(1, d):
        n = [0] * d
        n[0], n[a] = N - 1, 1
        j = index[tuple(n)]
        sub = [index[k] for k in reach if index[k] != j]
        Esub = Eb[:, sub]
        A_eq = np.hstack([Eb[:, [j]], Esub, -Esub])
        bounds = [(-G_CAP, None)] + [(0.0, None)] * (2 * len(sub))
        r = _solve(np.ones(A_eq.shape[1]), A_eq, A_full @ Eb[:, j], bounds)
        if r is None:
            raise SystemExit('self-test FAILED: brute-force corner LP did not solve')
        dev_corner = max(dev_corner, abs(float(r.fun) - ev['v_corner'][a - 1]))
    print(f'  self-test corner columns vs brute force at N = {N}: {dev_corner:.1e}')

    # (3) gradients against central differences
    h, dev_grad, scale = 1e-6, 0.0, 0.0
    for _ in range(12):
        i, c = int(rng.integers(4)), int(rng.integers(1, d))
        Sp, Sm = S.copy(), S.copy()
        Sp[i, c] += h
        Sm[i, c] -= h
        ep, em = evaluate(Sp, A, 1.0, grads=False), evaluate(Sm, A, 1.0, grads=False)
        if ep is None or em is None:
            continue
        fd = (ep['sv'] - em['sv']) / (2 * h)
        an = ev['G'][:, i, c - 1]
        dev_grad = max(dev_grad, float(np.max(np.abs(fd - an))))
        scale = max(scale, float(np.max(np.abs(fd))))
    print(f'  self-test gradients vs finite differences: {dev_grad:.1e} (largest derivative {scale:.2g})')

    bad = dev_bulk > 1e-6 or over > 1e-6 or dev_corner > 1e-6 or dev_grad > 1e-3 * (1.0 + scale)
    if bad:
        raise SystemExit('self-test FAILED')
    print('  self-test OK')


# ---------------------------------------------------------------------------
#  One grid point
# ---------------------------------------------------------------------------
FIELDS = ('stored', 'J0', 'L0', 'C0', 'J', 'L', 'C', 'wmin0', 'wmin', 'pair_opt', 'U', 'seconds')


def process_point(task):
    (path, family, N, M_species, d_exts, rho, n_iter, n_rand, n_kicks, kick_scale,
     w_floor, with_U, u_rand, seed) = task
    with np.load(path, allow_pickle=True) as z:
        rec = {k: z[k] for k in z.files}
    ix, iy = int(rec['ix']), int(rec['iy'])
    out = {'ix': ix, 'iy': iy}
    A = build_ensemble(family, N, 0.0, M_species, float(rec['lam_ratio']), float(rec['y'])).As[0]
    rng = np.random.default_rng(seed + 1000 * ix + iy)
    for d in d_exts:
        r = {k: np.nan for k in FIELDS}
        r['status'], r['start'] = 'ok', ''
        out[d] = r
        if f'S_shared_{d}' not in rec:
            r['status'] = 'missing'
            continue
        S0 = np.asarray(rec[f'S_shared_{d}'])
        if np.iscomplexobj(S0) and np.any(S0.imag != 0):
            r['status'] = 'complex'
            continue
        S0 = np.real(S0).astype(float)
        for key in (f'F_shared_cert_{d}', f'F_shared_{d}'):
            if key in rec:
                r['stored'] = float(rec[key])
                break
        if np.isfinite(r['stored']) and r['stored'] <= ZERO_TOL:
            r['status'] = 'zero'
            continue
        t0 = time.time()
        ev0 = evaluate(S0, A, rho, grads=False)
        if ev0 is None:
            r['status'] = 'lp_failed'
            continue
        r['J0'], r['L0'] = ev0['J'], ev0['L']
        r['C0'] = corner_cost(S0, A)
        r['wmin0'] = float(column_norms(S0[:, 1:]).min())
        J, S, name = optimise_point(S0, A, rho, d, n_iter=n_iter, n_rand=n_rand, n_kicks=n_kicks,
                                    kick_scale=kick_scale, w_floor=w_floor, rng=rng)
        if not np.isfinite(J):
            r['status'] = 'lp_failed'
            continue
        ev = evaluate(S, A, rho, grads=False)
        if ev is None:
            r['status'] = 'lp_failed'
            continue
        r['J'], r['L'], r['start'] = ev['J'], ev['L'], name
        r['C'] = corner_cost(S, A)
        r['wmin'] = float(column_norms(S[:, 1:]).min())
        r['S'] = S
        if with_U and J < r['stored'] - GAIN_TOL:
            D2 = np.kron(S, S)
            cols, H = scr.column_lps(D2, A @ D2)
            if cols is not None:
                r['pair_opt'] = float(np.max(cols))
                Q, zero = scr.group_matrix(H, d)
                U, _ = scr.maximise_f(Q, zero, d, n_rand=u_rand, n_iter=2000, tol=1e-12, rng=rng)
                r['U'] = float(U)
        r['seconds'] = time.time() - t0
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--family', default='dicke_dec')
    ap.add_argument('--N', type=int, default=100)
    ap.add_argument('--M', type=int, default=4, help='species count in the run folder name')
    ap.add_argument('--d_exts', type=int, nargs='+', default=[8, 12])
    ap.add_argument('--results', default='results_dicke_disorder')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--rho', type=float, default=None,
                    help='weight of the corner columns per pair; default 2 / N, 0 = pure L')
    ap.add_argument('--w_floor', type=float, default=1e-3, help='smallest column norm allowed')
    ap.add_argument('--n_iter', type=int, default=60, help='bundle iterations per start')
    ap.add_argument('--n_rand', type=int, default=2, help='random starting frames')
    ap.add_argument('--n_kicks', type=int, default=2, help='kicked restarts of the incumbent')
    ap.add_argument('--kick_scale', type=float, default=0.05)
    ap.add_argument('--stride', type=int, default=1, help='keep every stride-th grid index')
    ap.add_argument('--no_U', action='store_true', help='skip the upper estimate at the optimum')
    ap.add_argument('--u_rand', type=int, default=20)
    ap.add_argument('--tag', default='', help='suffix of the output file name')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no_self_test', action='store_true')
    ap.add_argument('--self_test_only', action='store_true')
    args = ap.parse_args()
    rho = 2.0 / args.N if args.rho is None else float(args.rho)

    if not args.no_self_test:
        self_test(args.family, args.N, args.M)
    if args.self_test_only:
        return

    root = REPO / args.results
    folder = root / f'{args.family}_N{args.N}_M{args.M}_w0.00'
    files = sorted(folder.glob('pt_*.npz'))
    if not files:
        raise SystemExit(f'no point files in {folder}')
    panels = np.load(root / f'{args.family}_N{args.N}_M{args.M}_panels.npz', allow_pickle=True)
    lam_vals, y_vals = panels['lam_ratio_vals'], panels['y_vals']
    shape = (len(lam_vals), len(y_vals))
    d_exts = tuple(sorted(args.d_exts))
    if args.stride > 1:
        keep = []
        for p in files:
            with np.load(p, allow_pickle=True) as z:
                if int(z['ix']) % args.stride == 0 and int(z['iy']) % args.stride == 0:
                    keep.append(p)
        files = keep
    tasks = [(str(p), args.family, args.N, args.M, d_exts, rho, args.n_iter, args.n_rand,
              args.n_kicks, args.kick_scale, args.w_floor, not args.no_U, args.u_rand, args.seed)
             for p in files]
    print(f'{args.family}, N = {args.N}: {len(tasks)} points, d_ext {list(d_exts)}, rho = {rho:g}, '
          f'w_floor = {args.w_floor:g}, {args.jobs} job(s)', flush=True)

    arr = {d: {k: np.full(shape, np.nan) for k in FIELDS} for d in d_exts}
    status = {d: np.full(shape, '', dtype=object) for d in d_exts}
    start = {d: np.full(shape, '', dtype=object) for d in d_exts}
    frames = {d: np.full(shape + (4, d), np.nan) for d in d_exts}

    def store(res):
        i, j = res['ix'], res['iy']
        for d in d_exts:
            r = res[d]
            for k in FIELDS:
                arr[d][k][i, j] = r[k]
            status[d][i, j] = r['status']
            start[d][i, j] = r['start']
            if 'S' in r:
                frames[d][i, j] = r['S']

    if args.jobs > 1:
        with Pool(args.jobs) as pool:
            for k, res in enumerate(pool.imap_unordered(process_point, tasks), 1):
                store(res)
                if k % 10 == 0:
                    print(f'  {k}/{len(tasks)}', flush=True)
    else:
        for k, t in enumerate(tasks, 1):
            store(process_point(t))
            if k % 10 == 0:
                print(f'  {k}/{len(tasks)}', flush=True)

    saved = {'lam_ratio_vals': lam_vals, 'y_vals': y_vals, 'rho': rho, 'w_floor': args.w_floor}
    for d in d_exts:
        for k in FIELDS:
            saved[f'{k}_{d}'] = arr[d][k]
        saved[f'status_{d}'] = status[d].astype(str)
        saved[f'start_{d}'] = start[d].astype(str)
        saved[f'S_{d}'] = frames[d]
    out = root / f'{args.family}_N{args.N}_sym_lmin{args.tag}.npz'
    np.savez(out, **saved)

    for d in d_exts:
        st = status[d]
        a = arr[d]
        done = (st == 'ok')
        print(f'\nd_ext = {d}: {int(done.sum())} points optimised, {int((st == "zero").sum())} already at '
              f'zero (skipped), {int((st == "lp_failed").sum())} LP failures')
        if not done.any():
            continue
        stored, J, J0 = a['stored'][done], a['J'][done], a['J0'][done]
        print(f'  bound at the stored frame, J0 / stored: median {np.median(J0 / stored):.3f}, '
              f'min {np.min(J0 / stored):.3f}')
        print(f'  minimised bound,           J  / stored: median {np.median(J / stored):.3f}, '
              f'min {np.min(J / stored):.3f}, max {np.max(J / stored):.3f}')
        for cut in (0.99, 0.9, 0.5):
            print(f'    J < {cut:g} x stored at {int((J < cut * stored).sum())} / {int(done.sum())} points')
        zero = J <= ZERO_TOL
        print(f'  bound at zero (J <= {ZERO_TOL:g}): {int(zero.sum())} points '
              f'(candidates for new zero-rate points)')
        print(f'  smallest column norm: stored median {np.nanmedian(a["wmin0"][done]):.3f}, '
              f'optimum median {np.nanmedian(a["wmin"][done]):.3f}, min {np.nanmin(a["wmin"][done]):.2e}; '
              f'at the floor at {int((a["wmin"][done] <= 1.01 * args.w_floor).sum())} points')
        print(f'  corner cost C (total-rate units): stored median {np.nanmedian(a["C0"][done]):.3g}, '
              f'optimum median {np.nanmedian(a["C"][done]):.3g}, max {np.nanmax(a["C"][done]):.3g}; '
              f'C > 0 at {int((a["C"][done] > ZERO_TOL).sum())} points')
        U = a['U'][done]
        has = np.isfinite(U)
        if has.any():
            print(f'  upper estimate at the optimal frame ({int(has.sum())} points): U / stored median '
                  f'{np.median(U[has] / stored[has]):.3f}, min {np.min(U[has] / stored[has]):.3f}; '
                  f'U < stored at {int((U[has] < stored[has] - GAIN_TOL).sum())}, '
                  f'U <= {ZERO_TOL:g} at {int((U[has] <= ZERO_TOL).sum())}')
        print(f'  time per point: median {np.nanmedian(a["seconds"][done]):.0f} s')
    print(f'\nsaved {out}')


if __name__ == '__main__':
    main()

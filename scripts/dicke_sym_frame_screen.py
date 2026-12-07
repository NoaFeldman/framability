"""Screening test of the occupation-number (symmetrised product operator) frame
on the homogeneous open Dicke model, with the stored d_ext = 4, 8, 12 frames.

Frame.  For a one-site frame S = {s_0 = 1, ..., s_{d-1}} and occupations
n = (n_0, ..., n_{d-1}), sum n = N, the element E_n is the average over all
arrangements of n_a copies of s_a on the N atoms.  With L = sum_{i<j} L_ij/(N-1)
and ANY valid pair decomposition  A_12 (s_a (x) s_b) = sum_cd m[cd, ab] s_c (x) s_d
(the pair patch must be swap symmetric),

    A E_n = 1/(2(N-1)) sum_ab n_a (n_b - delta_ab) sum_cd m[cd, ab] E_{n - e_a - e_b + e_c + e_d}.

Per pair (the full rate is N/2 times these numbers), with x = n/N -> continuous:

    f(x) = Re sum_{Delta = 0} (...) + sum_{Delta != 0} | sum_{(ab -> cd) in Delta} x_a x_b m[cd, ab] |,

where Delta = e_c + e_d - e_a - e_b is the occupation change.

Three numbers per grid point and d_ext, all per pair:
    pair  = max_ab c_ab     the rate used so far (every column solved by its own LP)
    U     = max_x f(x; m)   symmetrised frame with the per-column optimal decompositions m
    L     = max_a c_aa      same-type columns; U >= L for this frame and these m
so L <= U <= pair.  U < pair: a gain without re-optimising the frame.
L = pair: this frame gains nothing.

Caveats.
  * U is found by a multi-start monotone ascent (sign pattern + Baum-Eagon step),
    so it is a LOWER estimate of the true maximum over x.  At d_ext = 4 the frame
    is a basis and the maximum over all occupations at the actual N is enumerated
    exactly; compare the two there.
  * m is optimal column by column, not for the symmetrised objective, so the true
    symmetrised rate of the same frame can be below U.
  * Real frames only (the stored frames of the disorder pipeline are real).
  * Interior columns (unbounded LP) are capped at a diagonal of -G_CAP.

Self-test (runs first): the formula against a brute-force N = 3, 4 generator,
for a basis (d = 4) and for an overcomplete frame (d = 5) with LP decompositions.

Input : results_dicke_disorder/<family>_N<N>_M<M>_w0.00/pt_*.npz   (S_shared_<d>)
Output: results_dicke_disorder/<family>_N<N>_sym_screen.npz and a printed summary.

Usage:
    python scripts/dicke_sym_frame_screen.py --jobs 8
    python scripts/dicke_sym_frame_screen.py --family dicke_dec_k025 --d_exts 8 12 --jobs 8
    python scripts/dicke_sym_frame_screen.py --self_test_only
"""
from __future__ import annotations

import argparse
import itertools
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from framability_rate import _highs                       # noqa: E402
from framability_rate_disorder import build_ensemble      # noqa: E402

ZERO_TOL = 1e-5      # rates below this count as zero (paper convention)
GAIN_TOL = 1e-6      # differences below this count as no gain
G_CAP = 10.0         # lower bound -G_CAP on the diagonal of an interior column


# ---------------------------------------------------------------------------
#  Pair decompositions: one LP per column
# ---------------------------------------------------------------------------
def column_lps(D, Y):
    """Per-column optimal decompositions D H = Y.
    Returns (cols, H): cols[j] = H_jj + sum_{k != j} |H_kj| minimal, or (None, None)."""
    n, m = D.shape
    cols = np.empty(m)
    H = np.zeros((m, m))
    cost = np.ones(1 + 2 * m)
    for j in range(m):
        bounds = [(-G_CAP, None)] + [(0.0, None)] * (2 * m)
        bounds[1 + j] = (0.0, 0.0)             # the diagonal lives in the signed variable
        bounds[1 + m + j] = (0.0, 0.0)
        A_eq = np.hstack([D[:, [j]], D, -D])
        r = _highs(cost, A_eq=A_eq, b_eq=Y[:, j], bounds=bounds, opts={})
        if r is None or r.status != 0:
            return None, None
        H[:, j] = r.x[1:1 + m] - r.x[1 + m:]
        H[j, j] = r.x[0]
        cols[j] = float(r.fun)
    return cols, H


# ---------------------------------------------------------------------------
#  Occupation changes
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def build_groups(d):
    """For every entry H[cd, ab] (row-major flat index) the id of its occupation
    change Delta = e_c + e_d - e_a - e_b.  Returns (gid, ab, n_groups, zero_id)."""
    m = d * d
    k = np.arange(m * m)
    cd, ab = k // m, k % m
    c, e = cd // d, cd % d
    a, b = ab // d, ab % d
    rows = np.arange(m * m)
    delta = np.zeros((m * m, d), dtype=np.int8)
    np.add.at(delta, (rows, c), 1)
    np.add.at(delta, (rows, e), 1)
    np.add.at(delta, (rows, a), -1)
    np.add.at(delta, (rows, b), -1)
    uniq, gid = np.unique(delta, axis=0, return_inverse=True)
    gid = np.asarray(gid).ravel()
    zero = int(np.flatnonzero(~uniq.any(axis=1))[0])
    return gid, ab, int(len(uniq)), zero


def group_matrix(H, d):
    """Q (n_groups x d^2): Q[g, ab] = sum of m[cd, ab] over (c, d) with change g."""
    gid, ab, n_groups, zero = build_groups(d)
    Q = csr_matrix((np.asarray(H, float).ravel(), (gid, ab)), shape=(n_groups, d * d))
    Q.sum_duplicates()
    return Q, zero


def f_of_weights(Q, zero, w):
    """Column cost per pair for pair-type weights w (d^2,), sum w = 1."""
    amp = Q @ w
    return float(np.abs(amp).sum() - abs(amp[zero]) + amp[zero])


def weights_inf(x):
    return np.outer(x, x).ravel()


def weights_N(n, N):
    n = np.asarray(n, float)
    return (np.outer(n, n) - np.diag(n)).ravel() / (N * (N - 1))


# ---------------------------------------------------------------------------
#  max_x f(x): monotone ascent
# ---------------------------------------------------------------------------
def ascend(x, Q, QT, zero, d, n_iter, tol):
    """f(x) = max over sign patterns sigma of x^T V_sigma x.  Fix sigma = sign(amp),
    take one Baum-Eagon step on the shifted (entrywise positive) form, repeat.
    Both half-steps cannot decrease f."""
    best, x_best, stall = -np.inf, x.copy(), 0
    for _ in range(n_iter):
        amp = Q @ np.outer(x, x).ravel()
        val = float(np.abs(amp).sum() - abs(amp[zero]) + amp[zero])
        if val > best + tol * (1.0 + abs(val)):
            stall = 0
        else:
            stall += 1
        if val > best:
            best, x_best = val, x.copy()
        if stall >= 25:
            break
        sig = np.sign(amp)
        sig[zero] = 1.0
        V = np.asarray(QT @ sig).reshape(d, d)
        V = 0.5 * (V + V.T)
        V = V - V.min() + 1e-12
        y = V @ x
        s = float(x @ y)
        if not s > 0:
            break
        x = x * y / s
    return best, x_best


def starts(d, n_rand, rng):
    u = np.full(d, 1.0 / d)
    out = [u.copy()]
    for a in range(d):
        x = 0.1 * u
        x[a] += 0.9
        out.append(x)
    for a in range(d):
        for b in range(a + 1, d):
            x = 0.1 * u
            x[a] += 0.45
            x[b] += 0.45
            out.append(x)
    for alpha in (1.0, 0.3):
        for _ in range(n_rand):
            x = rng.dirichlet(np.full(d, alpha)) + 1e-9
            out.append(x / x.sum())
    return out


def maximise_f(Q, zero, d, *, n_rand, n_iter, tol, rng):
    QT = Q.T.tocsr()
    best, x_best = -np.inf, None
    eye = np.eye(d)
    for a in range(d):                                  # vertices: the same-type columns
        v = f_of_weights(Q, zero, weights_inf(eye[a]))
        if v > best:
            best, x_best = v, eye[a].copy()
    ts = np.linspace(0.0, 1.0, 21)[1:-1]
    for a in range(d):                                  # edges: two-element mixtures
        for b in range(a + 1, d):
            for t in ts:
                x = (1 - t) * eye[a] + t * eye[b]
                v = f_of_weights(Q, zero, weights_inf(x))
                if v > best:
                    best, x_best = v, x
    for x0 in starts(d, n_rand, rng):
        v, x = ascend(x0, Q, QT, zero, d, n_iter, tol)
        if v > best:
            best, x_best = v, x
    return best, x_best


def round_occupation(x, N):
    raw = np.asarray(x, float) * N
    n = np.floor(raw).astype(int)
    order = np.argsort(-(raw - n))
    for k in range(int(N - n.sum())):
        n[order[k % len(n)]] += 1
    return n


def exact_enumeration(Q, zero, N):
    """d = 4 only: max of the column cost over ALL occupations of N atoms."""
    Qd = Q.toarray()
    r = np.arange(N + 1)
    n1, n2, n3 = np.meshgrid(r, r, r, indexing='ij')
    keep = (n1 + n2 + n3) <= N
    n1, n2, n3 = n1[keep], n2[keep], n3[keep]
    occ = np.stack([N - n1 - n2 - n3, n1, n2, n3], axis=1).astype(float)
    best, arg = -np.inf, None
    idx = np.arange(4)
    for s in range(0, len(occ), 20000):
        o = occ[s:s + 20000]
        W = o[:, :, None] * o[:, None, :]
        W[:, idx, idx] -= o
        amp = W.reshape(len(o), 16) @ Qd.T / (N * (N - 1))
        val = np.abs(amp).sum(axis=1) - np.abs(amp[:, zero]) + amp[:, zero]
        k = int(np.argmax(val))
        if val[k] > best:
            best, arg = float(val[k]), o[k].astype(int)
    return best, arg


# ---------------------------------------------------------------------------
#  Self-test: the formula against a brute-force small-N generator
# ---------------------------------------------------------------------------
def embed_pair(A, i, j, N):
    """A (16 x 16, Pauli coordinates of two sites) acting on sites i < j of N."""
    A4 = np.asarray(A, float).reshape(4, 4, 4, 4)
    T = np.eye(4 ** N).reshape([4] * N + [4 ** N])
    R = np.tensordot(A4, T, axes=([2, 3], [i, j]))
    R = np.moveaxis(R, [0, 1], [i, j])
    return R.reshape(4 ** N, 4 ** N)


def sym_elements(S, N):
    d = S.shape[1]
    vecs, counts = {}, {}
    for tau in itertools.product(range(d), repeat=N):
        v = S[:, tau[0]]
        for t in tau[1:]:
            v = np.kron(v, S[:, t])
        n = tuple(int(q) for q in np.bincount(tau, minlength=d))
        vecs[n] = vecs.get(n, 0.0) + v
        counts[n] = counts.get(n, 0) + 1
    keys = sorted(vecs)
    return keys, np.stack([vecs[k] / counts[k] for k in keys], axis=1)


def sym_matrix(m2, keys, N, d):
    index = {k: i for i, k in enumerate(keys)}
    M = np.zeros((len(keys), len(keys)))
    for n in keys:
        for a in range(d):
            for b in range(d):
                w = n[a] * (n[b] - (a == b))
                if w == 0:
                    continue
                for c in range(d):
                    for e in range(d):
                        t = list(n)
                        t[a] -= 1
                        t[b] -= 1
                        t[c] += 1
                        t[e] += 1
                        M[index[tuple(t)], index[n]] += w * m2[c * d + e, a * d + b] / (2 * (N - 1))
    return M


def self_test(family, N_model, M_species, seed=0):
    rng = np.random.default_rng(seed)
    A = build_ensemble(family, N_model, 0.0, M_species, 0.7, 0.1).As[0]
    swap = np.arange(16).reshape(4, 4).T.ravel()
    asym = float(np.max(np.abs(A[np.ix_(swap, swap)] - A)))
    if asym > 1e-12:
        raise SystemExit(f'self-test FAILED: pair patch not swap symmetric ({asym:.2e})')
    S4 = np.eye(4) + 0.3 * rng.standard_normal((4, 4))
    S4[:, 0] = [1.0, 0.0, 0.0, 0.0]
    extra = rng.standard_normal((4, 1))
    S5 = np.hstack([S4, extra / np.linalg.norm(extra)])
    worst = 0.0
    for S, label in ((S4, 'basis d=4'), (S5, 'overcomplete d=5')):
        d = S.shape[1]
        D2 = np.kron(S, S)
        if d == 4:
            m2 = np.linalg.solve(D2, A @ D2)
        else:
            _, m2 = column_lps(D2, A @ D2)
            if m2 is None:
                raise SystemExit('self-test FAILED: column LP did not solve')
        for N in (3, 4):
            A_full = sum(embed_pair(A, i, j, N) for i in range(N) for j in range(i + 1, N)) / (N - 1)
            keys, E = sym_elements(S, N)
            M = sym_matrix(m2, keys, N, d)
            res = float(np.max(np.abs(A_full @ E - E @ M)))
            Q, zero = group_matrix(m2, d)
            dev = 0.0
            for k, n in enumerate(keys):
                col = M[:, k]
                cost = (col[k] + np.abs(col).sum() - abs(col[k])) / (N / 2.0)
                dev = max(dev, abs(cost - f_of_weights(Q, zero, weights_N(n, N))))
            print(f'  self-test {label}, N = {N}: {len(keys)} elements, '
                  f'residual {res:.1e}, column-cost mismatch {dev:.1e}')
            worst = max(worst, res, dev)
    if worst > 1e-8:
        raise SystemExit(f'self-test FAILED ({worst:.2e})')
    print('  self-test OK')


# ---------------------------------------------------------------------------
#  One grid point
# ---------------------------------------------------------------------------
def process_point(task):
    path, family, N, M_species, d_exts, do_all, n_rand, n_iter, tol, seed = task
    with np.load(path, allow_pickle=True) as z:
        rec = {k: z[k] for k in z.files}
    ix, iy = int(rec['ix']), int(rec['iy'])
    out = {'ix': ix, 'iy': iy}
    A = build_ensemble(family, N, 0.0, M_species, float(rec['lam_ratio']), float(rec['y'])).As[0]
    rng = np.random.default_rng(seed + 1000 * ix + iy)
    for d in d_exts:
        r = {'stored': np.nan, 'pair': np.nan, 'L': np.nan, 'U': np.nan, 'U_N': np.nan,
             'U_exact': np.nan, 'same': -1, 'ident': -1, 'support': -1, 'status': 'ok'}
        out[d] = r
        if f'S_shared_{d}' not in rec:
            r['status'] = 'missing'
            continue
        S = np.asarray(rec[f'S_shared_{d}'])
        if np.iscomplexobj(S) and np.any(S.imag != 0):
            r['status'] = 'complex'
            continue
        S = np.real(S).astype(float)
        for key in (f'F_shared_cert_{d}', f'F_shared_{d}'):
            if key in rec:
                r['stored'] = float(rec[key])
                break
        if not do_all and np.isfinite(r['stored']) and r['stored'] <= ZERO_TOL:
            r['status'] = 'zero'
            r['pair'] = r['stored']
            continue
        D = np.kron(S, S)
        Y = A @ D
        cols, H = column_lps(D, Y)
        if cols is None or float(np.max(np.abs(D @ H - Y))) > 1e-7:
            r['status'] = 'lp_failed'
            continue
        j = int(np.argmax(cols))
        a, b = j // d, j % d
        r['pair'] = float(cols[j])
        r['same'] = int(a == b)
        is_id = np.allclose(S[:, 0], [1.0, 0.0, 0.0, 0.0], atol=1e-9)
        r['ident'] = int(is_id and (a == 0 or b == 0))
        r['L'] = float(np.max(cols[np.arange(d) * d + np.arange(d)]))
        Q, zero = group_matrix(H, d)
        U, x = maximise_f(Q, zero, d, n_rand=n_rand, n_iter=n_iter, tol=tol, rng=rng)
        r['U'] = float(U)
        r['support'] = int(np.sum(x > 1e-3))
        r['x'] = x
        r['U_N'] = f_of_weights(Q, zero, weights_N(round_occupation(x, N), N))
        if d == 4:
            r['U_exact'], _ = exact_enumeration(Q, zero, N)
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--family', default='dicke_dec')
    ap.add_argument('--N', type=int, default=100)
    ap.add_argument('--M', type=int, default=4, help='species count in the run folder name')
    ap.add_argument('--d_exts', type=int, nargs='+', default=[4, 8, 12])
    ap.add_argument('--results', default='results_dicke_disorder')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--all', action='store_true', help='also treat points already at zero rate')
    ap.add_argument('--n_rand', type=int, default=20)
    ap.add_argument('--n_iter', type=int, default=2000)
    ap.add_argument('--tol', type=float, default=1e-12)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no_self_test', action='store_true')
    ap.add_argument('--self_test_only', action='store_true')
    args = ap.parse_args()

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
    tasks = [(str(p), args.family, args.N, args.M, d_exts, args.all, args.n_rand,
              args.n_iter, args.tol, args.seed) for p in files]
    print(f'{args.family}, N = {args.N}: {len(tasks)} points, d_ext {list(d_exts)}, {args.jobs} job(s)',
          flush=True)

    fields = ('stored', 'pair', 'L', 'U', 'U_N', 'U_exact')
    arr = {d: {k: np.full(shape, np.nan) for k in fields} for d in d_exts}
    flag = {d: {k: np.full(shape, -1, int) for k in ('same', 'ident', 'support')} for d in d_exts}
    status = {d: np.full(shape, '', dtype=object) for d in d_exts}
    xstar = {d: np.full(shape + (d,), np.nan) for d in d_exts}

    def store(res):
        i, j = res['ix'], res['iy']
        for d in d_exts:
            r = res[d]
            for k in fields:
                arr[d][k][i, j] = r[k]
            for k in ('same', 'ident', 'support'):
                flag[d][k][i, j] = r[k]
            status[d][i, j] = r['status']
            if 'x' in r:
                xstar[d][i, j] = r['x']

    if args.jobs > 1:
        with Pool(args.jobs) as pool:
            for k, res in enumerate(pool.imap_unordered(process_point, tasks), 1):
                store(res)
                if k % 20 == 0:
                    print(f'  {k}/{len(tasks)}', flush=True)
    else:
        for k, t in enumerate(tasks, 1):
            store(process_point(t))
            if k % 20 == 0:
                print(f'  {k}/{len(tasks)}', flush=True)

    saved = {'lam_ratio_vals': lam_vals, 'y_vals': y_vals}
    for d in d_exts:
        for k in fields:
            saved[f'{k}_{d}'] = arr[d][k]
        for k in ('same', 'ident', 'support'):
            saved[f'{k}_{d}'] = flag[d][k]
        saved[f'status_{d}'] = status[d].astype(str)
        saved[f'x_{d}'] = xstar[d]
    out = root / f'{args.family}_N{args.N}_sym_screen.npz'
    np.savez(out, **saved)

    for d in d_exts:
        st = status[d]
        pair, L, U = arr[d]['pair'], arr[d]['L'], arr[d]['U']
        done = (st == 'ok')
        print(f'\nd_ext = {d}: {int(done.sum())} points analysed, {int((st == "zero").sum())} already at zero '
              f'(skipped), {int((st == "lp_failed").sum())} LP failures, '
              f'{int(np.isin(st, ["missing", "complex"]).sum())} without a real stored frame')
        if not done.any():
            continue
        dev = np.abs(pair[done] - arr[d]['stored'][done])
        print(f'  per-column LP vs stored rate: max deviation {np.nanmax(dev):.2e}')
        pos = done & (pair > ZERO_TOL)
        if not pos.any():
            continue
        same = flag[d]['same'][pos] == 1
        print(f'  binding column of the pair patch: same-type at {int(same.sum())} / {int(pos.sum())} points '
              f'(no gain possible for this frame), with the identity at {int((flag[d]["ident"][pos] == 1).sum())}')
        room = pos & (L < pair - GAIN_TOL)
        gain = pos & (U < pair - GAIN_TOL)
        print(f'  same-type bound below the pair rate (room for a gain): {int(room.sum())} / {int(pos.sum())}')
        print(f'  symmetrised bound below the pair rate (gain shown):    {int(gain.sum())} / {int(pos.sum())}')
        ratio = U[pos] / pair[pos]
        print(f'  U / pair: median {np.median(ratio):.3f}, min {np.min(ratio):.3f};  '
              f'L / pair: median {np.median(L[pos] / pair[pos]):.3f}, min {np.min(L[pos] / pair[pos]):.3f}')
        new_zero = pos & (U <= ZERO_TOL)
        maybe_zero = pos & (L <= ZERO_TOL)
        print(f'  new zero-rate points (U <= {ZERO_TOL:g}): {int(new_zero.sum())};  '
              f'points where only mixed columns are positive (L <= {ZERO_TOL:g}): {int(maybe_zero.sum())}')
        for i, j in np.argwhere(new_zero)[:20]:
            print(f'    lam/lam_c = {lam_vals[i]:.2f}, y = {y_vals[j]:.3f}: pair {pair[i, j]:.4g} -> U {U[i, j]:.2e}')
        if d == 4:
            ex = arr[d]['U_exact']
            ok = pos & np.isfinite(ex)
            print(f'  d = 4 exact enumeration at N = {args.N}: max |exact - search| = '
                  f'{np.max(np.abs(ex[ok] - U[ok])):.2e}, exact below the pair rate at '
                  f'{int((ex[ok] < pair[ok] - GAIN_TOL).sum())} / {int(ok.sum())} points')
    print(f'\nsaved {out}')


if __name__ == '__main__':
    main()

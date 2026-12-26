"""
d12 check of the dissipative XYZ rate (model xyz_g1 of trotter_lindbladian_scan:
H = sum Jx XX + Jy YY + Jz ZZ, decay gamma, Jz = 1, gamma/z = 1, any lattice).

Question: the coarse d8 map (scripts/submit_xyz_rate.sh) equals the rescaled
Pauli frame on most of the plane; it beats it only (a) near the Ising corner
and (b) in the quadrant Jx, Jy > Jz, where the gain (0.05-0.23) starts on the
U(1) lines Jx = Jz, Jy = Jz.  Does (b) survive at d12, does its onset stay on
Jx = Jz, and does a kink appear at the mean-field FM boundary at d12?

Fine rows (one point per task): Jy = 1.5, 2.0 (cross the onset at Jx = 1 inside
quadrant (b)) and Jy = 0.5 (a control row: d8 = rescaled Pauli there; it
crosses the MF boundary at Jx = 1 + (g/4)^2 / (1 - Jy) = 1.125); Jx = 0.5 ..
2.0 step 0.05: 31 points per row, 93 in all.

Starts come from the coarse map (<coarse_root>/<model>_s2/, read only): the
d8 / d4 frames of the coarse points bracketing the fine point (own coarse row
and the rows next to it) and of the MIRROR points (Jy, Jx), mapped by ROT (the
pi/2 rotation about z in the Pauli basis, X -> Y, Y -> -X), which takes a
frame of (Jx, Jy) to a frame of (Jy, Jx) at the same rate (checked in the
smoke test).

Stages (--stage), each one array over the 93 points:
  seed    d8, then d12.  d8 starts: coarse frames, the seed library.  d12
          starts: this point's d8 frame split (kicked copies of its columns)
          and augmented (clock phases), the library.  The best --n_polish are
          polished, then --hops kicks, each followed by a polish.
          -> pt_<ix>_<ir>_seed_d<m>.npz
  refine  one round (--round) at --d_ext: starts = own frame, the frames of
          the neighbours +-1 .. +-row_radius along the row, at d12 also the own
          d8 frame split; polish + hops.  Written only if the certified rate
          drops by more than --min_gain.
          -> pt_<ix>_<ir>_ref_d<m>_r<NN>.npz  (rate_<m>_prev = before)
Output: <out_root>/rows_<model>/ (ix = Jx index, iy = row index in every file
name and header, so rate_complex_worker.best_in reads it).

Preset 'onset' (--preset onset; written 2026-12-26 after the d12 rows run):
traces the onset of the gain over rescaled Pauli in the quadrant Jx, Jy > Jz.
On rows Jy = 1.5, 2 it sits at Jx ~ 0.875-0.9, close to the mean-field FM
boundary Jx_c = Jz - (g/4)^2 / (Jy - Jz) (0.875, 0.9375).  Rows Jy = 1.125 ..
3 (MF Jx_c = 0.5 .. 0.969), Jx 0.4 .. 1.15 step 0.025, d8 only (d12 = d8 at
the onset in the rows run); extra starts: the d8 frames of the rows run
(--prev_rows) on the two nearest rows within +-prev_dx, and in refine the
frames of the same Jx +-1 on the rows next to it (--cross_rows).
d12 on a few rows (--d12_rows, --d12_jx; onset preset: Jy = 1.25, 1.5, 2.5,
Jx 0.65 .. 1.05, 51 points) for filter test 1: stage seed12 (d12 seed from the
point's d8 frame split / augmented, coarse, earlier-rows d12 frames, library)
and refine rounds with --d_ext 12 run over these points only.
Output: <out_root>/rows_<model>_onset/.

Usage:
    python scripts/xyz_rows_worker.py --stage seed --task_id 0 --n_chunks 93
    python scripts/xyz_rows_worker.py --stage refine --d_ext 12 --round 1 --task_id 0 --n_chunks 93
    python scripts/xyz_rows_worker.py --dry_run
    python scripts/xyz_rows_worker.py --smoke --out_root results_rate_xyz/_smoke_rows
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
from trotter_lindbladian_scan import MODEL_XYZ_G, MODEL_XYZ_JZ                         # noqa: E402
from framability_rate import RATE_VERSION                                  # noqa: E402
from framability_rate_global import RATE_GLOBAL_VERSION, frame_rate_value  # noqa: E402
import rate_complex_worker as rcw                                          # noqa: E402
import rydberg_rate_worker as rw                                           # noqa: E402
import rydberg_heavy12_worker as hw                                        # noqa: E402

#   1.0 : first version (seed + refine on fine Jx rows of xyz_g1)
#   1.1 : presets (onset), --tag, --prev_rows starts, --cross_rows; smoke and
#         refine follow --d_exts (rows-run behaviour unchanged)
#   1.2 : d12 subset (--d12_rows, --d12_jx, stage seed12) for the onset preset
PIPELINE_VERSION = '1.2'
D_EXTS = (8, 12)
TOL = rcw.TOL
RATE_TOL = rcw.RATE_TOL
# pi/2 rotation about z on the Pauli basis (I, X, Y, Z): X -> Y, Y -> -X.  A
# frame S of the model at (Jx, Jy) becomes ROT @ S at (Jy, Jx).
ROT = np.array([[1, 0, 0, 0],
                [0, 0, -1, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1]], dtype=float)


# ---------------------------------------------------------------------------
#  Grid
# ---------------------------------------------------------------------------
def fine_grid(args):
    n = int(round((args.jx_max - args.jx_min) / args.jx_step)) + 1
    jxs = np.round(args.jx_min + args.jx_step * np.arange(n), 9)
    return jxs, np.round(np.asarray(args.rows_jy, float), 9)


def point_list(args) -> list:
    """(ix, ir) row by row; task t takes points t, t + n_chunks, ..."""
    jxs, jys = fine_grid(args)
    return [(i, r) for r in range(len(jys)) for i in range(len(jxs))]


def point_list_d12(args) -> list:
    """(ix, ir) of the d12 subset: rows in --d12_rows, Jx in --d12_jx."""
    if not args.d12_rows:
        return []
    jxs, jys = fine_grid(args)
    rows = [r for r, y in enumerate(jys) if any(abs(y - z) < 1e-9 for z in args.d12_rows)]
    lo, hi = args.d12_jx
    return [(i, r) for r in rows for i in range(len(jxs)) if lo - 1e-9 <= jxs[i] <= hi + 1e-9]


def uses_d12_subset(args) -> bool:
    return bool(args.d12_rows) and (args.stage == 'seed12'
                                    or (args.stage == 'refine' and args.d_ext == 12))


def folder(args) -> Path:
    return Path(args.out_root) / f'rows_{args.model}{args.tag}'


def prev_folder(args):
    if not args.prev_rows:
        return None
    if args.prev_rows == 'auto':
        return Path(args.out_root) / f'rows_{args.model}'
    return Path(args.prev_rows)


def coarse_folder(args) -> Path:
    return rw.model_dir(args.coarse_root, args.model, args.stride)


def header(i: int, r: int, args) -> dict:
    jxs, jys = fine_grid(args)
    x, y = float(jxs[i]), float(jys[r])
    return {'model': f'{args.model}_rows', 'ix': i, 'iy': r, 'p1': x, 'p2': y,
            'jx': x, 'jy': y, 'g': MODEL_XYZ_G[args.model], 'jx_step': args.jx_step}


def generator_at(model: str, jx: float, jy: float) -> np.ndarray:
    return rcw.generator(model, jx, jy)


def generator(i: int, r: int, args) -> np.ndarray:
    jxs, jys = fine_grid(args)
    return generator_at(args.model, float(jxs[i]), float(jys[r]))


def save(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + '.tmp.npz')
    np.savez(tmp, rate_version=RATE_VERSION, rate_global_version=RATE_GLOBAL_VERSION,
             rows_pipeline_version=PIPELINE_VERSION, **kw)
    os.replace(tmp, path)                      # never leave a half-written file


# ---------------------------------------------------------------------------
#  Starts
# ---------------------------------------------------------------------------
def _bracket(p: np.ndarray, v: float) -> list:
    """Coarse indices next to the value v (one if v is on the grid)."""
    j = int(np.searchsorted(p, v - 1e-9))
    out = {j} if j < len(p) and abs(p[j] - v) < 1e-9 else {j - 1, j}
    return sorted(k for k in out if 0 <= k < len(p))


def coarse_seeds(i: int, r: int, m: int, args) -> list:
    """Stored coarse frames (d8, d4) bracketing (Jx, Jy), from the own coarse
    row(s) and their neighbours, and the same around the mirror point (Jy, Jx)
    mapped by ROT.  Larger frames than m are skipped (d12 starts come from the
    point's own d8 frame)."""
    jxs, jys = fine_grid(args)
    p1, p2 = rw.grid(args.model, args.stride)
    cf = coarse_folder(args)
    out = []
    for (x, y), mirror in (((jxs[i], jys[r]), False), ((jys[r], jxs[i]), True)):
        cols = _bracket(p1, x)
        rows = sorted({k for j in _bracket(p2, y) for k in (j - 1, j, j + 1)
                       if 0 <= k < len(p2)})
        for jx in cols:
            for jy in rows:
                for k in (8, 4):
                    if k > m:
                        continue
                    S = rcw.best_in(cf, jx, jy, k)[1]
                    if S is not None:
                        S = np.asarray(S)
                        out.append((f'coarse{" mirror" if mirror else ""} ({jx},{jy}) d{k}',
                                    ROT @ S if mirror else S))
    return out


_PREV_INDEX: dict = {}


def prev_index(fold: Path) -> dict:
    """(ix, iy) -> (Jx, Jy) of the points of an earlier rows run (headers of
    its d8 seed files), cached."""
    key = str(fold)
    if key not in _PREV_INDEX:
        idx = {}
        for f in sorted(fold.glob('pt_*_seed_d8.npz')) if fold.is_dir() else []:
            if '.tmp' in f.name:
                continue
            try:
                d = np.load(f, allow_pickle=True)
                idx[(int(d['ix']), int(d['iy']))] = (float(d['jx']), float(d['jy']))
            except Exception:                               # noqa: BLE001
                continue
        _PREV_INDEX[key] = idx
    return _PREV_INDEX[key]


def prev_seeds(i: int, r: int, m: int, args) -> list:
    """Best frames (d_ext <= m) of an earlier rows run on its two rows nearest
    in Jy, within +-prev_dx in Jx (read only)."""
    fold = prev_folder(args)
    if fold is None:
        return []
    idx = prev_index(fold)
    if not idx:
        return []
    jxs, jys = fine_grid(args)
    x, y = float(jxs[i]), float(jys[r])
    near = sorted({v[1] for v in idx.values()}, key=lambda v: abs(v - y))[:2]
    out = []
    for (a, b), (px, py) in sorted(idx.items()):
        if py in near and abs(px - x) <= args.prev_dx + 1e-9:
            for k in (12, 8):
                if k <= m:
                    S = rcw.best_in(fold, a, b, k)[1]
                    if S is not None:
                        out.append((f'prev rows (Jx {px:g}, Jy {py:g}) d{k}', np.asarray(S)))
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
def stage_seed(i: int, r: int, args, d_exts=None) -> None:
    fold = folder(args)
    A = generator(i, r, args)
    hdr = header(i, r, args)
    for m in (d_exts or args.d_exts):
        out_f = fold / f'pt_{i:03d}_{r:03d}_seed_d{m}.npz'
        if out_f.exists() and not args.force:
            continue
        t0 = time.perf_counter()
        t_end = time.time() + getattr(args, f'max_seconds{m}')
        rng = np.random.default_rng([args.seed, i, r, m])
        seeds = coarse_seeds(i, r, m, args) + prev_seeds(i, r, m, args)
        for k in [k for k in D_EXTS if k < m]:
            S_k = rcw.best_in(fold, i, r, k)[1]
            if S_k is not None:
                seeds += hw.split_seeds(None, S_k, args.split_eps, args.split_draws, rng)
                seeds += [(lab, S) for lab, S in hw.augment_seeds(S_k, None)
                          if S.shape[1] == m]
        seeds += rcw.library_seeds(A, m, True)
        v, S, lab, n_c = run_search(A, m, seeds, args, rng, t_end)
        mu = rcw.certify(S, A) if S is not None else np.inf
        mu = max(mu, v) if np.isfinite(mu) else mu
        save(out_f, **hdr, **{f'rate_{m}': mu, f'S_{m}': S, f'label_{m}': f'seed: {lab}',
                              f'imag_{m}': rcw.imag_fraction(S) if S is not None else np.nan,
                              'n_candidates': n_c, 't': time.perf_counter() - t0})
        print(f'  saved {out_f.name} (Jx {hdr["jx"]:g}, Jy {hdr["jy"]:g}): '
              f'd{m}={mu:.5f} [{lab}] ({n_c} starts, {time.perf_counter() - t0:.0f}s)', flush=True)


def neighbours(i: int, r: int, args) -> list:
    jxs, jys = fine_grid(args)
    out = [(i + d, r) for d in range(-args.row_radius, args.row_radius + 1)
           if d and 0 <= i + d < len(jxs)]
    if args.cross_rows:
        out += [(i + d, r + e) for e in (-1, 1) for d in (-1, 0, 1)
                if 0 <= r + e < len(jys) and 0 <= i + d < len(jxs)]
    return out


def stage_refine(i: int, r: int, args) -> None:
    m, rd = args.d_ext, args.round
    fold = folder(args)
    out_f = fold / f'pt_{i:03d}_{r:03d}_ref_d{m}_r{rd:02d}.npz'
    if out_f.exists() and not args.force:
        return
    own_v, own_S, own_lab = rcw.best_in(fold, i, r, m)
    if own_v <= RATE_TOL:
        return
    t0 = time.perf_counter()
    t_end = time.time() + getattr(args, f'max_seconds_ref{m}')
    A = generator(i, r, args)
    rng = np.random.default_rng([args.seed, i, r, m, rd, 7])
    seeds = [(own_lab, own_S)] if own_S is not None else []
    for a, b in neighbours(i, r, args):
        S = rcw.best_in(fold, a, b, m)[1]
        if S is not None:
            seeds.append((f'nb ({a},{b})', S))
    for k in D_EXTS:
        if k < m:
            S_k = rcw.best_in(fold, i, r, k)[1]
            if S_k is not None:
                seeds += hw.split_seeds(None, S_k, args.split_eps[:2], 1, rng)
    v, S, lab, _ = run_search(A, m, seeds, args, rng, t_end)
    if S is None or v >= own_v - args.min_gain:
        return
    mu = rcw.certify(S, A)
    if not np.isfinite(mu) or max(mu, v) >= own_v - args.min_gain:
        return
    mu = max(mu, v)
    save(out_f, **header(i, r, args),
         **{f'rate_{m}': mu, f'rate_{m}_prev': own_v, f'S_{m}': S, f'label_{m}': lab,
            f'imag_{m}': rcw.imag_fraction(S), 'round': rd, 't': time.perf_counter() - t0})
    print(f'  saved {out_f.name}: d{m} {own_v:.5f} -> {mu:.5f} [{lab}] '
          f'({time.perf_counter() - t0:.0f}s)', flush=True)


def stage_seed12(i: int, r: int, args) -> None:
    stage_seed(i, r, args, d_exts=[12])


STAGES = {'seed': stage_seed, 'seed12': stage_seed12, 'refine': stage_refine}


# ---------------------------------------------------------------------------
#  Smoke test
# ---------------------------------------------------------------------------
def mirror_check(S, jx: float, jy: float, model: str) -> tuple[float, float]:
    a = frame_rate_value(S, generator_at(model, jx, jy))
    b = frame_rate_value(ROT @ S, generator_at(model, jy, jx))
    return a, b


def smoke(args) -> None:
    """Two neighbouring points of the first row with budgets of seconds:
    seed at d8 and d12, one refine round at each; reads the real coarse
    folder, writes only under --out_root.  Also checks the mirror map ROT."""
    cf = coarse_folder(args)
    if not any(cf.glob('pt_*.npz')):
        raise RuntimeError(f'smoke: no coarse frames in {cf}')
    if not coarse_seeds(0, 0, 8, args):
        raise RuntimeError('smoke: no coarse starts found for point (0, 0)')
    if prev_folder(args) is not None:
        i_mid = int(np.argmin(np.abs(fine_grid(args)[0] - MODEL_XYZ_JZ)))
        n_prev = len(prev_seeds(i_mid, 0, 8, args))
        print(f'smoke: {n_prev} start(s) from the earlier rows run {prev_folder(args)}', flush=True)
        if not n_prev:
            raise RuntimeError(f'smoke: no starts from {prev_folder(args)}')
    args.force = True
    args.split_draws, args.n_polish, args.polish_iters, args.hops = 1, 1, 2, 1
    args.max_seconds8 = args.max_seconds12 = 600.0
    args.max_seconds_ref8 = args.max_seconds_ref12 = 300.0
    for i in (0, 1):
        stage_seed(i, 0, args)
    for m in args.d_exts:
        args.d_ext, args.round = m, 1
        for i in (0, 1):
            stage_refine(i, 0, args)
    for i in (0, 1):
        for m in args.d_exts:
            v = rcw.best_in(folder(args), i, 0, m)[0]
            if not np.isfinite(v):
                raise RuntimeError(f'smoke: no finite d{m} rate at point {i}')
            print(f'smoke: point {i} d{m} = {v:.5f}', flush=True)
    d12 = point_list_d12(args)
    if d12:                                   # the d12 subset: one point, seed12 + one d12 round
        i12, r12 = d12[0]
        stage_seed(i12, r12, args)            # its d8 frame first (split / augment start)
        stage_seed12(i12, r12, args)
        args.d_ext, args.round = 12, 1
        stage_refine(i12, r12, args)
        v = rcw.best_in(folder(args), i12, r12, 12)[0]
        if not np.isfinite(v):
            raise RuntimeError(f'smoke: no finite d12 rate at d12 point ({i12},{r12})')
        print(f'smoke: d12 subset point ({i12},{r12}) d12 = {v:.5f} '
              f'({len(d12)} d12 points in all)', flush=True)
    jxs, jys = fine_grid(args)
    S = rcw.best_in(folder(args), 0, 0, max(args.d_exts))[1]
    a, b = mirror_check(np.asarray(S), float(jxs[0]), float(jys[0]), args.model)
    print(f'smoke: mirror check {a:.6f} vs {b:.6f}', flush=True)
    if abs(a - b) > 1e-6 * max(1.0, abs(a)):
        raise RuntimeError('smoke: the mirror map ROT changed the rate')
    print('smoke: OK', flush=True)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
PRESETS = {
    'rows': {},
    'onset': dict(rows_jy=[1.125, 1.25, 1.375, 1.5, 1.75, 2.0, 2.5, 3.0],
                  jx_min=0.4, jx_max=1.15, jx_step=0.025, d_exts=[8], tag='_onset',
                  prev_rows='auto', cross_rows=True, max_seconds8=1800.0,
                  max_seconds_ref8=1500.0, row_radius=8,
                  d12_rows=[1.25, 1.5, 2.5], d12_jx=[0.65, 1.05],
                  max_seconds12=7200.0, max_seconds_ref12=6000.0),
}


def parse(p: argparse.ArgumentParser, argv=None):
    """Parse with the defaults of --preset (explicit flags still win)."""
    pre, _ = p.parse_known_args(argv)
    p.set_defaults(**PRESETS[pre.preset])
    return p.parse_args(argv)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--preset', choices=sorted(PRESETS), default='rows',
                   help='grid and starts: rows (the d12 rows check) or onset')
    p.add_argument('--stage', choices=sorted(STAGES), default='seed')
    p.add_argument('--tag', default='', help='suffix of the output folder rows_<model><tag>')
    p.add_argument('--prev_rows', default='',
                   help="earlier rows folder whose frames are starts ('auto': <out_root>/rows_<model>)")
    p.add_argument('--prev_dx', type=float, default=0.05)
    p.add_argument('--d12_rows', type=float, nargs='*', default=[],
                   help='rows (Jy) of the d12 subset (stage seed12, refine --d_ext 12)')
    p.add_argument('--d12_jx', type=float, nargs=2, default=[0.65, 1.05])
    p.add_argument('--cross_rows', action='store_true',
                   help='refine: also the frames at Jx, Jx +- 1 step on the rows next to it')
    p.add_argument('--model', default='xyz_g1', choices=sorted(MODEL_XYZ_G))
    p.add_argument('--rows_jy', type=float, nargs='+', default=[0.5, 1.5, 2.0])
    p.add_argument('--jx_min', type=float, default=0.5)
    p.add_argument('--jx_max', type=float, default=2.0)
    p.add_argument('--jx_step', type=float, default=0.05)
    p.add_argument('--d_exts', type=int, nargs='+', default=list(D_EXTS))
    p.add_argument('--out_root', default='results_rate_xyz')
    p.add_argument('--coarse_root', default='results_rate_xyz')
    p.add_argument('--stride', type=int, default=2, help='stride of the coarse map')
    p.add_argument('--task_id', type=int, default=0)
    p.add_argument('--n_chunks', type=int, default=1)
    p.add_argument('--point', default=None, help='ix:ir (Jx index, row index)')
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
    p.add_argument('--max_seconds8', type=float, default=1800.0)
    p.add_argument('--max_seconds12', type=float, default=7200.0)
    p.add_argument('--d_ext', type=int, choices=D_EXTS, default=12)
    p.add_argument('--round', type=int, default=1)
    p.add_argument('--max_seconds_ref8', type=float, default=1800.0)
    p.add_argument('--max_seconds_ref12', type=float, default=6000.0)
    p.add_argument('--min_gain', type=float, default=1e-6)
    p.add_argument('--row_radius', type=int, default=6,
                   help='refine: neighbours +-1 .. +-row_radius along the row')
    return p


def main() -> None:
    args = parse(build_parser())
    if args.d_ext not in args.d_exts and args.stage == 'refine' and not uses_d12_subset(args):
        sys.exit(f'--d_ext {args.d_ext} is not in --d_exts {args.d_exts}')
    if args.smoke:
        smoke(args)
        return
    pts = point_list_d12(args) if uses_d12_subset(args) else point_list(args)
    n = max(args.n_chunks, 1)
    if args.dry_run:
        jxs, jys = fine_grid(args)
        sizes = [len(pts[t::n]) for t in range(n)]
        print(f'[dry run] {args.model}: {len(pts)} points ({len(jys)} rows x {len(jxs)} Jx values, '
              f'Jx {jxs[0]:g} .. {jxs[-1]:g} step {args.jx_step:g}; rows Jy '
              f'{", ".join(f"{y:g}" for y in jys)}) over {n} tasks '
              f'({min(sizes)} to {max(sizes)} per task)')
        print(f'  coarse frames from {coarse_folder(args)}; earlier rows {prev_folder(args)}; '
              f'output {folder(args)}; d_ext {args.d_exts}')
        d12 = point_list_d12(args)
        if d12:
            print(f'  d12 subset: {len(d12)} points (rows Jy {args.d12_rows}, Jx {args.d12_jx[0]:g} .. '
                  f'{args.d12_jx[1]:g}); first {d12[0]}, last {d12[-1]}')
        for t in list(range(min(n, 3))) + ([n - 1] if n > 3 else []):
            print(f'  task {t}: ' + ', '.join(f'(Jx {jxs[i]:g}, Jy {jys[r]:g})'
                                             for i, r in pts[t::n]))
        i, r = min(11, len(jxs) - 1), min(1, len(jys) - 1)
        print(f'  d8 starts from earlier rows: '
              + (', '.join(lab for lab, _ in prev_seeds(i, r, 8, args)) or 'none'))
        print(f'  refine neighbours of ({i},{r}): {neighbours(i, r, args)}')
        print(f'  d8 starts of (Jx {jxs[i]:g}, Jy {jys[r]:g}) from the coarse map: '
              + (', '.join(lab for lab, _ in coarse_seeds(i, r, 8, args)) or 'none (no coarse files here)'))
        return
    run = STAGES[args.stage]
    if args.point:
        i, r = (int(x) for x in args.point.split(':'))
        run(i, r, args)
        return
    if not (0 <= args.task_id < n):
        sys.exit(f'task_id must be in [0, {n})')
    mine = pts[args.task_id::n]
    print(f'[xyz rows {args.stage}'
          + (f' d{args.d_ext} r{args.round}' if args.stage == 'refine' else '')
          + f'] chunk {args.task_id}/{n}: {len(mine)} of {len(pts)} points', flush=True)
    for i, r in mine:
        try:
            run(i, r, args)
        except Exception as e:                              # noqa: BLE001
            print(f'  ERROR point ({i},{r}): {type(e).__name__}: {e}', flush=True)


if __name__ == '__main__':
    main()

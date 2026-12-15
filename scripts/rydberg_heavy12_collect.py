"""
Collect of scripts/rydberg_heavy12_worker.py: per cut point, the d12 rate
before the heavy search, what each strategy found, the final best d12 (all
files, incl. later refine rounds) and the best d8; then per cut how many
points have d12 clearly below d8 before and after.

Driver query:
    --count   "<items done> <items>"

Usage:
    python scripts/rydberg_heavy12_collect.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rate_complex_worker as rcw                                          # noqa: E402
import rydberg_rate_worker as rw                                           # noqa: E402
import rydberg_cuts_worker as cw                                           # noqa: E402
from rydberg_heavy12_worker import STRATEGIES, item_list, out_file         # noqa: E402

GAIN = 1e-3


def load(path: Path) -> dict:
    try:
        d = np.load(path, allow_pickle=True)
        return {k: d[k] for k in d.files}
    except Exception:                                       # noqa: BLE001
        return {}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--out_root', default='results_rate_rydberg')
    p.add_argument('--cuts', nargs='+', default=list(cw.DEFAULT_CUTS))
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--count', action='store_true')
    args = p.parse_args()
    items = item_list(args.cuts, args.stride)
    if args.count:
        print(sum(out_file(args, m, ix, iy, s).exists() for m, ix, iy, s in items), len(items))
        return

    rows = []
    for spec, (model, axis, idx) in zip(args.cuts, cw.cut_lines(args.cuts, args.stride)):
        p1, p2 = rw.grid(model, args.stride)
        folder = rw.model_dir(args.out_root, model, args.stride)
        print(f'\n=== {spec}')
        print(f'{"x":>6} {"d8":>8} {"d12 pre":>8} ' + ' '.join(f'{s:>8}' for s in STRATEGIES)
              + f' {"d12 now":>8} {"now/d8":>7}  winner')
        n_pre = n_now = 0
        for ix, iy in rw.line_points(model, axis, idx, args.stride):
            x = p2[iy] if axis == 'y' else p1[ix]
            v8 = rcw.best_in(folder, ix, iy, 8)[0]
            v_now, _, lab = rcw.best_in(folder, ix, iy, 12)
            hv = {s: load(out_file(args, model, ix, iy, s)) for s in STRATEGIES}
            pre = [float(h['rate_12_prev']) for h in hv.values() if 'rate_12_prev' in h]
            pre = min(pre) if pre else np.nan
            got = {s: float(h['rate_12']) if 'rate_12' in h else np.nan for s, h in hv.items()}
            n_pre += bool(pre < v8 - GAIN)
            n_now += bool(v_now < v8 - GAIN)
            rows.append((model, ix, iy, v8, pre, v_now))
            print(f'{x:6.2f} {v8:8.4f} {pre:8.4f} ' + ' '.join(f'{got[s]:8.4f}' for s in STRATEGIES)
                  + f' {v_now:8.4f} {v_now / v8 if v8 > 0 else np.nan:7.3f}  {lab[:60]}')
        print(f'  points with d12 < d8 - {GAIN:g}: before {n_pre}, now {n_now}')
    r = np.array([[v8, pre, now] for *_, v8, pre, now in rows], float)
    ok = np.isfinite(r).all(axis=1)
    if ok.any():
        drop = r[ok, 1] - r[ok, 2]
        print(f'\nheavy search lowered d12 at {int((drop > GAIN).sum())} of {int(ok.sum())} points; '
              f'mean drop {drop.mean():.4f}, max {drop.max():.4f}')


if __name__ == '__main__':
    main()

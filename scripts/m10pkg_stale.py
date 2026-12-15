"""
List (and with --delete remove) the result files of the model10 package test
(scripts/m10pkg_config.py) that the current package refuses: stage-1 files
task_<series>_<point>.json whose fingerprint differs from the current task's
(e.g. Heisenberg points written before the axis + half-polygon seeds,
framability_rate.HEISENBERG_SEARCH), and every cross_*.json / refine*.json
file of a scan that has a stale stage-1 file (their fingerprints build on
the stage-1 ones).  Pauli, weighted-Pauli, stabilizer, product and
Schroedinger points keep their fingerprints and are kept.

Usage (login node, repo root):
    python scripts/m10pkg_stale.py                 # count only
    python scripts/m10pkg_stale.py --delete        # remove them
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m10pkg_config as cfg                                              # noqa: E402
from framability_rate.sweep import _task_file                           # noqa: E402


def stale_files(scan):
    """(stale stage-1 files, dependent cross / refine files, kept count)."""
    od = cfg.out_dir(scan)
    if not od.is_dir():
        return [], [], 0
    stale, kept = [], 0
    for t in cfg.scan_tasks(scan):
        f = _task_file(od, t)
        if not f.exists():
            continue
        if json.loads(f.read_text()).get('fingerprint') != t['fingerprint']:
            stale.append(f)
        else:
            kept += 1
    dep = sorted(od.glob('cross_*.json')) + sorted(od.glob('refine*.json')) \
        if stale else []
    return stale, dep, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--delete', action='store_true', help='remove the files listed')
    args = ap.parse_args()
    for scan in cfg.SCANS:
        stale, dep, kept = stale_files(scan)
        series = sorted({f.name.split('_')[1] for f in stale})
        print(f'{scan:6s}: {len(stale)} stale stage-1 files (series {", ".join(series) or "-"}), '
              f'{len(dep)} cross/refine files, {kept} stage-1 files kept', flush=True)
        if args.delete:
            for f in stale + dep:
                f.unlink()
    if not args.delete:
        print('nothing deleted (pass --delete)')


if __name__ == '__main__':
    main()

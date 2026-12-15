"""
Split the framability-rate test suite (./framability-rate/tests) over at most
N_TASKS Slurm array tasks (stage 0 of the cluster test run, runs on the login
node in seconds: it only collects).

Units.  Tests that use the same module-scoped fixture of a test module (e.g.
the `runs` sweep of test_cross_seed.py) form one unit, so the fixture is built
once; every other test is its own unit.

Balance.  Longest-processing-time first on the unit cost: the sum of the
per-test durations measured by the last run (results_pkgtest/durations.json,
written by pkgtest_collect.py), DEFAULT_COST seconds for a test without a
measurement.

Output: results_pkgtest/manifest.json
    {"id": hash of the task lists, "n_tasks": n, "commit": package commit,
     "tasks": [[nodeid, ...], ...]}
A new manifest invalidates the per-task result files of the previous one
(pkgtest_worker.py ignores lines with another manifest id), so after a code
change rerun this script; to resume an interrupted run, do NOT rerun it.

    python scripts/pkgtest_split.py [--n_tasks 200] [-k EXPR] [-m EXPR]
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / 'framability-rate'
OUT = ROOT / 'results_pkgtest'
DEFAULT_COST = 120.0          # seconds, a test without a measured duration


class _Collector:
    """pytest plugin: node ids and module-fixture group keys of all items."""

    def __init__(self):
        self.items = []

    def pytest_collection_finish(self, session):
        for item in session.items:
            fi = getattr(item, '_fixtureinfo', None)
            shared = []
            if fi is not None:
                for name in item.fixturenames:
                    defs = fi.name2fixturedefs.get(name)
                    if not defs:
                        continue
                    d = defs[-1]
                    if str(d.scope) in ('module', 'package', 'session') \
                            and str(d.baseid).startswith('tests'):
                        shared.append(name)
            module = item.nodeid.split('::')[0]
            key = f'{module}::{",".join(sorted(shared))}' if shared else item.nodeid
            self.items.append((item.nodeid, key))


def collect(extra):
    col = _Collector()
    cwd = os.getcwd()
    os.chdir(PKG)
    try:
        code = pytest.main(['--collect-only', '-q', '-p', 'no:cacheprovider', *extra],
                           plugins=[col])
    finally:
        os.chdir(cwd)
    if code not in (0, 5) or not col.items:
        sys.exit(f'[pkgtest split] collection failed (pytest exit code {code})')
    return col.items


def package_commit():
    try:
        return subprocess.run(['git', '-C', str(PKG), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return 'unknown'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n_tasks', type=int, default=200)
    ap.add_argument('-k', default=None, help='pytest -k expression')
    ap.add_argument('-m', default=None, help='pytest -m expression')
    a = ap.parse_args()
    extra = (['-k', a.k] if a.k else []) + (['-m', a.m] if a.m else [])

    items = collect(extra)
    dur_file = OUT / 'durations.json'
    durations = json.loads(dur_file.read_text()) if dur_file.exists() else {}

    units = {}
    for nodeid, key in items:
        units.setdefault(key, []).append(nodeid)
    costs = {k: sum(durations.get(n, DEFAULT_COST) for n in v) for k, v in units.items()}
    n_tasks = max(1, min(a.n_tasks, len(units)))
    tasks, load = [[] for _ in range(n_tasks)], [0.0] * n_tasks
    for key in sorted(units, key=lambda k: (-costs[k], k)):
        i = min(range(n_tasks), key=lambda j: (load[j], j))
        tasks[i].extend(units[key])
        load[i] += costs[key]

    body = json.dumps(tasks, sort_keys=True).encode()
    manifest = {'id': hashlib.sha1(body).hexdigest()[:12], 'n_tasks': n_tasks,
                'commit': package_commit(), 'filters': extra, 'tasks': tasks,
                'est_seconds': load}
    OUT.mkdir(exist_ok=True)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    known = sum(n in durations for n, _ in items)
    print(f'[pkgtest split] {len(items)} tests in {len(units)} units -> {n_tasks} tasks '
          f'(manifest {manifest["id"]}, package {manifest["commit"][:10]}); '
          f'{known} durations known; longest task est. {max(load) / 3600:.1f} h')
    print(n_tasks)            # last line: the array size, read by submit_pkgtest.sh


if __name__ == '__main__':
    main()

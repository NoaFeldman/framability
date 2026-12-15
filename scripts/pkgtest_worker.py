"""
One array task of the cluster test run (stage 1): runs the tests the manifest
(results_pkgtest/manifest.json, from pkgtest_split.py) gives this task, in
./framability-rate, and appends one JSON line per finished test to
results_pkgtest/task_<id>.jsonl:
    {"manifest", "nodeid", "outcome" (passed/failed/error/skipped/xfailed/
     xpassed), "duration" (s, setup + call + teardown), "longrepr" (failures)}
Lines are flushed as tests finish, so a task killed by the time limit keeps
its finished tests; a resubmitted task skips every test that already has a
line for the current manifest (--rerun runs them again).

    python scripts/pkgtest_worker.py --task_id 0
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / 'framability-rate'
OUT = ROOT / 'results_pkgtest'
LONGREPR_MAX = 6000           # characters of a failure report kept


class _Recorder:
    """pytest plugin: one JSON line per test, written after its teardown."""

    def __init__(self, path, manifest_id):
        self.path, self.mid = path, manifest_id
        self.state = {}

    def pytest_runtest_logreport(self, report):
        s = self.state.setdefault(report.nodeid, {'duration': 0.0, 'outcome': None,
                                                  'longrepr': None})
        s['duration'] += float(getattr(report, 'duration', 0.0) or 0.0)
        xfail = hasattr(report, 'wasxfail')
        if report.when == 'call':
            if xfail:
                s['outcome'] = 'xfailed' if report.skipped else 'xpassed'
            else:
                s['outcome'] = report.outcome
        elif report.failed:                                   # setup / teardown error
            s['outcome'] = 'error'
        elif report.when == 'setup' and report.skipped:
            s['outcome'] = 'xfailed' if xfail else 'skipped'
        if report.failed and s['longrepr'] is None:
            s['longrepr'] = str(report.longrepr)[-LONGREPR_MAX:]
        if report.when == 'teardown':
            line = {'manifest': self.mid, 'nodeid': report.nodeid,
                    'outcome': s['outcome'] or 'error', 'duration': round(s['duration'], 3),
                    'longrepr': s['longrepr']}
            with open(self.path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(line) + '\n')
                f.flush()
                os.fsync(f.fileno())
            del self.state[report.nodeid]


def done_nodeids(path, manifest_id):
    done = set()
    if path.exists():
        for raw in path.read_text(encoding='utf-8').splitlines():
            try:
                line = json.loads(raw)
            except json.JSONDecodeError:                      # line cut by a kill
                continue
            if line.get('manifest') == manifest_id:
                done.add(line['nodeid'])
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task_id', type=int, required=True)
    ap.add_argument('--rerun', action='store_true', help='rerun finished tests too')
    a = ap.parse_args()

    manifest = json.loads((OUT / 'manifest.json').read_text())
    if a.task_id >= manifest['n_tasks']:
        print(f'[pkgtest worker {a.task_id}] no tests (manifest has '
              f'{manifest["n_tasks"]} tasks)')
        return
    path = OUT / f'task_{a.task_id:03d}.jsonl'
    todo = manifest['tasks'][a.task_id]
    if not a.rerun:
        done = done_nodeids(path, manifest['id'])
        todo = [n for n in todo if n not in done]
    print(f'[pkgtest worker {a.task_id}] manifest {manifest["id"]}: '
          f'{len(todo)} of {len(manifest["tasks"][a.task_id])} tests to run', flush=True)
    if not todo:
        return
    os.chdir(PKG)
    code = pytest.main(['-q', '-rfE', '-p', 'no:cacheprovider', '--durations=0', *todo],
                       plugins=[_Recorder(path, manifest['id'])])
    print(f'[pkgtest worker {a.task_id}] pytest exit code {int(code)}', flush=True)
    # test failures are reported by the collect job; only a crash of pytest
    # itself fails the array task
    sys.exit(0 if int(code) in (0, 1, 5) else int(code))


if __name__ == '__main__':
    main()

"""
Collect the cluster test run (stage 2): reads results_pkgtest/manifest.json
and every results_pkgtest/task_<id>.jsonl (lines of the current manifest
only) and writes

    results_pkgtest/summary.txt   counts, failed / error tests with their
                                  reports, tests without a result (task killed
                                  or crashed: see logs/pkgtest_<job>_<task>.*),
                                  the 20 slowest tests
    results_pkgtest/summary.json  {nodeid: {outcome, duration, task}}
    results_pkgtest/durations.json  measured durations, merged into the old
                                  file; pkgtest_split.py balances on them

Exit code 0 always (the summary is the result).

    python scripts/pkgtest_collect.py
"""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results_pkgtest'


def main():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    mid = manifest['id']
    owner = {n: i for i, t in enumerate(manifest['tasks']) for n in t}
    res = {}
    for i in range(manifest['n_tasks']):
        path = OUT / f'task_{i:03d}.jsonl'
        if not path.exists():
            continue
        for raw in path.read_text(encoding='utf-8').splitlines():
            try:
                line = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if line.get('manifest') == mid and line['nodeid'] in owner:
                res[line['nodeid']] = dict(line, task=i)       # the last line wins

    missing = [n for n in owner if n not in res]
    counts = Counter(r['outcome'] for r in res.values())
    bad = [r for r in res.values() if r['outcome'] in ('failed', 'error', 'xpassed')]
    total = sum(r['duration'] for r in res.values())
    per_task = Counter()
    for r in res.values():
        per_task[r['task']] += r['duration']

    lines = [f'framability-rate test suite on the cluster: manifest {mid}, '
             f'package commit {manifest["commit"]}',
             f'filters: {" ".join(manifest["filters"]) or "(none)"}',
             f'{len(owner)} tests in {manifest["n_tasks"]} tasks; '
             + ', '.join(f'{v} {k}' for k, v in sorted(counts.items()))
             + f', {len(missing)} without result',
             f'test time {total / 3600:.1f} h in all, longest task '
             f'{max(per_task.values(), default=0) / 3600:.2f} h', '']
    if bad:
        lines.append(f'=== {len(bad)} failed / error / xpassed ===')
        for r in sorted(bad, key=lambda r: r['nodeid']):
            lines += [f'--- {r["outcome"].upper()} {r["nodeid"]} (task {r["task"]}, '
                      f'{r["duration"]:.0f} s)', (r.get('longrepr') or '').rstrip(), '']
    if missing:
        lines.append(f'=== {len(missing)} without result (killed or crashed task) ===')
        for n in sorted(missing, key=lambda n: (owner[n], n)):
            lines.append(f'task {owner[n]:3d}  {n}')
        lines.append('')
    lines.append('=== 20 slowest ===')
    for r in sorted(res.values(), key=lambda r: -r['duration'])[:20]:
        lines.append(f'{r["duration"]:9.0f} s  {r["outcome"]:8s} {r["nodeid"]}')
    (OUT / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (OUT / 'summary.json').write_text(json.dumps(
        {n: {'outcome': r['outcome'], 'duration': r['duration'], 'task': r['task']}
         for n, r in sorted(res.items())}, indent=1))

    dur_file = OUT / 'durations.json'
    durations = json.loads(dur_file.read_text()) if dur_file.exists() else {}
    durations.update({n: r['duration'] for n, r in res.items()})
    dur_file.write_text(json.dumps(durations, indent=1, sort_keys=True))
    print('\n'.join(lines[:4]))
    print(f'[pkgtest collect] wrote {OUT / "summary.txt"}')


if __name__ == '__main__':
    main()

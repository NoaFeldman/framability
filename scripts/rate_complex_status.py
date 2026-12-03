"""
Read-only progress report of the complex-frame rate pipeline
(scripts/submit_rate_complex.sh).  Nothing is submitted, moved or written.

  1. queue     rc_* array jobs per state; why tasks are pending (Slurm's
               reason, explained); how long the running tasks have run
  2. driver    is the login-node driver alive; its last stage lines
  3. disk      points on disk per model: seed (d4/d8), d12, refine files and
               the last refine round per d_ext
  4. stage     the newest rc_* array job (from the queue, else from the logs):
               task states (sacct), time per point from the worker logs, and
               the time left of every running task (points left x mean time
               per point), compared with its wall-time limit

Usage (login node, repo root or anywhere):
    .venv/bin/python scripts/rate_complex_status.py
    .venv/bin/python scripts/rate_complex_status.py --models model4 model10
    # a run under another job-name prefix (submit_rate_complex.sh JP=...):
    .venv/bin/python scripts/rate_complex_status.py --jp rc3x --models model3x \\
        --log logs/submit_rate_complex_model3x.log
    # model14x (scripts/submit_model14x_rate.sh; job prefix m14x + r / c):
    .venv/bin/python scripts/rate_complex_status.py --jp m14xr --frames real \\
        --models model14x --driver submit_model14x_rate.sh --tag '[model14x' \\
        --log logs/submit_model14x_cut.log
"""
from __future__ import annotations

import argparse
import getpass
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_MODELS = ('model4', 'model10', 'model14', 'model15',
                  'dicke_dec_N100', 'dicke_dec_k025_N100')
JP = 'rc_'                       # job-name prefix + '_' (set from --jp in main)
BASE = re.compile(r'^pt_\d{3}_\d{3}\.npz$')
D12 = re.compile(r'^pt_\d{3}_\d{3}_d12\.npz$')
REF = re.compile(r'^pt_\d{3}_\d{3}_refine_d(\d+)_r(\d\d)\.npz$')
LOG = re.compile(r'^ratecplx_(rc_[a-z0-9]+)_(\d+)_(\d+)\.out$')     # rebuilt in main
HEAD = re.compile(r'chunk (\d+)/(\d+): (\d+) of (\d+) points')
SECS = re.compile(r'\((\d+)s\)\s*$')
POINT = re.compile(r'\[point (\d+)/(\d+)\].*: (\d+)s\s*$')

# per-point budget of each stage (worker defaults; checked inside the polishes),
# keyed by the job name without the prefix
BUDGET = {'seed': 'd4 (minutes) + d8 search <= 60 min + certification',
          'recert': 'one certification per frame stored with rate inf (seconds '
                    'to minutes); tasks with none end at once',
          'd12': 'd12 search <= 40 min + certification',
          'ref8': '<= 30 min (rate-0 points: seconds)',
          'ref12': '<= 30 min (rate-0 points: seconds)'}

REASONS = {
    'Priority': 'other jobs have higher priority (fair share: recent usage of you '
                'or your group lowers yours)',
    'Resources': 'next in line, waiting for free CPUs / memory',
    'QOSMaxJobsPerUserLimit': 'per-user cap on running jobs (QOS)',
    'QOSMaxSubmitJobPerUserLimit': 'per-user cap on queued jobs (QOS)',
    'QOSMaxCpuPerUserLimit': 'per-user CPU cap (QOS)',
    'AssocGrpCpuLimit': 'CPU cap of your account / group',
    'AssocMaxJobsLimit': 'running-job cap of your account',
    'JobArrayTaskLimit': 'array throttle (%N in --array)',
    'Dependency': 'waits for another job',
    'ReqNodeNotAvail': 'requested nodes down or reserved (maintenance?)',
    'PartitionTimeLimit': 'time limit above the partition maximum (never starts)',
    'BeginTime': 'start time in the future',
}


def sh(cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return ''


def hms(sec) -> str:
    if sec is None or sec != sec:
        return '?'
    sec = int(round(max(sec, 0)))
    d, r = divmod(sec, 86400)
    h, r = divmod(r, 3600)
    m = r // 60
    return f'{d}d{h:02d}h' if d else (f'{h}h{m:02d}m' if h else f'{m}m')


def slurm_seconds(s: str):
    """'D-HH:MM:SS', 'HH:MM:SS' or 'MM:SS' -> seconds (None if not a time)."""
    s = s.strip()
    try:
        days = 0
        if '-' in s:
            d, s = s.split('-', 1)
            days = int(d)
        parts = [int(float(p)) for p in s.split(':')]
    except ValueError:
        return None
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts[-3:]
    return days * 86400 + h * 3600 + m * 60 + sec


# ---------------------------------------------------------------------------
def queue(user: str) -> list:
    out = sh(['squeue', '-u', user, '-r', '-h', '-o', '%i|%j|%T|%r|%M|%l'])
    rows = []
    for line in out.splitlines():
        f = line.split('|')
        if len(f) != 6 or not f[1].startswith(JP):
            continue
        job, _, task = f[0].partition('_')
        rows.append(dict(job=job, task=task, name=f[1], state=f[2], reason=f[3],
                         elapsed=slurm_seconds(f[4]), limit=slurm_seconds(f[5])))
    print(f'== 1. queue ({time.strftime("%Y-%m-%d %H:%M")})')
    if not rows:
        print(f'  no {JP}* jobs queued')
        return rows
    seen = set()
    for job, name in sorted({(r['job'], r['name']) for r in rows}):
        sub = [r for r in rows if r['job'] == job]
        states = Counter(r['state'].lower() for r in sub)
        print(f'  {name} (job {job}): ' + ', '.join(f'{n} {s}' for s, n in states.most_common()))
        run = sorted(r['elapsed'] for r in sub
                     if r['state'] == 'RUNNING' and r['elapsed'] is not None)
        if run:
            lim = next(r['limit'] for r in sub if r['state'] == 'RUNNING')
            print(f'    running for {hms(run[0])} .. {hms(run[-1])} '
                  f'(median {hms(statistics.median(run))}; limit {hms(lim)})')
        pend = Counter(r['reason'] for r in sub if r['state'] == 'PENDING')
        if pend:
            print('    pending: ' + ', '.join(f'{n} x {why}' for why, n in pend.most_common()))
            seen.update(pend)
    for why in sorted(seen):
        key = why.split(',')[0].strip('()')
        if key in REASONS:
            print(f'    {key}: {REASONS[key]}')
    return rows


def driver(user: str, log: Path, script: str = 'submit_rate_complex.sh',
           tag: str = '[rate complex]') -> None:
    pids = sh(['pgrep', '-u', user, '-f', script]).split()
    print('\n== 2. driver')
    print(f'  {script}: '
          + (f'running (pid {", ".join(pids)})' if pids else 'NOT running'))
    if not log.exists():
        print(f'  {log}: not found')
        return
    lines = [ln.rstrip() for ln in log.read_text(errors='replace').splitlines()
             if ln.startswith(tag)]
    stamp = time.strftime('%Y-%m-%d %H:%M', time.localtime(log.stat().st_mtime))
    print(f'  {log} (last written {stamp}):')
    for ln in lines[-6:]:
        print('    ' + ln)


def disk(models, stride: int, out_root: Path, frames: str = 'complex') -> None:
    from trotter_lindbladian_scan import MODELS
    sfx = '_real' if frames == 'real' else ''
    print(f'\n== 3. on disk ({out_root}, stride {stride}, {frames} track)')
    print(f'  {"model":22s} {"seed":>9s} {"d12":>9s}   refine (files, last round)')
    tot_s = tot_12 = tot_n = 0
    for model in models:
        spec = MODELS[model]
        n = len(list(spec.p1_vals)[::stride]) * len(list(spec.p2_vals)[::stride])
        folder = out_root / f'{model}_s{stride}{sfx}'
        names = [f.name for f in folder.iterdir()] if folder.is_dir() else []
        ns = sum(bool(BASE.match(x)) for x in names)
        n12 = sum(bool(D12.match(x)) for x in names)
        nrc = sum('_recert_' in x and '.tmp' not in x for x in names)
        ref = {}
        for x in names:
            mt = REF.match(x)
            if mt:
                d, r = int(mt[1]), int(mt[2])
                c, last = ref.get(d, (0, 0))
                ref[d] = (c + 1, max(last, r))
        rtxt = '   '.join(f'd{d}: {c}, r{last:02d}' for d, (c, last) in sorted(ref.items()))
        print(f'  {model:22s} {ns:4d}/{n:<4d} {n12:4d}/{n:<4d}   {rtxt or "-"}'
              + (f'   recert files: {nrc}' if nrc else ''))
        tot_s, tot_12, tot_n = tot_s + ns, tot_12 + n12, tot_n + n
    print(f'  {"all":22s} {tot_s:4d}/{tot_n:<4d} {tot_12:4d}/{tot_n:<4d}')


def parse_log(path: Path) -> dict:
    """Points of the task (K), points processed (None if the log cannot tell),
    seconds of every computed point, the 'done' line."""
    K = n_tot = None
    n_new = n_old = 0
    t_new, t_old = [], []
    last_skip = done = False
    for ln in path.read_text(errors='replace').splitlines():
        h = HEAD.search(ln)
        if h and K is None:
            K, n_tot = int(h[3]), int(h[4])
            continue
        p = POINT.search(ln)
        if p:                                  # worker >= per-point progress lines
            n_new = int(p[1])
            if not last_skip:
                t_new.append(int(p[3]))
            last_skip = False
            continue
        if '[skip]' in ln or '[wait]' in ln or ln.lstrip().startswith('ERROR'):
            n_old += 1
            last_skip = '[skip]' in ln
        elif ln.lstrip().startswith('saved '):
            n_old += 1
            s = SECS.search(ln)
            if s:
                t_old.append(int(s[1]))
        if ln.startswith('[rate complex]') and ln.rstrip().endswith(': done'):
            done = True
    if n_new:
        return dict(K=K, n_tot=n_tot, processed=n_new, times=t_new, done=done)
    refine = f'_{JP}ref' in path.name
    return dict(K=K, n_tot=n_tot, processed=None if refine else n_old,
                times=t_old, done=done)


def stage(rows: list, logs: Path) -> None:
    jobs = sorted({(int(r['job']), r['name']) for r in rows
                   if r['name'] != f'{JP}collect' and r['job'].isdigit()})
    if jobs:
        jid, name = jobs[-1]
    else:
        cand = [p for p in logs.glob(f'ratecplx_{JP}*.out') if LOG.match(p.name)]
        if not cand:
            print('\n== 4. stage: no worker logs yet')
            return
        mt = LOG.match(max(cand, key=lambda p: p.stat().st_mtime).name)
        name, jid = mt[1], int(mt[2])
    print(f'\n== 4. stage {name} (array job {jid})')
    print(f'  budget per point: {BUDGET.get(name[len(JP):], "?")}')

    acct = Counter()
    for ln in sh(['sacct', '-j', str(jid), '-X', '-n', '-P', '-o', 'JobID,State']).splitlines():
        jid_s, _, st = ln.partition('|')
        if '_' in jid_s and st:
            acct[st.split()[0]] += 1
    if acct:
        print('  tasks (sacct): ' + ', '.join(f'{n} {s.lower()}' for s, n in acct.most_common()))
        bad = sum(n for s, n in acct.items()
                  if s in ('TIMEOUT', 'FAILED', 'OUT_OF_MEMORY', 'NODE_FAIL', 'CANCELLED'))
        if bad:
            print(f'  {bad} task(s) ended early; their points are picked up by the driver\'s '
                  'second pass (seed, d12) or the next round (refine)')

    tasks = {}
    for p in logs.glob(f'ratecplx_{name}_{jid}_*.out'):
        mt = LOG.match(p.name)
        if mt:
            tasks[int(mt[3])] = parse_log(p)
    times = [t for d in tasks.values() for t in d['times']]
    n_tot = next((d['n_tot'] for d in tasks.values() if d['n_tot']), None)
    known = [d for d in tasks.values() if d['processed'] is not None]
    if known:
        print(f'  points processed in this job: {sum(d["processed"] for d in known)}'
              + (f' of {n_tot}' if n_tot and len(known) == len(tasks) else '')
              + f' ({len(tasks)} task logs)')
    if not times:
        print('  no point finished yet in this job')
        return
    mean = statistics.fmean(times)
    print(f'  time per computed point: mean {hms(mean)}, median '
          f'{hms(statistics.median(times))}, max {hms(max(times))} ({len(times)} points)')

    running = {int(r['task']): r for r in rows if r['job'] == str(jid)
               and r['state'] == 'RUNNING' and r['task'].isdigit()}
    n_pend = sum(1 for r in rows if r['job'] == str(jid) and r['state'] == 'PENDING')
    etas, over = [], 0
    for t, r in running.items():
        d = tasks.get(t)
        if not d or d['processed'] is None or d['K'] is None:
            continue
        eta = max(d['K'] - d['processed'], 0) * mean
        etas.append(eta)
        if r['elapsed'] is not None and r['limit'] is not None \
                and r['elapsed'] + eta > r['limit']:
            over += 1
    if etas:
        print(f'  running tasks ({len(running)}): time left ~{hms(statistics.median(etas))} '
              f'median, ~{hms(max(etas))} for the slowest (points left x mean time)')
        if over:
            print(f'  {over} running task(s) may hit the wall-time limit at this pace')
    elif running:
        print(f'  running tasks ({len(running)}): the logs of this stage do not count '
              'processed points (refine with the old worker); see the budget above')
    if n_pend:
        k = next((d['K'] for d in tasks.values() if d['K']), None)
        print(f'  {n_pend} task(s) not started yet; each needs ~'
              + (hms(k * mean) if k else '?') + ' once it runs')
    if etas and not n_pend:
        print(f'  stage ends in ~{hms(max(etas))} (the slowest running task)')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=list(DEFAULT_MODELS))
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--out_root', default='results_rate_complex')
    p.add_argument('--log', default='logs/submit_rate_complex.log')
    p.add_argument('--jp', default='rc',
                   help='job-name prefix of the run (submit_rate_complex.sh JP)')
    p.add_argument('--frames', choices=('complex', 'real'), default='complex',
                   help='track whose folder section 3 counts')
    p.add_argument('--driver', default='submit_rate_complex.sh',
                   help='driver script whose process section 2 looks for')
    p.add_argument('--tag', default='[rate complex]',
                   help='prefix of the driver log lines section 2 shows')
    args = p.parse_args()
    global JP, LOG
    JP = args.jp + '_'
    LOG = re.compile(rf'^ratecplx_({re.escape(JP)}[a-z0-9]+)_(\d+)_(\d+)\.out$')
    user = getpass.getuser()
    rows = queue(user)
    driver(user, ROOT / args.log, args.driver, args.tag)
    disk(args.models, args.stride, ROOT / args.out_root, args.frames)
    stage(rows, ROOT / 'logs')


if __name__ == '__main__':
    main()

"""Retry provisionally rejected results from their original source and switch step."""

import argparse
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

import numpy as np

from gather_replays import ALTERNATES, KEY, MOTION, MOTION_ALTERNATES, RUN, complete, motion_cases
from watch_replay import SSH

RUNTIME = 'Projects/Sim/runtime/repair-1126-v6'


def candidates(repair):
    qa_path = repair / 'collected' / 'qa.jsonl'
    reviewed = list(map(json.loads, qa_path.read_text().splitlines())) if qa_path.exists() else []
    return {r['id']: r for r in reviewed if r['outcome'] == 'failed'}


def write_state(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def earlier_anchor(repair, source):
    original, switch = source['anchor_step'], source['switch_step']
    fallback = max(1, min(original - 1, switch - 40))
    if source['task'] not in ('put_bottles_into_dustbin', 'stack_bowls'):
        return fallback
    qa_source = repair/'collected'/'qa-queue'/f'{source["id"]}.json'
    path = json.loads(qa_source.read_bytes())['objstate']
    with np.load(path, allow_pickle=False) as snapshot:
        step = snapshot['step_idx']
        speed = np.linalg.norm(snapshot['rigid_linvel'], axis=-1).max(axis=1)
        grippers = snapshot['robot_grip_pos'][:, :2, :].mean(axis=2)
        open_width = np.percentile(grippers, 90, axis=0)
        open_and_still = (speed < 0.03) & np.all(grippers >= 0.9 * open_width, axis=1)
        stable = np.convolve(open_and_still.astype(np.int8), np.ones(5, dtype=np.int8), mode='same') == 5
        matches = step[stable & (step <= fallback) & (step >= max(1, switch-120))]
    return int(matches[-1]) if len(matches) else fallback


def make_queue(repair, entries, profile, number):
    queue = repair/'retry-queues'/f'{profile}-{number:03d}'
    queue.mkdir(parents=True, exist_ok=True)
    existing = {p.stem for p in queue.glob('*.json')}
    if not existing <= set(entries):
        raise ValueError(f'Previously prepared recovery queue has different sources: {queue}')
    order = sorted(entries)
    groups = [order[i:i + 4] for i in range(0, len(order), 4)]
    for i, group in enumerate(groups):
        (queue/f'{i}.list').write_text(''.join(f'{key}\n' for key in group))
        for key in group:
            source = json.loads((repair/'queue'/f'{key}.json').read_bytes())
            if profile.endswith('_earlier'):
                source['anchor_step'] = earlier_anchor(repair, source)
            elif profile.endswith('_exact'):
                source['anchor_step'] = source['switch_step']
            (queue/f'{key}.json').write_text(json.dumps(source, indent=2) + '\n')
    return queue, len(groups)


def launch(queue, count, profile, gpu_shards=3):
    work = f'{RUN}/retry-queues/{queue.name}'
    subprocess.run(SSH + [f'umask 077; mkdir -p -- {work}'], check=True, timeout=60)
    subprocess.run(['rsync', '-rt', '--chmod=F600,D700', '--timeout=90', '-e', shlex.join(SSH[:-1]),
                    str(queue) + '/', f'{SSH[-1]}:{work}/'], check=True, timeout=180)
    gres = f'--gres=shard:{gpu_shards}'
    command = f'''set -euo pipefail
p=$HOME/{RUNTIME}
r={RUN}
receipt={work}/job-id
exec 9>"$receipt.lock"
flock -x 9
if [[ -s $receipt ]]; then
    printf '%s\\n' "$(<"$receipt")"
else
    job=$(sbatch --parsable {gres} --mem=16G --exclude=node5 --time=01:10:00 --array=0-{count - 1}%10 --job-name=rd-1126-recover \\
        --output="$r/logs/%x-%A_%a.out" "$p/replay_worker.sbatch" "$p" "$r" {work} {profile})
    printf '%s\\n' "$job" >"$receipt.tmp"
    mv -- "$receipt.tmp" "$receipt"
    printf '%s\\n' "$job"
fi'''
    result = subprocess.check_output(SSH + [command], text=True, timeout=60).strip().split(';')[0]
    if not re.fullmatch(r'[0-9]+', result):
        raise ValueError(f'Unexpected Slurm job receipt {result!r}')
    return result


def fetch(output, profile, entries):
    if not entries:
        return
    dst = output/'results'/profile
    dst.mkdir(parents=True, exist_ok=True)
    keys = sorted(set(entries))
    if not all(KEY.fullmatch(key) for key in keys):
        raise ValueError('Unexpected recovery source identity')
    status = subprocess.check_output(SSH + [f'cd {RUN}/results/{profile} 2>/dev/null || exit 0; '
                                           'for d in */rerender.json; do [[ -f $d ]] && printf "%s\\n" "${d%/rerender.json}"; done; true'],
                                     text=True, timeout=60)
    available = set(status.splitlines())
    missing = [key + '/' for key in keys if key in available and not complete(dst/key)]
    if not missing:
        return
    items = dst.with_name(f'pull-{profile}.txt')
    items.write_text('\n'.join(missing) + '\n')
    with (output/'transfer-recovery.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # The workstation collector only scans names with an outer receipt.
        pending = dst.with_name(f'{profile}-incoming')
        pending.mkdir(exist_ok=True)
        subprocess.run(['rsync', '-rt', '--recursive', '--timeout=150', '--partial-dir=.rsync-partial',
                        f'--files-from={items}', '-e', shlex.join(SSH[:-1]),
                        f'{SSH[-1]}:{RUN}/results/{profile}/', str(pending) + '/'], check=True, timeout=600)
        for directory in missing:
            case = pending / directory
            where = dst / directory
            if not complete(case) or complete(where):
                continue
            if case.resolve(strict=True) != case or where.resolve() != where:
                raise ValueError(f'Unexpected recovery receipt path for {case.name}')
            if where.exists():
                backup = output/'transfer-backup'/f'{profile}-{case.name}-{time.time_ns()}'
                backup.parent.mkdir(exist_ok=True)
                if backup.resolve() != backup or backup.exists():
                    raise ValueError(f'Unexpected recovery backup path {backup}')
                where.rename(backup)
            case.rename(where)


def still_running(job):
    cmd = f'squeue -h -j {job} -o %i'
    result = subprocess.run(SSH + [cmd], text=True, capture_output=True, timeout=60)
    if result.returncode == 0:
        return bool(result.stdout.strip())
    if 'Invalid job id' in result.stderr:
        return False
    result.check_returncode()


def recover(repair, profile, entries, number, gpu_shards=3, wait=True):
    if not entries:
        return
    output = repair/'collected'
    batch_state = repair/'checks'/f'recovery-{profile}-{number:03d}.json'
    if batch_state.is_file():
        record = json.loads(batch_state.read_bytes())
        if not set(entries) <= set(record['sources']):
            raise ValueError(f'Previously submitted recovery queue cannot add new entries: {batch_state.name}')
    else:
        queue, groups = make_queue(repair, entries, profile, number)
        job = launch(queue, groups, profile, gpu_shards)
        record = {'job': job, 'sources': sorted(entries), 'profile': profile, 'gpu_shards': gpu_shards}
        write_state(batch_state, record)
        print(profile, job, 'replays', len(entries), flush=True)
    if not wait:
        return
    while True:
        try:
            fetch(output, profile, record['sources'])
            if not still_running(record['job']):
                fetch(output, profile, record['sources'])
                break
        except (OSError, subprocess.SubprocessError) as error:
            print('Recovery transfer or status temporarily unavailable:', error, flush=True)
        time.sleep(55)
    closed = sorted(key for key in record['sources'] if complete(output/'results'/profile/key))
    write_state(batch_state, dict(record, closed=closed, missing=sorted(set(record['sources']) - set(closed))))
    print(profile, len(closed), 'closed of', len(record['sources']), flush=True)


def records_for(repair, profile):
    for path in sorted((repair/'checks').glob(f'recovery-{profile}-[0-9][0-9][0-9].json')):
        yield int(path.stem.rsplit('-', 1)[-1]), json.loads(path.read_bytes())


def ready_result(repair, profile, key):
    return complete(repair/'collected'/'results'/profile/key) or complete(repair/'local-validated'/'results'/profile/key)


def maintain_primary_motion(repair):
    expected = motion_cases(repair)
    missing = {key for key in expected if not any(ready_result(repair, profile, key)
                                                 for profile in (MOTION, *MOTION_ALTERNATES))}
    if not missing:
        return
    records = list(records_for(repair, MOTION))
    if any(still_running(row['job']) for _, row in records):
        return
    number = records[-1][0] + 1 if records else 0
    if number > 2:
        raise RuntimeError(f'Missing corrected-motion receipts for {len(missing)} sources after two resubmissions')
    recover(repair, MOTION, missing, number, wait=False)


def review_recovery(repair, profile, workers):
    records = list(records_for(repair, profile))
    for index, record in records:
        pending = set(candidates(repair)) & set(record['sources'])
        pending = {key for key in pending if not ready_result(repair, profile, key)}
        if pending:
            recover(repair, profile, pending, index, workers)

    number = records[-1][0] + 1 if records else 0
    for index in range(number, number + 3):
        pending = {key for key in candidates(repair) if not ready_result(repair, profile, key)}
        if not pending:
            return
        recover(repair, profile, pending, index, workers)
    pending = {key for key in candidates(repair) if not ready_result(repair, profile, key)}
    if pending:
        severity = f'{len(pending)} {profile} replays still have no complete receipt'
        raise RuntimeError(severity)


def main():
    global SSH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repair', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument('--exact-source', help='Check a reviewed source at its exact takeover snapshot')
    probes.add_argument('--earlier-source', help='Check a reviewed source at an earlier restore anchor')
    parser.add_argument('--gpu-shards', type=int, choices=(3, 4, 5), default=3)
    parser.add_argument('--submit-only', action='store_true')
    parser.add_argument('--collect-probes', action='store_true')
    args = parser.parse_args()
    repair = args.repair.resolve(strict=True)
    SSH = [*SSH[:-1], '-o', f'ControlPath={repair}/checks/ssh/cluster', SSH[-1]]
    if args.collect_probes:
        for profile in (*ALTERNATES, MOTION, *MOTION_ALTERNATES):
            pending = {key for _, row in records_for(repair, profile) for key in row['sources']
                       if not ready_result(repair, profile, key)}
            fetch(repair/'collected', profile, pending)
        with (repair/'checks/motion-retry.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            maintain_primary_motion(repair)
        return
    candidate = candidates(repair)
    counts = json.loads((repair/'checks/replay-progress.json').read_bytes())
    if args.exact_source or args.earlier_source:
        key = args.exact_source or args.earlier_source
        if not KEY.fullmatch(key) or key not in candidate:
            raise ValueError('Recovery probe requires one provisionally rejected, reviewed source')
        profile = MOTION_ALTERNATES[-1] if args.exact_source else MOTION_ALTERNATES[0]
        with (repair/'checks'/f'recover-probe-{profile}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            recover(repair, profile, [key], 1, args.gpu_shards, wait=not args.submit_only)
        return
    if args.dry_run:
        print('Provisional rejects', len(candidate), 'of', counts['closed'], 'closed sources')
        return
    reviewed = repair/'collected'/'qa.jsonl'
    expected = {row['id'] for row in map(json.loads,(repair.parent/'catalog/accepted.jsonl').read_bytes().splitlines())}
    if not reviewed.is_file() or counts['sources'] != len(expected) or len(expected) != 720:
        raise ValueError('Recovery needs the frozen source inventory and its reviewed results')
    rows = list(map(json.loads,reviewed.read_bytes().splitlines()))
    if len(rows) != len(expected) or {row['id'] for row in rows} != expected:
        raise ValueError('Recovery needs one reviewed result for each original source')
    with (repair/'checks/recover.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for profile in MOTION_ALTERNATES:
            review_recovery(repair, profile, args.gpu_shards)
            subprocess.run(['nice', '-n', '7', 'python3', '-Bu', str(repair/'gather_replays.py'), str(repair), '--final'], check=True)
        unresolved = candidates(repair)
        for key, row in unresolved.items():
            if not row.get('real_verdict') or not row.get('rerender_json'):
                raise ValueError(f'Recovery left a candidate without meaningful replay evidence: {key}')
        write_state(repair/'checks/recovery-complete.json', {'closed': 720, 'rejected_after_review': sorted(unresolved)})
        print('Recovery reviewed', len(unresolved), 'sources excluded', flush=True)


if __name__ == '__main__':
    main()

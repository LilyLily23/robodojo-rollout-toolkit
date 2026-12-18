#!/usr/bin/env python3
"""Report the Slurm campaign and submit bounded retries of missing rollouts."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

RECOVERY_THROTTLE = 6


def load_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def rows_under(run):
    with (run / 'plan/rollouts.tsv').open(newline='') as stream:
        return [row for row in csv.DictReader(stream, delimiter='\t') if row['status'] == 'rerun']


def pending_jobs(ids):
    if not ids:
        return []
    queue = subprocess.run(['squeue', '--me', '--noheader', '--format=%F\t%T\t%R'],
                           check=True, capture_output=True, text=True)
    return [line.split('\t') for line in queue.stdout.splitlines()
            if line and line.split('\t', 1)[0] in ids]


def result_status(root, row):
    ledger = root / row['output_path'] / 'best_of_3.json'
    if not ledger.is_file():
        return 'pending'
    try:
        doc = load_json(ledger)
        if doc.get('complete') is not True:
            return 'incomplete'
        if doc['switch_step'] != int(row['step']) or doc['L'] != int(row['budget']):
            return 'invalid_ledger'
        attempts = doc['real_attempt_outcomes']
        values = [a['verdict'] for a in attempts]
        if values == ['fail'] * 3 and doc.get('real_success') is False:
            return 'reward_fail'
        if 1 <= len(values) <= 3 and values == ['fail'] * (len(values)-1) + ['pass'] and doc.get('real_success') is True:
            return 'reward_pass'
        return 'invalid_ledger'
    except (OSError, ValueError, KeyError, TypeError):
        return 'invalid_ledger'


def submit_array(run, runtime, index, indices, name, throttle, restore_pre=16):
    command = ['sbatch', '--parsable', f'--job-name={name}',
               f'--array={",".join(map(str, indices))}%{throttle}',
               f'--output={run}/logs/slurm-%A_%a.log',
               f'--export=ALL,RD_PRODUCTION_RESTORE_PRE={restore_pre}',
               str(runtime / 'worker-prod.sbatch'), str(run), str(index)]
    job = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip().split(';')[0]
    if not job.isdecimal():
        raise RuntimeError(f'Unrecognized sbatch job id {job!r}')
    return job


def canary_rows(run, rows):
    keys = {}
    with (run / 'canary/index.tsv').open(newline='') as stream:
        for i, task, _, cellfile in csv.reader(stream, delimiter='\t'):
            s, l, t, _, _, _, tag = Path(cellfile).read_text().strip().split('\t')
            key = f'{tag}/{task}/selector{s}/layout{l}/t{float(t):g}'
            keys[key] = int(i)
    result = {keys[r['output_path']]: r for r in rows if r['output_path'] in keys}
    if set(result) != set(keys.values()):
        raise ValueError('Canary and production rollout identities disagree')
    return result


def recovery_index(run, rows, round_no):
    dest = run / 'production' / f'retry-{round_no}'
    dest.mkdir(exist_ok=True)
    by_task = defaultdict(list)
    for row in rows:
        by_task[row['task']].append(row)
    index_rows = []
    for task, candidates in sorted(by_task.items()):
        budget = candidates[0]['budget']
        for pos in range(0, len(candidates), 3):
            i = len(index_rows)
            f = dest / f'{i:03d}-{task}.cells'
            with f.open('w', newline='') as stream:
                writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
                for r in candidates[pos:pos+3]:
                    writer.writerow([r['selector'], r['layout'], r['t'], r['traj'], r['objstate'],
                                     r['step'], f"{r['cohort']}/{r['round']}"])
            index_rows.append((i, task, budget, str(f)))
    index = dest / 'index.tsv'
    with index.open('w', newline='') as stream:
        csv.writer(stream, delimiter='\t', lineterminator='\n').writerows(index_rows)
    return index, list(range(len(index_rows)))


def jobids(path):
    if not path.is_file():
        return []
    lines = [line.strip().split(';')[0] for line in path.read_text().splitlines() if line.strip()]
    if not all(x.isdecimal() for x in lines):
        raise ValueError(f'Invalid job id under {path}')
    return lines


def append_job(path, job):
    with path.open('a') as stream:
        stream.write(job + '\n')


def shard_outputs(index, shards=None):
    with index.open(newline='') as stream:
        for shard, task, _, cells in csv.reader(stream, delimiter='\t'):
            if shards is not None and shard not in shards:
                continue
            with Path(cells).open(newline='') as records:
                for selector, layout, t, _, _, _, tag in csv.reader(records, delimiter='\t'):
                    yield f'{tag}/{task}/selector{selector}/layout{layout}/t{float(t):g}'


def early_recovery_rows(run, bulk_job, unfinished):
    # Require accounting to confirm the original shard has exited before a
    # second worker can write any of its cells.
    result = subprocess.run(['sacct', '-XnP', '-j', bulk_job, '-o', 'JobID,State'],
                            check=True, capture_output=True, text=True)
    terminal = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY',
                'NODE_FAIL', 'BOOT_FAIL', 'DEADLINE', 'PREEMPTED'}
    closed = set()
    for line in result.stdout.splitlines():
        job, state = line.split('|')
        parent, _, shard = job.partition('_')
        if parent == bulk_job and shard.isdecimal() and state.split()[0] in terminal:
            closed.add(shard)
    missing = set(shard_outputs(run / 'plan/index.tsv', closed))
    # Each missing cell gets one early continuation. The ordinary retry
    # rounds also cover any early continuation that exits without a ledger.
    for index in (run / 'production').glob('retry-early*/index.tsv'):
        missing.difference_update(shard_outputs(index))
    return [row for row in unfinished if row['output_path'] in missing]


def audit_phase(run, runtime, summary, apply):
    prod = run / 'production'
    verdict_tsv = prod / 'VERDICT.tsv'
    jobs = jobids(prod / 'qa.job')
    if not jobs:
        if not apply:
            return 'ready_for_audit'
        cmd = ['sbatch', '--parsable', f'--output={prod}/audit-%j.json',
               f'--error={prod}/audit-%j.err', str(runtime / 'verify.sbatch'),
               str(run), '--full-decode', 'all', '--tsv', str(verdict_tsv)]
        job = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().split(';')[0]
        if not job.isdecimal():
            raise RuntimeError(f'Invalid audit job id {job!r}')
        append_job(prod / 'qa.job', job)
        summary['audit_job'] = job
        return 'audit_submitted'
    job = jobs[-1]
    summary['audit_job'] = job
    active = pending_jobs({job})
    if active:
        summary['active_jobs'].update({f'{job} {state}': 1 for _, state, _ in active})
        return 'auditing'
    audit = prod / f'audit-{job}.json'
    if not audit.is_file():
        return 'audit_needs_diagnosis'
    try:
        report = load_json(audit)
    except ValueError:
        return 'audit_needs_diagnosis'
    summary['audit_path'] = str(audit)
    counts = report.get('counts', {})
    summary['audit_counts'] = counts
    if (sum(counts.values()) != summary['rollouts'] or set(counts) - {'pass', 'reward_fail', 'picture_fail'}
            or report.get('manifest_sha256') != hashlib.sha256((run / 'plan/rollouts.tsv').read_bytes()).hexdigest()
            or report.get('full_decode') != 'all' or not verdict_tsv.is_file()):
        return 'audit_needs_diagnosis'
    summary['verdict_tsv'] = str(verdict_tsv)
    return 'run_finished'


def campaign(run, runtime, apply):
    prod = run / 'production'
    rows = rows_under(run)
    canaries = canary_rows(run, rows)
    states = {r['output_path']: result_status(prod / 'results', r) for r in rows}
    finished = {'reward_fail', 'reward_pass'}
    unfinished = [r for r in rows if states[r['output_path']] not in finished]
    failed_canaries = [i for i, r in canaries.items() if states[r['output_path']] not in finished]
    proof = jobids(prod / 'canary.job')
    bulk = jobids(prod / 'bulk.job')
    retries = jobids(prod / 'retry.job')
    early_retries = jobids(prod / 'early-retry.job')
    active = pending_jobs(set(proof + bulk + retries + early_retries))
    active_ids = {job for job, _, _ in active}
    summary = {'as_of': datetime.now().astimezone().isoformat(timespec='seconds'),
               'rollouts': len(rows), 'counts': dict(Counter(states.values())),
               'by_task': {task: dict(Counter(states[r['output_path']] for r in rows if r['task'] == task))
                           for task in sorted({r['task'] for r in rows})},
               'active_jobs': dict(Counter(f'{job} {state}' for job, state, _ in active)),
               'canary_remaining': failed_canaries,
               'jobs': {'canaries': proof, 'bulk': bulk, 'early_retry': early_retries, 'retry': retries}}
    if failed_canaries:
        if active_ids & set(proof):
            phase = 'validating'
        elif len(proof) < 4 and apply and len(failed_canaries) <= 3:
            job = submit_array(run, runtime, run / 'canary/index.tsv', failed_canaries,
                               'rd-wallx-b3-recheck', 4, restore_pre=0 if len(proof) > 2 else 16)
            append_job(prod / 'canary.job', job)
            summary['submitted'] = job
            phase = 'canary_retry'
        else:
            phase = 'canary_needs_diagnosis'
    elif not unfinished:
        phase = audit_phase(run, runtime, summary, apply)
    elif active:
        held_bulk = [job for job, state, reason in active
                     if job in bulk[-1:] and state == 'PENDING' and 'JobHeldUser' in reason]
        if held_bulk and apply:
            subprocess.run(['scontrol', 'release', held_bulk[0]], check=True, capture_output=True, text=True)
            summary['released'] = held_bulk[0]
        if apply and bulk and bulk[-1] in active_ids and not retries and active_ids.isdisjoint(early_retries):
            missing = [row for row in unfinished if states[row['output_path']] in ('pending', 'incomplete')]
            candidates = early_recovery_rows(run, bulk[-1], missing)
            if candidates:
                index, indices = recovery_index(run, candidates, f'early-auto-{len(early_retries) + 1}')
                job = submit_array(run, runtime, index, indices, 'rd-wallx-b3-resume', 1)
                append_job(prod / 'early-retry.job', job)
                early_retries.append(job)
                summary['submitted'] = job
                summary['early_retry_rollouts'] = len(candidates)
        elif apply and bulk and active_ids.issubset(early_retries):
            # Once primary processing has finished, use the usual recovery
            # concurrency for any continuations still throttled to one GPU.
            registry = prod / 'early-tail-throttle.job'
            adjusted = set(jobids(registry))
            limited = {job for job, state, reason in active
                       if state == 'PENDING' and 'JobArrayTaskLimit' in reason}
            for job in sorted(limited - adjusted):
                update = subprocess.run(['scontrol', 'update', f'JobId={job}',
                                         f'ArrayTaskThrottle={RECOVERY_THROTTLE}'],
                                        capture_output=True, text=True)
                append_job(registry, job)
                if update.returncode == 0:
                    summary.setdefault('recovery_tail_jobs', []).append(job)
                else:
                    message = (update.stderr or update.stdout).strip()
                    entry = {'job': job, 'exit_code': update.returncode, 'detail': message}
                    with (prod / 'early-tail-throttle-errors.jsonl').open('a') as errors:
                        errors.write(json.dumps(entry, ensure_ascii=False) + '\n')
                    summary.setdefault('recovery_tail_errors', []).append(entry)
        phase = 'production_running'
    elif not any((prod / 'results' / r['output_path'] / 'best_of_3.json').exists()
                 for r in rows if r not in canaries.values()):
        if len(bulk) < 2 and apply:
            index = run / 'plan/index.tsv'
            indices = list(range(len(index.read_text().splitlines())))
            job = submit_array(run, runtime, index, indices, 'rd-wallx-b3', 10)
            append_job(prod / 'bulk.job', job)
            summary['submitted'] = job
            phase = 'production_submitted'
        else:
            phase = 'production_needs_diagnosis'
    elif len(retries) < 2 and apply:
        index, indices = recovery_index(run, unfinished, len(retries) + 1)
        job = submit_array(run, runtime, index, indices, 'rd-wallx-b3-retry', RECOVERY_THROTTLE,
                           restore_pre=0 if retries else 16)
        append_job(prod / 'retry.job', job)
        summary['submitted'] = job
        phase = 'production_retry'
    else:
        phase = 'run_needs_diagnosis'
    summary['phase'] = phase
    if phase.endswith('diagnosis'):
        summary['unfinished'] = [r['output_path'] for r in unfinished]
    write_json(prod / 'progress.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--submit-retries', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    with (run / 'production/supervise.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = campaign(run, Path(__file__).resolve().parent, args.submit_retries)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()

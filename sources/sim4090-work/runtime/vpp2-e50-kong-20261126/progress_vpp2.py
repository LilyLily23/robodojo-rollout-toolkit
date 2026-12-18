#!/usr/bin/env python3
"""Record committed VPP2 rollouts and Slurm work still assigned to this campaign."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'wallx-b3-20261125'))
from supervise import pending_jobs, result_status


TERMINAL_LEDGER = {'reward_pass', 'reward_fail'}


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def committed_attempts(folder):
    return sum((folder / f'attempt{attempt}_episode.json').is_file() for attempt in range(1, 4))


def queue_arrays(production):
    arrays = set()
    for path in production.glob('*.job'):
        with path.open() as stream:
            marker = json.load(stream)
        if marker.get('stage') == 'cpu_audit':
            continue
        job = marker['job']
        if not job.isdecimal():
            raise ValueError(f'Invalid Slurm identity {job} in {path}')
        arrays.add(job)
    return arrays


def update(run, destination, save):
    plan = run / 'plan'
    production = run / 'production'
    result_root = production / 'results'
    candidates = read_rows(plan / 'candidates.tsv')
    assert len(candidates) == len({r['wallx_output_path'] for r in candidates}) == 201
    ready = [*read_rows(plan / 'archive/rollouts.tsv')]
    archive_ids = {row['wallx_output_path'] for row in ready}
    assert len(archive_ids) == len(ready) == 77
    workstation_plan = plan / 'workstation/rollouts.tsv'
    excluded = {}
    if workstation_plan.is_file():
        ready.extend(read_rows(workstation_plan))
        excluded = {row['previous_output_path']: row['score_status']
                    for row in read_rows(workstation_plan.parent / 'onset-exceptions.tsv')}
    by_id = {row['wallx_output_path']: row for row in ready}
    assert len(by_id) == len(ready)
    counts = Counter()
    by_cohort = {}
    completed = []
    partial = []
    for item in candidates:
        key = item['wallx_output_path']
        cohort = item['cohort']
        if key in by_id:
            row = by_id[key]
            status = result_status(result_root, row)
            attempts = committed_attempts(result_root / row['output_path'])
            if status in TERMINAL_LEDGER:
                completed.append(dict(source=key, output=row['output_path'], status=status, attempts=attempts))
            elif attempts or status != 'pending':
                partial.append(dict(source=key, output=row['output_path'], status=status, attempts=attempts))
        elif key in excluded:
            status = excluded[key]
        elif item['status'] == 'reuse_reward_fail':
            status = 'reused_reward_fail'
        else:
            assert item['status'] == 'onset_pending'
            status = 'onset_pending'
        counts[status] += 1
        by_cohort.setdefault(cohort, Counter())[status] += 1
    assert sum(counts.values()) == 201
    arrays = queue_arrays(production)
    active = pending_jobs(arrays)
    if counts['onset_pending'] == 0 and len(completed) == len(ready):
        phase = 'ready_for_full_audit'
    elif counts['pending'] + counts['incomplete'] + counts['invalid_ledger'] and not active:
        phase = 'sim_needs_recovery'
    elif active:
        phase = 'sim_running'
    else:
        phase = 'awaiting_workstation_onsets'
    result = dict(as_of=datetime.now().astimezone().isoformat(timespec='seconds'), phase=phase,
                  counts=counts, by_cohort=by_cohort, runnable=len(ready), arrays=sorted(arrays), active_jobs=active,
                  completed=completed, partial=partial)
    if save:
        with tempfile.NamedTemporaryFile(mode='w', dir=production, prefix='progress.', delete=False) as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
        Path(stream.name).replace(destination)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    assert run.name == 'vpp2-e50-kong-20261126'
    production = run / 'production'
    with (production / 'progress.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = update(run, production / 'progress.json', args.save)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Report the two-round research campaign from canonical cells and Slurm accounting."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--tasks', nargs='+')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--missing-groups', action='store_true')
    mode.add_argument('--slurm', action='store_true', help='Include the state of the submitted campaign arrays')
    args = parser.parse_args()
    root = args.campaign.resolve(strict=True)
    rows = list(map(json.loads, (root / 'plan.jsonl').read_bytes().splitlines()))
    if not rows or any(row['round'] not in {'round-03', 'round-04'} or row['canary'] for row in rows):
        raise RuntimeError('Unexpected production plan')
    counts = defaultdict(Counter)
    pending = []
    for index, row in enumerate(rows):
        task = row['task']
        if args.tasks is not None and task not in args.tasks:
            continue
        current = counts[row['round'], task]
        for selector, layout, seed in row['cells']:
            identity = f'{row["round"]}/{task}/selector{selector}/layout{layout}'
            cell = root / 'raw' / identity
            receipt = root / '.raw-sync' / row['round'] / 'cells' / task / f'selector{selector}/layout{layout}.json'
            current['total'] += 1
            if not cell.is_dir() or not receipt.is_file():
                pending.append(index)
                continue
            result = json.loads((cell / 'episode.json').read_bytes())
            if result['raw_rollout']['policy_seed'] != seed:
                raise RuntimeError(f'Wrong production seed in {cell}')
            current['complete'] += 1
            current[result['real_verdict']['verdict']] += 1
    if args.missing_groups:
        print(','.join(str(index) for index in sorted(set(pending))))
    else:
        result = {'rounds': {name: {task: dict(counts[name, task]) for round_name, task in counts if round_name == name}
                             for name in ('round-03', 'round-04')},
                  'missing_groups': len(set(pending))}
        if args.slurm:
            result['checked_at'] = datetime.now().astimezone().isoformat()
            result['sealed_rounds'] = sorted(p.parent.parent.name for p in (root / 'raw').glob('round-0[34]/_integrity/inventory.json'))
            try:
                jobs = {line.partition(';')[0] for file in (root / 'submissions').glob('*.jobid')
                        for line in file.read_text().splitlines() if line}
                if any(not job.isdecimal() for job in jobs):
                    raise ValueError('Invalid campaign job ID in submissions')
                queue = subprocess.check_output(['squeue', '--noheader', '--array', '--me', '--format=%i|%T|%j'],
                                                text=True, timeout=10)
                states = defaultdict(Counter)
                for line in queue.splitlines():
                    job, state, name = line.split('|')
                    if job.split('_', 1)[0] in jobs:
                        states[name][state] += 1
                result['slurm_by_job_name'] = states
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                result['slurm_status_error'] = str(error)
        print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()

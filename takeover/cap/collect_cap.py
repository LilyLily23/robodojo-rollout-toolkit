"""Transfer closed CAP replays and verify each case against its exact input."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

from cap_review import review
from cap_verify_receipt import verify

RUN = '/shared/public/hehexie/Sim/runs/cap-replay-1126'
HOST = 'hehexie@112.49.20.163'
SSH = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=9',
       '-o', 'ServerAliveInterval=12', '-o', 'ServerAliveCountMax=2', '-p', '65301']
CASE = re.compile(r'clean[12]_[a-z_]+_s[0-9]+_l[0-9]+')
REMOTE = '''
from pathlib import Path
import json, re, subprocess, sys
run = Path('/shared/public/hehexie/Sim/runs/cap-replay-1126')
result_set, *ids = sys.argv[1:]
assert result_set in ('results', 'production-results') and all(re.fullmatch(r'[0-9]+', i) for i in ids)
row = [p.parent.name for p in (run/result_set).glob('*/receipt.json') if p.stat().st_size]
active = []
for id in ids:
    query = subprocess.run(['squeue', '-h', '-j', id, '-o', '%i|%T|%R'], capture_output=True, text=True, timeout=15)
    if query.returncode and 'Invalid job id' not in query.stderr:
        query.check_returncode()
    active.extend(query.stdout.splitlines())
print(json.dumps({'closed': sorted(row), 'active': active}))
'''


def write_json(path, value):
    incoming = path.with_name(path.name + '.incoming')
    incoming.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    incoming.replace(path)


def state(commands, result_set, jobs):
    remote = 'python3 -Bu - ' + ' '.join([result_set, *jobs])
    response = subprocess.run(commands + [HOST, remote], input=REMOTE, text=True,
                              capture_output=True, check=True, timeout=75)
    return json.loads(response.stdout)


def fetch(commands, workspace, entries, keys, result_set):
    intermediate = workspace / 'incoming'
    destination = workspace / 'results'
    intermediate.mkdir(exist_ok=True)
    destination.mkdir(exist_ok=True)
    groups = [keys[i::2] for i in range(min(2, len(keys)))]

    def transfer(job):
        index, group = job
        names = workspace / f'pull-{index}.txt'
        names.write_text(''.join(f'{key}/\n' for key in group))
        argv = ['rsync', '-rt', '--recursive', '--partial-dir=.rsync-partial', '--timeout=140',
                f'--files-from={names}', '-e', shlex.join(commands), f'{HOST}:{RUN}/{result_set}/', str(intermediate) + '/']
        answer = subprocess.run(argv, capture_output=True, text=True, timeout=750)
        if answer.returncode:
            print(f'CAP copy lane {index} returned {answer.returncode}: {answer.stderr[-400:]}', flush=True)
            return
        for key in group:
            staged, published = intermediate / key, destination / key
            verify(entries / f'{key}.json', staged, driver_version=2)
            if staged.resolve(strict=True) != staged or published.resolve() != published or published.exists():
                raise ValueError(f'Unexpected CAP staging destination for {key}')
            staged.rename(published)

    if groups:
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            list(pool.map(transfer, enumerate(groups)))


def collect(options):
    cap, entries = options.cap.resolve(strict=True), options.entries.resolve(strict=True)
    root = cap / ('collected' if options.result_set == 'production-results' else 'collected-canary')
    reviews = root / 'reviews'
    reviews.mkdir(parents=True, exist_ok=True)
    commands = SSH + ['-o', f'ControlPath={cap.parent}/checks/ssh/cluster']
    inventory = {p.stem: json.loads(p.read_bytes()) for p in entries.glob('*.json') if CASE.fullmatch(p.stem)}
    excluded = set(options.case or [])
    if not inventory or not excluded <= inventory.keys():
        raise ValueError('CAP collection cases differ from their input inventory')
    expected = excluded or inventory.keys()
    state_file = root / 'retry-arrays.json'
    retry_jobs = json.loads(state_file.read_bytes()) if state_file.is_file() else []
    jobs = list(dict.fromkeys([*options.job, *retry_jobs]))
    if not all(re.fullmatch(r'[0-9]+', job) for job in jobs):
        raise ValueError('Saved CAP retry array ID is invalid')
    with (root / 'collect.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = None
        while True:
            try:
                remote = state(commands, options.result_set, jobs)
                available = set(remote['closed']) & expected
                pending = sorted(key for key in available if not (root / 'results' / key / 'receipt.json').is_file())
                fetch(commands, root, entries, pending[:24], options.result_set)
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                print(f'CAP collection will retry: {exc}', flush=True)
                if options.once:
                    raise
                time.sleep(55)
                continue

            def verify_case(key):
                target = root / 'results' / key
                if not (target / 'receipt.json').is_file():
                    return None
                cached = reviews / f'{key}.json'
                if cached.is_file():
                    return json.loads(cached.read_bytes())
                entry = inventory[key]
                frozen = cap / 'input' / 'actions' / entry['provenance']['cap_folder'] / f'{key}.npy'
                try:
                    verdict = review(entries / f'{key}.json', target, frozen)
                except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
                    print(f'CAP case {key} needs structural verification: {exc}', flush=True)
                    return None
                write_json(cached, verdict)
                return verdict

            with ThreadPoolExecutor(max_workers=options.workers) as pool:
                decisions = [row for row in pool.map(verify_case, sorted(expected)) if row is not None]
            stats = Counter(row['outcome'] for row in decisions)
            progress = {'expected': len(expected), 'remote_closed': len(available), 'reviewed': len(decisions),
                        'outcomes': dict(stats), 'slurm': remote['active'], 'arrays': jobs,
                        'remaining': sorted(expected - {r['case'] for r in decisions})}
            write_json(root / ('canary-progress.json' if options.case else 'progress.json'), progress)
            if not options.case:
                target = root / 'qa.jsonl'
                incoming = target.with_suffix('.incoming')
                incoming.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in decisions))
                incoming.replace(target)
            current = len(available), len(decisions), stats
            if previous != current:
                print(f'CAP {len(available)}/{len(expected)} closed, {len(decisions)} reviewed, {dict(stats)}', flush=True)
                previous = current
            if options.once or len(decisions) == len(expected):
                return
            if options.result_set == 'production-results' and not remote['active'] and len(available) < len(expected):
                if len(retry_jobs) >= 2:
                    raise RuntimeError(f'{len(expected) - len(available)} CAP cases lack a sealed replay after retrying')
                cmd = f'python3 -Bu {RUN}/retry_cap_on_slurm.py {len(retry_jobs) + 1}'
                try:
                    batch = json.loads(subprocess.check_output(commands + [HOST, cmd], text=True, timeout=70))
                    if batch['job'] is not None:
                        jobs.append(batch['job'])
                        retry_jobs.append(batch['job'])
                        write_json(state_file, retry_jobs)
                        print(f"Scheduled CAP retry {batch['job']} for {len(batch['sources'])} unclosed cases", flush=True)
                except (ValueError, OSError, subprocess.SubprocessError) as exc:
                    print(f'CAP resubmission temporarily unavailable: {exc}', flush=True)
            time.sleep(55)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cap', type=Path)
    parser.add_argument('entries', type=Path)
    parser.add_argument('--job', action='append', default=[])
    parser.add_argument('--result-set', choices=('results', 'production-results'), default='production-results')
    parser.add_argument('--case', action='append')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--once', action='store_true')
    options = parser.parse_args()
    if any(not re.fullmatch(r'[0-9]+', job) for job in options.job):
        parser.error('Expected numeric Slurm array IDs')
    collect(options)


if __name__ == '__main__':
    main()

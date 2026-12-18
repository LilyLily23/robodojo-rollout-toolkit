"""Track the active replay array and retry shards with missing closed results."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import time

SSH = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=9',
       '-o', 'ServerAliveInterval=12', '-o', 'ServerAliveCountMax=2', '-p', '65301', 'hehexie@112.49.20.163']
RUN = '/shared/public/hehexie/Sim/runs/repair-1126'
REMOTE = r'''
from collections import Counter
from datetime import datetime
import json, subprocess, sys
from pathlib import Path
run = Path('/shared/public/hehexie/Sim/runs/repair-1126')
results = run/'results'/'dlaa_after_restore'
ids = [j for j in sys.argv[1].split(',') if j]
work = {int(p.stem): set(p.read_text().splitlines()) for p in (run/'queue').glob('*.list')}
expected = set.union(*work.values())
found = {}
for p in results.glob('*/rerender.json'):
    try:
        doc = json.loads(p.read_bytes())
        if doc.get('id') == p.parent.name and p.parent.name in expected and (p.parent/doc['result']).is_file():
            found[p.parent.name] = bool(doc['real_success'])
    except (OSError, ValueError, KeyError):
        pass
state = Counter()
for job in ids:
    queue = subprocess.run(['squeue','-j',job,'-h','-o','%T'],
                           check=False, capture_output=True, text=True, timeout=60)
    if queue.returncode:
        if 'Invalid job id' not in queue.stderr:
            raise RuntimeError(queue.stderr)
    else:
        state.update(queue.stdout.splitlines())
print(json.dumps({'observed_at':datetime.now().astimezone().isoformat(timespec='seconds'),
                  'jobs':ids,'sources':len(expected),'closed':len(found),'real_success':sum(found.values()),
                  'real_failure':len(found)-sum(found.values()),'slurm':dict(state),
                  'missing_by_shard':{k:sorted(v-found.keys()) for k,v in work.items() if v-found.keys()}}))
'''


def inventory(ids):
    result = subprocess.run(SSH + [f'python3 -Bu - {",".join(ids)}'], input=REMOTE, text=True,
                            capture_output=True, check=True, timeout=120)
    return json.loads(result.stdout)


def retry(shards, round_number):
    wanted = ','.join(map(str, sorted(map(int, shards))))
    if not wanted:
        raise ValueError('No missing replay shards to resubmit')
    cmd = f'''set -euo pipefail
r={RUN}
p=$HOME/Projects/Sim/runtime/repair-1126-v6
receipt="$r/primary-retry-round-{round_number}.job"
exec 9>"$receipt.lock"
flock -x 9
if [[ -s $receipt ]]; then
    printf '%s\\n' "$(<"$receipt")"
else
    exclude=node4,node5
    if [[ -s $r/node4-replay-check/slurm.job ]]; then
        check=$(<"$r/node4-replay-check/slurm.job")
        if sacct -j "$check" -X -n -P --format=State,ExitCode | awk -F'|' '$1=="COMPLETED" && $2=="0:0" {{ok=1}} END {{exit !ok}}'; then
            exclude=node5
        fi
    fi
    job=$(sbatch --parsable --gres=shard:3 --mem=16G --exclude="$exclude" --time=01:25:00 --array={wanted}%20 --job-name=rd-1126-retry \\
      --output="$r/logs/%x-%A_%a.out" "$p/replay_worker.sbatch" "$p" "$r" "$r/queue" dlaa_after_restore)
    printf '%s\\n' "$job" >"$receipt"
    printf '%s\\n' "$job"
fi'''
    response = subprocess.run(SSH + [cmd], capture_output=True, text=True, check=True, timeout=60)
    job = response.stdout.strip().split(';')[0]
    if not re.fullmatch(r'[0-9]+', job):
        raise ValueError(f'Unexpected Slurm submission receipt: {response.stdout!r}')
    return job


def write_atomic(path, doc):
    t = path.with_suffix('.tmp')
    t.write_text(json.dumps(doc, indent=2) + '\n')
    t.replace(path)


def main():
    global SSH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=str)
    parser.add_argument('out', type=Path)
    parser.add_argument('--retry-rounds', type=int, default=3)
    args = parser.parse_args()
    SSH = [*SSH[:-1], '-o', f'ControlPath={args.out.parent}/ssh/cluster', SSH[-1]]
    if not re.fullmatch(r'[0-9]+', args.job):
        raise ValueError('Expected one numeric original array ID')
    states_path = args.out.with_name('replay-array-state.json')
    saved = json.loads(states_path.read_bytes()) if states_path.exists() else {'jobs': [args.job]}
    jobs = saved['jobs']
    if jobs[0] != args.job or any(not re.fullmatch(r'[0-9]+', j) for j in jobs):
        raise ValueError('Saved array state references a different run')
    previous = None
    while True:
        try:
            state = inventory(jobs)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print('Array status temporarily unavailable:', error, flush=True)
            time.sleep(55)
            continue
        state['exhausted'] = (not state['slurm'] and state['closed'] < state['sources']
                              and len(jobs) - 1 >= args.retry_rounds)
        write_atomic(args.out, state)
        counts = state['closed'], state['real_success'], state['slurm']
        if previous != counts:
            print(state['observed_at'], f"{state['closed']}/{state['sources']} completed",
                  f"{state['real_success']} passed task reward", state['slurm'], flush=True)
            previous = counts
        if state['closed'] == state['sources']:
            return
        if not state['slurm']:
            if len(jobs) - 1 >= args.retry_rounds:
                raise SystemExit(f"Recoverable infrastructure retries exhausted with {state['sources'] - state['closed']} missing receipts")
            try:
                job = retry(state['missing_by_shard'], len(jobs))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print('Replay resubmission temporarily unavailable:', error, flush=True)
                time.sleep(55)
                continue
            jobs.append(job)
            write_atomic(states_path, {'jobs': jobs})
            print('Retry array submitted', job, flush=True)
        time.sleep(55)


if __name__ == '__main__':
    main()

#!/usr/bin/env bash
# Capture a read-only Slurm and receipt snapshot; save only metadata locally.
set -euo pipefail
here=$(dirname -- "$(realpath -e -- "$0")")
ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 gpu 'python3 -Bu -' <<'REMOTE' | python3 -Bu -c '
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

data = json.load(sys.stdin)
destination = Path(sys.argv[1])
assert destination.resolve() == destination
with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as stream:
    json.dump(data, stream, indent=2, sort_keys=True)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
    pending = Path(stream.name)
pending.replace(destination)
print(json.dumps(data["summary"], ensure_ascii=False, sort_keys=True))
' "$here/campaign-status.json"
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

runtime = Path('/shared/public/hehexie/Sim/runs/pi05-dense-replay-20261216')
final = Path('/shared/public/hehexie/Sim/delivery_20261201/dense_replay_r3r4')
assert runtime.resolve(strict=True) == runtime
jobs = ['327033']
for name in ('production', 'source-audit', 'finalize', 'final-verify'):
    job_id = (runtime / f'{name}.jobid').read_text().strip()
    assert re.fullmatch(r'\d+', job_id), (name, job_id)
    jobs.append(job_id)
fields = ('JobID', 'State', 'ExitCode', 'Elapsed', 'NodeList')
result = subprocess.check_output(['sacct', '-j', ','.join(jobs), '-X', '-n', '-P', '-o', ','.join(fields)], text=True)
accounting = [dict(zip(fields, line.split('|'), strict=True)) for line in result.splitlines()]
status = json.loads(subprocess.check_output(['python3', '-Bu', str(runtime/'progress.py'), str(runtime), '--final', str(final)]))
failed = [row for row in accounting if row['ExitCode'] != '0:0' or row['State'].split()[0] not in
          {'PENDING', 'RUNNING', 'COMPLETING', 'COMPLETED', 'CONFIGURING', 'REQUEUED'}]
summary = dict(checked_at=status['checked_at'], published=status['published'], complete_shards=64-len(status['missing_by_shard']),
               episodes=sum(r.get('completed_episodes',0) for r in status['rounds'].values()),
               points=sum(r.get('completed_points',0) for r in status['rounds'].values()),
               job_states=dict(Counter(row['State'] for row in accounting)), failed=failed)
print(json.dumps(dict(summary=summary, progress=status, accounting=accounting), sort_keys=True))
REMOTE

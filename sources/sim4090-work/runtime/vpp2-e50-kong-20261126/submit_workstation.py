#!/usr/bin/env python3
"""Submit the validated workstation plan once and reopen the held archive intake."""

import csv
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

RUN = Path('/shared/public/hehexie/Sim/runs/vpp2-e50-kong-20261126')
RUNTIME = Path(__file__).resolve().parent


def main():
    plan = RUN / 'plan/workstation'
    index = plan / 'index.tsv'
    summary = json.loads((plan / 'summary.json').read_bytes())
    assert hashlib.sha256((plan / 'rollouts.tsv').read_bytes()).hexdigest() == summary['manifest_sha256']
    fields = list(csv.reader(index.read_text().splitlines(), delimiter='\t'))
    total = summary['shards']
    assert len(fields) == total and [int(fr[0]) for fr in fields] == list(range(total))
    for _, task, budget, path in fields:
        file = Path(path)
        assert (task, budget) == ('make_kong', '600') and file.resolve().parent == plan / 'cells'
    job = None
    prod = RUN / 'production'
    with (prod / 'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if total:
            marker = prod / 'workstation-main.job'
            if marker.is_file():
                doc = json.loads(marker.read_bytes())
                assert doc['manifest_sha256'] == summary['manifest_sha256']
                job = doc['job']
            else:
                command = ['sbatch', '--parsable', f'--array=0-{total-1}%1', '--time=3:45:00',
                           f'--output={RUN}/logs/slurm-%A_%a.log', str(RUNTIME/'worker_vpp2.sbatch'),
                           str(RUN), str(index), '20780', '20']
                job = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip().split(';')[0]
                assert job.isdecimal()
                doc = dict(job=job, shards=total, base_port=20780, port_span=20,
                           manifest_sha256=summary['manifest_sha256'],
                           as_of=datetime.now().astimezone().isoformat(timespec='seconds'))
                with marker.open('x') as file:
                    json.dump(doc, file, indent=2)
    result = subprocess.run(['python3', '-B', str(RUNTIME/'archive_intake.py'), 'release'], check=True,
                            capture_output=True, text=True)
    print(json.dumps(dict(workstation=job, plan=summary, archive=json.loads(result.stdout))))


if __name__ == '__main__':
    main()

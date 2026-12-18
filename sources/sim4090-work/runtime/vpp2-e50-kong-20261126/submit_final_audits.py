#!/usr/bin/env python3
"""Submit full decode audits after verified terminal simulation ledgers."""

from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

RUN = Path('/shared/public/hehexie/Sim/runs/vpp2-e50-kong-20261126')
RUNTIME = Path(__file__).resolve().parent


def main():
    production = RUN / 'production'
    with (production / 'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        progress = json.loads((production / 'progress.json').read_bytes())
        if progress['phase'] != 'ready_for_full_audit':
            raise ValueError(f"Cannot audit final totals in phase {progress['phase']}")
        assert progress['runnable'] == len(progress['completed'])
        result = {}
        for cohort in ('archive', 'workstation'):
            manifest = RUN / 'plan' / cohort / 'rollouts.tsv'
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            marker = production / f'{cohort}-qa.job'
            if marker.is_file():
                value = json.loads(marker.read_bytes())
                assert value['manifest_sha256'] == digest
            else:
                command = ['sbatch', '--parsable', '--gres=none', f'--output={production}/audit-{cohort}-%j.json',
                           f'--error={production}/audit-{cohort}-%j.err', str(RUNTIME/'verify_vpp2.sbatch'), str(RUN),
                           '--manifest', str(manifest), '--full-decode', 'all']
                job = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip().split(';')[0]
                assert job.isdecimal()
                value = dict(job=job, stage='cpu_audit', manifest_sha256=digest,
                             as_of=datetime.now().astimezone().isoformat(timespec='seconds'))
                with marker.open('x') as stream:
                    json.dump(value, stream, indent=2)
            result[cohort] = value
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Pause and resume only this campaign's queued archive workers."""

import argparse
from datetime import datetime
import fcntl
import getpass
import json
from pathlib import Path
import subprocess


RUN = Path('/shared/public/hehexie/Sim/runs/vpp2-e50-kong-20261126/production')


def state(array):
    cmd = ['squeue', '-r', '-h', '-j', array, '-o', '%i|%T|%R|%u']
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    entries = []
    for line in result.stdout.splitlines():
        job, status, reason, user = line.split('|')
        parent, _, index = job.partition('_')
        assert parent == array and index.isdecimal() and user == getpass.getuser()
        entries.append(dict(job=job, status=status, reason=reason))
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'hold', 'release'))
    args = parser.parse_args()
    marker = json.loads((RUN / 'archive-main.job').read_bytes())
    array = marker['job']
    assert array.isdecimal() and marker['indices'] == '1-25'
    with (RUN / 'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = state(array)
        queued = [entry for entry in previous if entry['status'] == 'PENDING']
        queued = [entry['job'] for entry in queued if (entry['reason'] == '(JobHeldUser)') == (args.action == 'release')]
        changed = []
        if args.action != 'status' and queued:
            command = ['scontrol', args.action, ','.join(queued)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            changed = queued
        current = state(array)
        record = dict(as_of=datetime.now().astimezone().isoformat(timespec='seconds'), action=args.action,
                      array=array, changed=changed, active=[entry for entry in current if entry['status'] != 'PENDING'],
                      held=sum(entry['reason'] == '(JobHeldUser)' for entry in current),
                      pending=sum(entry['status'] == 'PENDING' for entry in current))
        if args.action != 'status':
            with (RUN / 'archive-intake.jsonl').open('a') as log:
                log.write(json.dumps(record) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()

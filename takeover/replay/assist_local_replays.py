"""Use the workstation for a bounded suffix of the open Slurm replay queue."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

from watch_replay import SSH, RUN
from gather_replays import KEY, MOTION, MOTION_ALTERNATES, PRIMARY

REMOTE_COMMIT = r'''
import fcntl, hashlib, json, re, sys
from pathlib import Path
root = Path('/shared/public/hehexie/Sim/runs/repair-1126')
identity, profile = sys.argv[1:]
assert re.fullmatch(r'[a-f0-9]{64}', identity)
assert re.fullmatch(r'dlaa_after_restore(?:_motion(?:_earlier|_exact)?)?', profile)
final = root/'results'/profile/identity
staging = 'workstation-incoming' if profile == 'dlaa_after_restore' else f'workstation-incoming-{profile}'
incoming = root/staging/identity
assert incoming.resolve(strict=True) == incoming and final.resolve() == final
final.mkdir(parents=True, exist_ok=True)
with (final/'.replay.lock').open('a') as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('Cluster worker is already processing', identity)
        raise SystemExit(0)
    if (final/'rerender.json').is_file():
        print('Cluster already sealed', identity)
        raise SystemExit(0)
    outer = json.loads((incoming/'rerender.json').read_bytes())
    inner_path = incoming/outer['result']
    assert inner_path.resolve(strict=True).is_relative_to(incoming)
    inner = json.loads(inner_path.read_bytes())
    assert outer['id'] == inner['id'] == identity and outer['real_success'] == inner['real_success']
    assert inner['render']['profile'] == profile
    for name, expected in json.loads((incoming/'workstation-manifest.json').read_bytes()).items():
        path = incoming/name
        assert path.resolve(strict=True) == path and path.is_relative_to(incoming)
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == expected, name
    suffix = final/'root'
    assert suffix.resolve() == suffix
    if suffix.exists():
        archive = final/'cluster-partial-before-workstation'
        assert not archive.exists() and archive.resolve() == archive
        suffix.rename(archive)
    (incoming/'root').rename(suffix)
    (incoming/'workstation-manifest.json').rename(final/'workstation-manifest.json')
    (incoming/'rerender.json').rename(final/'rerender.json')
    print('Sealed workstation replay on Slurm', identity)
'''


def upload(case, identity, profile=PRIMARY):
    if KEY.fullmatch(identity) is None or profile not in (PRIMARY, MOTION, *MOTION_ALTERNATES):
        raise ValueError('Unexpected replay upload identity or profile')

    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()

    manifest_path = case / 'workstation-manifest.json'
    manifest = {str(p.relative_to(case)): digest(p) for p in sorted(case.rglob('*'))
                if p.is_file() and not p.is_symlink() and p != manifest_path}
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    staging = 'workstation-incoming' if profile == PRIMARY else f'workstation-incoming-{profile}'
    temporary = f'{RUN}/{staging}/{identity}'
    subprocess.run(SSH + [f'umask 077; mkdir -p -- {temporary}'], check=True, timeout=30)
    subprocess.run(['rsync', '-rt', '--omit-dir-times', '--chmod=F600,D700', '--ignore-times',
                    '--partial-dir=.rsync-partial', '--timeout=120', '-e', shlex.join(SSH[:-1]),
                    str(case) + '/', f'{SSH[-1]}:{temporary}/'], check=True, timeout=420)
    subprocess.run(SSH + [f'python3 -Bu - {identity} {profile}'], input=REMOTE_COMMIT,
                   text=True, check=True, timeout=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repair', type=Path)
    parser.add_argument('shards', nargs='+', type=int)
    parser.add_argument('--offline', action='store_true',
                        help='Replay the specified tail shards during a login outage and retain local receipts')
    parser.add_argument('--upload-only', action='store_true')
    parser.add_argument('--pending-array', type=int, default=32499)
    args = parser.parse_args()
    repair = args.repair.resolve(strict=True)
    global SSH
    SSH = [*SSH[:-1], '-o', f'ControlPath={repair}/checks/ssh/cluster', SSH[-1]]
    lock_name = 'local-assist-upload.lock' if args.upload_only else 'local-assist.lock'
    with (repair/'checks'/lock_name).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for shard in args.shards:
            for identity in (repair/'queue'/f'{shard}.list').read_text().splitlines():
                if not re.fullmatch(r'[a-f0-9]{64}', identity):
                    raise ValueError(f'Malformed source ID {identity!r}')
                state = json.loads((repair/'checks/replay-progress.json').read_bytes())
                if identity not in state['missing_by_shard'].get(str(shard), []):
                    continue
                case = repair/'local-validated'/'results'/PRIMARY/identity
                if not (case/'rerender.json').is_file():
                    if args.upload_only:
                        continue
                    if not args.offline:
                        command = f'squeue -j {args.pending_array}_{shard} -r -h -o "%i %T"'
                        listing = subprocess.run(SSH + [command], capture_output=True, text=True, timeout=30)
                        if listing.returncode and 'Invalid job id' not in listing.stderr:
                            print('Could not check the allocation for shard', shard, flush=True)
                            break
                        status = dict(line.split() for line in listing.stdout.splitlines())
                        if status and status.get(f'{args.pending_array}_{shard}') != 'PENDING':
                            print('Leave shard', shard, 'with its Slurm worker', flush=True)
                            break
                    result = subprocess.run(['nice','-n','7','bash',str(repair/'run_local_case.sh'),identity,PRIMARY],
                                            check=False)
                    if result.returncode or not (case/'rerender.json').is_file():
                        print('The central queue will retry the local launch that did not close:', identity, flush=True)
                        continue
                if args.offline:
                    continue
                try:
                    upload(case, identity)
                except (OSError, subprocess.SubprocessError) as error:
                    print('Workstation replay is sealed locally; cluster copy pending:', identity, error, flush=True)
                    continue


if __name__ == '__main__':
    main()

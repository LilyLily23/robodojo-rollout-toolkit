#!/usr/bin/env python3
"""Merge independently verified workstation fold cells into the Slurm-based campaign."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile


CAMPAIGN = Path('/shared/public/hehexie/Sim/runs/pi05-probe-20261201')
ROUNDS = {'round-03', 'round-04'}


def receipt(root, identity):
    round_name, relative = identity.split('/', 1)
    return root / '.raw-sync' / round_name / 'cells' / (relative + '.json')


def verified_receipts(source):
    for name in sorted(ROUNDS):
        root = source / '.raw-sync' / name / 'cells' / 'fold_clothes'
        for path in sorted(root.glob('selector*/layout*.json')):
            record = json.loads(path.read_bytes())
            identity = f'{name}/fold_clothes/{path.parent.name}/{path.stem}'
            if identity != record['id'] or record['dataset'] != CAMPAIGN.name:
                raise ValueError(f'Unexpected completed fold record {path}')
            yield identity, path, record


def sender(local):
    ssh = ['ssh', '-T', '-p', '65301', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
           '-o', 'ConnectTimeout=9', '-o', 'ServerAliveInterval=9', '-o', 'ServerAliveCountMax=2']
    host = 'hehexie@112.49.20.163'
    incoming = CAMPAIGN / 'imports/workstation'
    remote_script = CAMPAIGN / 'tools/capture-v6/launcher/merge_workstation.py'
    subprocess.run([*ssh, host, f'mkdir -p {incoming}/raw && test -f {remote_script}'], check=True)
    rows = list(verified_receipts(local))
    existing = subprocess.check_output([*ssh, host, f'python3 -Bu {remote_script} have'], text=True).splitlines()
    done = {name for name in existing if name}
    pending = [(identity, location, value) for identity, location, value in rows if identity not in done]
    if not pending:
        print(f'Workstation fold cells visible on Slurm: {len(done)}', flush=True)
        return
    files = []
    for key, path, value in pending:
        files.extend(f'raw/{key}/{rel}' for rel in value['files'])
        files.append(path.relative_to(local).as_posix())
    rsync = ['rsync', '-rt', '-s', '--from0', '--files-from=-', '--partial-dir=.rsync-partial', '--timeout=240',
             '-e', ' '.join(ssh), str(local) + '/', f'{host}:{incoming}/']
    subprocess.run(rsync, input=b''.join(name.encode() + b'\0' for name in files), check=True)
    subprocess.run([*ssh, host, f'python3 -Bu {remote_script} import'], check=True)


def get_sha(file):
    with file.open('rb') as data:
        return file_digest(data, 'sha256').hexdigest()


def install(identity, location, record):
    source = CAMPAIGN / 'imports/workstation' / 'raw' / identity
    target = CAMPAIGN / 'raw' / identity
    lock = CAMPAIGN / '.locks' / (identity + '.lock')
    dest_receipt = receipt(CAMPAIGN, identity)
    wanted = record['files']
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        check = target if target.is_dir() else source
        if check.resolve(strict=True) != check or target.resolve() != target:
            raise ValueError(f'Invalid merge directories for {identity}')
        items = {p.relative_to(check).as_posix(): p for p in check.rglob('*') if p.is_file()}
        if set(items) != set(wanted) or any(p.resolve(strict=True) != p for p in items.values()):
            raise ValueError(f'Unexpected file set in {check}')
        for rel, path in items.items():
            if path.stat().st_size != wanted[rel]['bytes'] or get_sha(path) != wanted[rel]['sha256']:
                raise ValueError(f'Bad SHA-256 for {path}')
        episode = json.loads((check / 'episode.json').read_bytes())
        if (episode['raw_rollout']['episode_id'] != identity or episode['raw_rollout']['sim_version'] != '5.1.0.0'
                or episode['raw_rollout']['policy_seed'] != record['policy_seed']):
            raise ValueError(f'Unexpected fold simulator provenance in {check}')
        target.parent.mkdir(parents=True, exist_ok=True)
        dest_receipt.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            source.rename(target)
        with NamedTemporaryFile(dir=dest_receipt.parent, prefix='.fold-receipt-', delete=False) as stream:
            stream.write(location.read_bytes())
            temp = Path(stream.name)
        temp.replace(dest_receipt)
        print(f'Imported and verified {identity}', flush=True)


def receiver(action):
    if CAMPAIGN.resolve(strict=True) != CAMPAIGN:
        raise ValueError('Wrong source campaign location')
    if action == 'have':
        print('\n'.join(identity for identity, _, _ in verified_receipts(CAMPAIGN)
                        if (CAMPAIGN / 'raw' / identity / 'episode.json').is_file()))
    else:
        incoming = CAMPAIGN / 'imports/workstation'
        records = [(identity, path, record) for identity, path, record in verified_receipts(incoming)
                   if not receipt(CAMPAIGN, identity).is_file()]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda args: install(*args), records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('send', 'import', 'have'))
    parser.add_argument('--local', type=Path)
    args = parser.parse_args()
    if args.action == 'send':
        sender(args.local.resolve(strict=True))
    else:
        receiver(args.action)


if __name__ == '__main__':
    main()

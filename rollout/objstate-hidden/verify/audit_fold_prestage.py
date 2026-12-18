#!/usr/bin/env python3
"""Verify a fully transferred batch of fold_clothes against workstation receipts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shlex
import subprocess
import sys


A100 = Path('/mnt/public/hhx/Sim/delivery_20261201/raw')
SSH = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
       '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2', 'dev113']


def cell_names(tree):
    return {path.parent.relative_to(tree).as_posix() for path in tree.glob('selector*/layout*/episode.json')}


def verify_cell(tree, key, expected):
    folder = tree / key
    if folder.resolve(strict=True) != folder:
        raise ValueError(f'Unexpected cell path {folder}')
    files = {path.relative_to(folder).as_posix(): path for path in folder.rglob('*') if path.is_file()}
    if files.keys() != expected.keys():
        raise ValueError(f'File set differs from receipt for {folder}')
    for relative, path in files.items():
        metadata = expected[relative]
        if path.resolve(strict=True) != path or path.stat().st_size != metadata['bytes']:
            raise ValueError(f'Unexpected path or file size for {path}')
        with path.open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != metadata['sha256']:
                raise ValueError(f'SHA-256 differs from receipt for {path}')
    return len(files), sum(item['bytes'] for item in expected.values())


def verify_tree(tree, records):
    if tree.resolve(strict=True) != tree or cell_names(tree) != records.keys():
        raise ValueError(f'Cell set differs from receipts for {tree}')
    with ThreadPoolExecutor(max_workers=2) as pool:
        counts = list(pool.map(lambda item: verify_cell(tree, *item), records.items()))
    return {'cells': len(counts), 'files': sum(files for files, _ in counts),
            'bytes': sum(size for _, size in counts)}


def audit(round_name, count):
    work = Path(__file__).resolve().parents[1]
    stage = Path(f'.incoming-{round_name}') / 'fold_clothes'
    local = work.parents[1] / 'delivery_20261201/raw' / stage
    names = cell_names(local)
    if len(names) != count:
        raise ValueError(f'Local staged cell count {len(names)} differs from completed transfer count {count}')
    receipt_root = work / 'workstation/pi05-probe-20261201/.raw-sync' / round_name / 'cells/fold_clothes'
    records = {}
    for name in sorted(names):
        receipt = json.loads((receipt_root / f'{name}.json').read_bytes())
        if receipt['id'] != f'{round_name}/fold_clothes/{name}':
            raise ValueError(f'Unexpected receipt identity for {name}')
        records[name] = receipt['files']
    payload = json.dumps(records, sort_keys=True).encode()
    command = shlex.join(['python3', '-Bu', '-c', Path(__file__).read_text(), '--receiver', str(A100 / stage)])
    with ThreadPoolExecutor(max_workers=2) as pool:
        checked = pool.submit(verify_tree, local, records)
        mirror = json.loads(subprocess.check_output([*SSH, command], input=payload, timeout=180))
        if mirror != checked.result():
            raise ValueError('Local and A100 verification counts differ')
    return {'as_of': datetime.now().astimezone().isoformat(), 'round': round_name, 'task': 'fold_clothes',
            **mirror, 'receipt_set_sha256': sha256(payload).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round', choices=('round-03', 'round-04'))
    parser.add_argument('--count', type=int, choices=range(1, 166), metavar='CELLS')
    parser.add_argument('--receiver', type=Path, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.receiver is not None:
        result = verify_tree(arguments.receiver, json.load(sys.stdin))
    else:
        if arguments.round is None or arguments.count is None:
            parser.error('--round and --count are required')
        result = audit(arguments.round, arguments.count)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()

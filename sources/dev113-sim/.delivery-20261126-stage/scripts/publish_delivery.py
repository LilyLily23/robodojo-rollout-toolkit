#!/usr/bin/env python3
"""Verify a complete curated bundle, then rename the legacy delivery in place."""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
from stat import S_IMODE

from stage_bundle import hash_file, matches, rows


BASES = (Path('/media/star/Work/Sim'), Path('/mnt/public/hhx/Sim'))
DATA = Path('data/valid_takeovers')
DOCUMENT = Path('DELIVERY_20261126.md')
OLD = 'delivery_20261118'
NEW = 'delivery_20261126'


def signature(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, S_IMODE(info.st_mode)]


def choose_root(base, stage):
    if base not in BASES or base.resolve(strict=True) != base:
        raise ValueError(f'Unexpected delivery parent {base}')
    if stage != base / '.delivery-20261126-stage' or stage.resolve(strict=True) != stage:
        raise ValueError(f'Unexpected assembly directory {stage}')
    return base / OLD, base / NEW, stage / 'bundle'


def verify(plan, root, receipt):
    counts = {}
    total = 0
    for row in rows(plan):
        name = row['relative']
        path = root / name
        if path.resolve(strict=True) != path or not matches(path, row):
            raise ValueError(f'File differs from sealed delivery plan: {name}')
        sig = signature(path)
        if sig[-1] & 0o444 != 0o444:
            raise ValueError(f'Delivery file is not readable: {name}')
        counts[name] = sig
        total += row['bytes']
    actual = {p.relative_to(root).as_posix() for p in (root / DATA).rglob('*') if p.is_file() or p.is_symlink()}
    actual.add(DOCUMENT.as_posix())
    if actual != counts.keys():
        raise ValueError(f'Files outside the sealed set: {sorted(actual - counts.keys())[:10]}')
    value = {'as_of': datetime.now().astimezone().isoformat(timespec='seconds'), 'plan_sha256': hash_file(plan),
             'files': len(counts), 'bytes': total, 'stat': counts}
    receipt.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({name: value[name] for name in ('as_of', 'plan_sha256', 'files', 'bytes')}, indent=2), flush=True)


def verify_receipt(plan, root, receipt):
    value = json.loads(receipt.read_bytes())
    if value['plan_sha256'] != hash_file(plan):
        raise ValueError('Verification receipt applies to a different plan')
    for relative, expected in value['stat'].items():
        path = root / relative
        if path.resolve(strict=True) != path or signature(path) != expected:
            raise ValueError(f'File changed since SHA256 verification: {relative}')
    return value


def publish(plan, old, new, bundle, receipt):
    if new.is_dir() and old.is_symlink() and old.readlink() == Path(new.name):
        verify_receipt(plan, new, receipt)
        print(f'Already published {new}', flush=True)
        return
    if new.exists() or new.is_symlink():
        raise ValueError(f'Publish path is occupied: {new}')
    if old.resolve(strict=True) != old or not old.is_dir():
        raise ValueError(f'Expected the existing delivery directory at {old}')
    if bundle.resolve(strict=True) != bundle or (old / 'data').resolve(strict=True) != old / 'data':
        raise ValueError('A destination directory is a symbolic link')
    verify_receipt(plan, bundle, receipt)
    for relative in (DATA, DOCUMENT):
        dst = old / relative
        src = bundle / relative
        if dst.resolve() != dst or dst.exists() or dst.is_symlink() or src.resolve(strict=True) != src:
            raise ValueError(f'Cannot safely attach {relative}')
    (bundle / DATA).rename(old / DATA)
    try:
        (bundle / DOCUMENT).rename(old / DOCUMENT)
    except OSError:
        (old / DATA).rename(bundle / DATA)
        raise
    try:
        old.rename(new)
    except OSError:
        (old / DOCUMENT).rename(bundle / DOCUMENT)
        (old / DATA).rename(bundle / DATA)
        raise
    try:
        old.symlink_to(new.name, target_is_directory=True)
    except OSError:
        new.rename(old)
        (old / DOCUMENT).rename(bundle / DOCUMENT)
        (old / DATA).rename(bundle / DATA)
        raise
    verify_receipt(plan, new, receipt)
    print(f'Published {new}; alias {old.name} -> {new.name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify', 'publish', 'check-published'))
    parser.add_argument('base', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    base = args.base
    stage = base / '.delivery-20261126-stage'
    old, new, bundle = choose_root(base, stage)
    receipt = stage / 'bundle-verified.json'
    with (stage / 'publish.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if args.action == 'verify':
            verify(args.plan, bundle, receipt)
        elif args.action == 'publish':
            if (stage / 'publish.hold.json').is_file():
                raise RuntimeError('The user has held the 1126 release pending rerun and visual acceptance')
            publish(args.plan, old, new, bundle, receipt)
        else:
            assert new.is_dir() and old.is_symlink() and old.resolve(strict=True) == new
            result = verify_receipt(args.plan, new, receipt)
            print(json.dumps({name: result[name] for name in ('plan_sha256', 'files', 'bytes')}, indent=2))


if __name__ == '__main__':
    main()

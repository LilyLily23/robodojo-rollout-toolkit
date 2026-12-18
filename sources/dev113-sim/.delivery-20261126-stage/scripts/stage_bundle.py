#!/usr/bin/env python3
"""Stage verified copies of curated delivery files and list missing inputs."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat


def hash_file(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def rows(plan):
    paths = set()
    with plan.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            rel = PurePosixPath(row['relative'])
            if rel.is_absolute() or '..' in rel.parts or rel.as_posix() in paths:
                raise ValueError(f'Invalid or duplicate destination {rel}')
            if not (rel.parts[:2] == ('data', 'valid_takeovers') or rel.as_posix() == 'DELIVERY_20261126.md'):
                raise ValueError(f'Delivery path outside the curated tree: {rel}')
            if len(row['sha256']) != 64 or row['bytes'] < 1:
                raise ValueError(f'Bad source fingerprint: {rel}')
            paths.add(rel.as_posix())
            yield row


def matches(path, row):
    return (not path.is_symlink() and path.is_file() and path.stat().st_size == row['bytes']
            and hash_file(path) == row['sha256'])


def link_verified(candidate, destination):
    if stat.S_IMODE(candidate.stat().st_mode) & 0o444 == 0o444:
        try:
            os.link(candidate, destination)
            return
        except OSError:
            pass
    with destination.open('xb') as stream, candidate.open('rb') as source:
        shutil.copyfileobj(source, stream, length=2**21)
    destination.chmod(0o644)


def stage(plan, output, host, missing):
    counts = Counter()
    remaining = []
    for row in rows(plan):
        rel = row['relative']
        destination = output / rel
        if matches(destination, row):
            counts['already_staged'] += 1
            continue
        if destination.exists() or destination.is_symlink():
            raise ValueError(f'Conflicting staged file: {destination}')
        for name in row.get('candidates', {}).get(host, []):
            path = Path(name)
            if matches(path, row):
                destination.parent.mkdir(parents=True, exist_ok=True)
                link_verified(path, destination)
                counts['verified_reuse'] += 1
                break
        else:
            counts['missing'] += 1
            counts['missing_bytes'] += row['bytes']
            remaining.append(row)
    with missing.open('w', encoding='utf-8') as stream:
        for row in remaining:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    print(json.dumps(dict(counts), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--host', required=True, choices=('local', 'a100'))
    parser.add_argument('--missing', type=Path, required=True)
    args = parser.parse_args()
    stage(args.plan, args.output, args.host, args.missing)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Verify a clean takeover bundle and publish it under the chosen delivery root."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile


DELIVERY = 'delivery_20261201'
STAGE = '.delivery-20261201-stage'
PARTS = {'human', 'vla', 'cap'}
MANIFEST = 'TAKEOVER_SHA256SUMS'
BASES = {Path('/media/star/Work/Sim'), Path('/mnt/public/hhx/Sim')}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def real_dir(path):
    return path.is_dir() and path.resolve(strict=True) == path


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def inventory(root):
    require(real_dir(root) and real_dir(root / 'arm4'), f'Invalid delivery directory {root}')
    require({p.name for p in (root / 'arm4').iterdir()} == PARTS, 'Expected the three accepted takeover datasets')
    files = sorted((root / 'arm4').rglob('*'))
    require(all(not p.is_symlink() and (p.is_file() or p.is_dir()) for p in files), 'Takeover tree has unexpected objects')
    own = [root / 'README.md', root / 'TAKEOVER_DATASETS.json']
    require(all(p.is_file() and not p.is_symlink() for p in own), 'Delivery metadata is missing')
    return sorted(p.relative_to(root).as_posix() for p in own + [p for p in files if p.is_file()])


def file_hashes(root, files):
    with ThreadPoolExecutor(max_workers=6) as workers:
        yield from workers.map(lambda name: sha(root / name), files)


def atomic_text(path, text):
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, prefix='.seal-', delete=False) as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temp = Path(stream.name)
    temp.chmod(0o644)
    temp.replace(path)
    sync_directory(path.parent)


def seal(root):
    require({p.name for p in root.iterdir()} <= {'README.md', 'TAKEOVER_DATASETS.json', 'arm4', MANIFEST} and
            not (root / MANIFEST).is_symlink(), 'Unexpected root files before sealing')
    files = inventory(root)
    checksums = [f'{digest}  {name}\n' for name, digest in zip(files, file_hashes(root, files))]
    atomic_text(root / MANIFEST, ''.join(checksums))


def verify(root, expect):
    manifest = root / MANIFEST
    require(manifest.is_file() and not manifest.is_symlink(), f'Missing {MANIFEST}')
    raw = manifest.read_bytes()
    from hashlib import sha256

    seal_hash = sha256(raw).hexdigest()
    require(expect is None or expect == seal_hash, 'Takeover manifest differs from the expected hash')
    listing = {}
    for line in raw.decode().splitlines():
        digest, sep, name = line.partition('  ')
        relative = PurePosixPath(name)
        require(sep and re.fullmatch('[a-f0-9]{64}', digest) and name not in listing and not relative.is_absolute()
                and relative.as_posix() == name and '..' not in relative.parts, f'Invalid seal row for {name}')
        listing[name] = digest
    actual = inventory(root)
    require(set(actual) == set(listing), 'The takeover file set differs from the manifest')
    for name, digest in zip(actual, file_hashes(root, actual)):
        require(digest == listing[name], f'SHA-256 mismatch for {name}')
    require(manifest.read_bytes() == raw, 'Manifest changed during verification')
    datasets = json.loads((root / 'TAKEOVER_DATASETS.json').read_bytes())
    require(set(datasets['datasets']) == PARTS, 'Unexpected takeover inventory')
    return {'takeover_sha256': seal_hash, 'files': len(actual), 'episodes': {name: datasets['datasets'][name]['episodes'] for name in sorted(PARTS)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('seal', 'verify', 'publish'))
    parser.add_argument('base', type=Path)
    parser.add_argument('--expected')
    args = parser.parse_args()
    base = args.base.absolute()
    require(base in BASES and real_dir(base), f'Unexpected delivery base {base}')
    stage = base / STAGE
    require(real_dir(stage) and not (stage / 'publish.lock').is_symlink(), f'Invalid stage {stage}')
    staging = stage / 'bundle'
    final = base / DELIVERY
    with (stage / 'publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.mode == 'seal':
            require(real_dir(staging) and not final.exists() and not final.is_symlink(), 'Expected an unpublished staging bundle')
            seal(staging)
            return
        root = final if final.exists() else staging
        require(real_dir(root) and not final.is_symlink(), f'Invalid delivery {root}')
        receipt = verify(root, args.expected)
        if args.mode == 'publish' and root == staging:
            require(args.expected is not None and staging.resolve(strict=True) == staging and final.resolve() == final
                    and not final.exists(), 'Publish requires a matching verified seal and vacant delivery path')
            staging.rename(final)
            sync_directory(base)
            sync_directory(stage)
        print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()

"""Verify and publish a complete CAP replay edition alongside its source."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re

from cap_verify_receipt import digest, require

EDITION = 'full_with_state_replay_20261126'
INCOMING = f'.{EDITION}.incoming'
TASK_COUNTS = {'tower': 175, 'fold_clothes': 69, 'liquid': 128, 'bottles': 56, 'stack_bowls': 40, 'mahjong': 133}


def sync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def verify_manifest(root, expected_manifest=None):
    root = root.absolute()
    require(root.resolve(strict=True) == root and root.is_dir(), 'CAP release must be an ordinary directory')
    sums = root / 'SHA256SUMS'
    require(sums.is_file() and not sums.is_symlink(), 'Missing SHA256SUMS')
    manifest = sums.read_bytes()
    manifest_sha = sha256(manifest).hexdigest()
    require(expected_manifest is None or manifest_sha == expected_manifest, 'CAP release manifest hashes differ')
    files = {}
    for line in manifest.decode().splitlines():
        digest_text, sep, name = line.partition('  ')
        relative = PurePosixPath(name)
        require(sep and re.fullmatch(r'[a-f0-9]{64}', digest_text) and relative.as_posix() == name
                and not relative.is_absolute() and '..' not in relative.parts and name != sums.name and name not in files,
                f'Invalid or duplicate file manifest item {name}')
        path = root / name
        require(path.resolve(strict=True) == path and path.is_file() and path != root, f'Invalid release file {name}')
        require(digest(path) == digest_text, f'CAP release file SHA mismatch: {name}')
        files[name] = digest_text
    actual = set()
    for path in root.rglob('*'):
        require(not path.is_symlink() and (path.is_file() or path.is_dir()), f'Unexpected filesystem entry {path}')
        if path.is_file() and path != sums:
            actual.add(path.relative_to(root).as_posix())
    require(set(files) == actual, 'The published CAP file set differs from the manifest')
    return manifest_sha, files


def verify_release(root, inventory_sha, expected_manifest=None):
    root = root.absolute()
    manifest_sha, files = verify_manifest(root, expected_manifest)
    delivery = json.loads((root / 'CAP_REPLAY_DELIVERY.json').read_bytes())
    require(delivery['kind'] == 'full' and delivery['cohort_size'] == 601,
            'CAP publication requires the full original cohort')
    require(delivery['input_metadata_sha256'] == inventory_sha and
            delivery['source_dataset'] == '/mnt/public/CAP-20261124/lerobot/full_with_state_v2', 'Unexpected CAP source')
    rows = list(map(json.loads, (root / 'CAP_REPLAY_OUTCOMES.jsonl').read_bytes().splitlines()))
    require(len(rows) == len({row['case'] for row in rows}) == 601, 'Incomplete or duplicated terminal case decisions')
    outcome = Counter(row['outcome'] for row in rows)
    require(set(outcome) <= {'accepted', 'rejected'} and outcome == delivery['outcomes'], 'Unresolved CAP case decisions')
    totals = Counter(row['cap_folder'] for row in rows)
    accepted = Counter(row['cap_folder'] for row in rows if row['outcome'] == 'accepted')
    admitted = {key: val['episodes'] for key, val in delivery['datasets'].items()}
    require(totals == TASK_COUNTS and all(admitted.get(key, 0) == accepted[key] for key in TASK_COUNTS)
            and set(admitted) <= set(TASK_COUNTS), 'CAP task counts differ from decisions')
    for key, count in admitted.items():
        if count == 0:
            continue
        index = json.loads((root / key / 'CAP_EPISODES.json').read_bytes())
        valid = {row['case'] for row in rows if row['cap_folder'] == key and row['outcome'] == 'accepted'}
        require(len(index) == count and {row['case'] for row in index} == valid
                and [row['episode_index'] for row in index] == list(range(count)), f'{key} CAP index differs from decisions')
    return {'root': str(root), 'sha256': manifest_sha, 'files': len(files), 'input_metadata_sha256': inventory_sha,
            'source_cases': len(rows), 'episodes': admitted, 'decisions': dict(outcome)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Verified CAP edition or its designated sibling staging tree')
    parser.add_argument('--inventory-sha', required=True)
    parser.add_argument('--manifest-sha')
    parser.add_argument('--publish', action='store_true', help='Atomically rename the fully verified staging edition')
    args = parser.parse_args()
    root = args.root.absolute()
    if args.publish:
        require(root.name == INCOMING and root.resolve() == root, 'Use the designated CAP sibling staging directory')
        target = root.with_name(EDITION)
        require(target.resolve() == target, 'Unexpected CAP edition path')
        if target.exists():
            require(args.manifest_sha is not None, 'Existing CAP edition requires the same manifest digest')
            result = verify_release(target, args.inventory_sha, args.manifest_sha)
        else:
            result = verify_release(root, args.inventory_sha, args.manifest_sha)
            sync_dir(root)
            require(root.resolve(strict=True) == root and target.resolve() == target and not target.exists(),
                    'CAP publish path changed during verification')
            root.rename(target)
            sync_dir(target.parent)
            result['root'] = str(target)
    else:
        result = verify_release(root, args.inventory_sha, args.manifest_sha)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()

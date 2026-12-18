"""Balance a fixed CAP input inventory across independent Slurm shards."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re

CASE = re.compile(r'clean[12]_[a-z_]+_s[0-9]+_l[0-9]+')


def build(entries, output, limit):
    inputs = (entries / 'inputs.jsonl').read_bytes()
    rows = [json.loads(line) for line in inputs.splitlines()]
    if not rows or len({row['case'] for row in rows}) != len(rows):
        raise ValueError('Empty or duplicate CAP replay input inventory')
    bins = [[] for _ in range(ceil(len(rows) / limit))]
    weights = [0] * len(bins)

    def weight(row):
        return 180 + row['terminal_native_step'] + 90 * len(row['boundaries'])

    for row in sorted(rows, key=lambda row: (-weight(row), row['case'])):
        least = min((index for index, group in enumerate(bins) if len(group) < limit), key=weights.__getitem__)
        bins[least].append(row['case'])
        weights[least] += weight(row)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if output.resolve() != output:
        raise ValueError('Unexpected CAP queue directory')
    file_hashes = {}
    for row in rows:
        key = row['case']
        if CASE.fullmatch(key) is None:
            raise ValueError(f'Unexpected CAP case {key}')
        name = f'{key}.json'
        blob = (entries / name).read_bytes()
        if json.loads(blob) != row:
            raise ValueError(f'Per-case bytes differ from frozen inventory: {key}')
        destination = output / name
        if destination.is_file() and destination.read_bytes() != blob:
            raise ValueError(f'CAP queue input unexpectedly changed: {key}')
        if not destination.exists():
            destination.write_bytes(blob)
        file_hashes[name] = sha256(blob).hexdigest()
    for index, keys in enumerate(bins):
        path = output / f'{index}.list'
        text = ''.join(f'{key}\n' for key in keys)
        if path.is_file() and path.read_text() != text:
            raise ValueError(f'CAP shard layout unexpectedly changed: {index}')
        path.write_text(text)
        file_hashes[path.name] = sha256(text.encode()).hexdigest()
    assigned = {key for group in bins for key in group}
    if assigned != {row['case'] for row in rows} or sum(map(len, bins)) != len(rows):
        raise ValueError('Missing or duplicated CAP queue assignment')
    manifest = {'inputs': len(rows), 'input_inventory_sha256': sha256(inputs).hexdigest(),
                'shards': len(bins), 'tasks': dict(Counter(row['task'] for row in rows)),
                'native_actions': sum(row['terminal_native_step'] for row in rows),
                'restore_boundaries': sum(len(row['boundaries']) for row in rows),
                'files': file_hashes}
    (output / 'queue.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('entries', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--rows-per-shard', type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.rows_per_shard <= 10:
        parser.error('Expected one to ten cases per Slurm shard')
    result = build(args.entries.resolve(strict=True), args.output.absolute(), args.rows_per_shard)
    print(json.dumps({key: value for key, value in result.items() if key != 'files'}, ensure_ascii=False))


if __name__ == '__main__':
    main()

"""Verify a closed CAP replay before the worker makes it available for review."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path

CAMERAS = ('head', 'left_wrist', 'right_wrist')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(entry_path, output):
    output = output.resolve(strict=True)
    receipt_path = output / 'receipt.json'
    require(receipt_path.is_file() and not receipt_path.is_symlink(), 'Missing ordinary CAP receipt')
    entry = json.loads(entry_path.read_bytes())
    receipt = json.loads(receipt_path.read_bytes())
    length = entry['terminal_native_step']
    boundaries = [row['step'] for row in entry['boundaries']]
    require(receipt['case'] == entry['case'] and receipt['task'] == entry['task'], 'Mismatched replay identity')
    require(receipt['entry_sha256'] == digest(entry_path) and receipt['actions_sha256'] == entry['actions_sha256'],
            'Mismatched replay input hashes')
    require(receipt['steps'] == receipt['actions'] == length, 'Unexpected replay action count')
    require(receipt['restore_boundaries_before_steps'] == boundaries, 'Missing, extra or shifted restore boundaries')
    require(receipt['frames'] == length + 1, 'Wrong replay frame count')
    require(set(receipt['videos']) == set(receipt['terminal_frames']) == set(CAMERAS), 'Missing camera outputs')
    reward = receipt['real_verdict']
    require(math.isfinite(reward['reward']) and reward['verdict'] in ('pass', 'fail'), 'No same-run final reward')
    expected_success = reward['verdict'] == 'pass' and reward['reward'] > 0.999
    require(receipt['success'] is expected_success, 'Inconsistent reward and success label')
    required = {'trajectory.npz', 'objstate.npz'}
    required.update(receipt['videos'].values())
    required.update(receipt['terminal_frames'].values())
    for step in boundaries:
        required.update(f'boundaries/S{step:06d}-{when}.npz' for when in ('before', 'after'))
    require(required <= set(receipt['files']), 'Missing state or media from verified replay file list')
    for name, info in receipt['files'].items():
        path = output / name
        require(path.resolve(strict=True) == path and path.is_relative_to(output) and path != output
                and path.is_file() and path != receipt_path, f'Unexpected replay file {name}')
        require(path.stat().st_size == info['bytes'] > 0 and digest(path) == info['sha256'],
                f'Incomplete replay file or hash mismatch: {name}')
    return entry, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('entry', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        entry, receipt = verify(args.entry, args.output)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f'CAP receipt unavailable or incomplete: {error}\n')
    print(f"Verified {entry['case']} at step {receipt['steps']} with reward {receipt['real_verdict']['reward']}")


if __name__ == '__main__':
    main()

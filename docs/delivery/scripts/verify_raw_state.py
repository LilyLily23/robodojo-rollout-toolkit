#!/usr/bin/env python3
"""Audit the original r1/r2 NPZ archives, with the sole known defect pinned by hash."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile


TASKS = {'build_tower': 55, 'fold_clothes': 55, 'pour_liquid_into_cup': 55,
         'put_bottles_into_dustbin': 55, 'stack_bowls': 55, 'make_kong': 65}
PINNED_PATH = 'farm_clean_r1/pour_liquid_into_cup/selector2/layout31'
PINNED_SHA = '0ea5f7fbad3009874708bd5a168c85ef34cb73726ab3982edf6ca6bda23bc6d5'


def frame_count(archive, member):
    with archive.open(member) as stream:
        if stream.read(6) != b'\x93NUMPY':
            raise ValueError(f'Invalid NumPy header in {member}')
        major, _ = stream.read(2)
        if major not in (1, 2, 3):
            raise ValueError(f'Unknown NumPy format version {major}')
        length = int.from_bytes(stream.read(2 if major == 1 else 4), 'little')
        if not 0 < length <= 65536:
            raise ValueError(f'Unexpected NumPy header size {length}')
        header = ast.literal_eval(stream.read(length).decode('utf-8' if major == 3 else 'latin1'))
        return header['shape'][0]


def inspect(data, relative):
    cell = data / relative
    if cell.resolve(strict=True) != cell:
        raise ValueError(f'Redirected archive directory: {cell}')
    state = cell / 'objstate.npz'
    trajectory = cell / 'traj.npz'
    meta = cell / 'episode.json'
    for path in (state, trajectory, meta):
        if not path.is_file() or path.resolve(strict=True) != path:
            raise ValueError(f'Missing or redirected file: {path}')
    issues = []
    with ZipFile(state) as archive:
        member = archive.testzip()
        if member is not None:
            with state.open('rb') as stream:
                same_source = file_digest(stream, 'sha256').hexdigest() == PINNED_SHA
            if relative != PINNED_PATH or member != 'rigid_pos.npy' or not same_source:
                raise ValueError(f'Object state CRC failed: {cell}/{member}')
            issues.append({'cell': relative, 'known_corrupt_member': member, 'sha256': PINNED_SHA})
        steps = frame_count(archive, 'step_idx.npy')
    with ZipFile(trajectory) as archive:
        member = archive.testzip()
        if member is not None:
            raise ValueError(f'Trajectory CRC failed: {cell}/{member}')
        actions = frame_count(archive, 'action_left_arm_joint_state.npy')
    if steps < 1 or steps != actions:
        raise ValueError(f'State/action length mismatch: {cell}, {steps} vs {actions}')
    metadata_steps = json.loads(meta.read_bytes())['steps']
    if metadata_steps != steps:
        issues.append({'cell': relative, 'recorded_steps': steps, 'metadata_steps': metadata_steps})
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    data = args.data.resolve(strict=True)
    expected = {f'farm_clean_r{round_number}/{task}/selector{selector}/layout{layout}'
                for round_number in (1, 2) for task, count in TASKS.items()
                for selector in range(3) for layout in range(count)}
    actual = {p.parent.relative_to(data).as_posix()
              for p in data.glob('farm_clean_r[12]/*/selector*/layout*/episode.json')}
    if actual != expected:
        raise ValueError(f'Raw cell set differs, missing={sorted(expected - actual)}, extra={sorted(actual - expected)}')
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        issues = [issue for result in workers.map(lambda path: inspect(data, path), sorted(expected)) for issue in result]
    print(json.dumps({'episodes': len(expected), 'npz_files': len(expected) * 2, 'source_issues': issues},
                     indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

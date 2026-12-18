"""Recheck the sealed source files read by the offline dense replay."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import re

from publish_dense import CAMERAS, ROUNDS, check, check_seals, inspected_path, read_file


def inputs(episode):
    paths = episode['files']
    used = {'traj.npz', 'objstate.npz', 'probe/alignment.jsonl'}
    for camera in CAMERAS:
        candidates = [f'rollout_{camera}_{verdict}.mp4' for verdict in ('success', 'fail')
                      if f'rollout_{camera}_{verdict}.mp4' in paths]
        check(len(candidates) == 1, f"{episode['id']}: expected exactly one sealed video for {camera}")
        used.update(candidates)
    queries = {f'probe/hidden/query-{i:06d}/arrays.npz' for i in range(episode['queries'])}
    observed = {p for p in paths if re.fullmatch(r'probe/hidden/query-\d{6}/arrays\.npz', p)}
    check(queries == observed and used <= paths.keys(), f"{episode['id']}: sealed replay inputs missing")
    return [(name, paths[name]) for name in sorted(used | queries)]


def audit_episode(raw_root, episode):
    root = raw_root / episode['id']
    totals = Counter(episodes=1)
    for name, expected in inputs(episode):
        path = inspected_path(root / name)
        _, actual, _ = read_file(path)
        check(actual == expected, f'{path}: replay source file differs from original seal')
        totals.update(files=1, bytes=actual['bytes'])
    return totals


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--episode', action='append')
    args = parser.parse_args()
    check(1 <= args.workers <= 16, 'Invalid worker count')
    raw = inspected_path(args.raw_root)
    report = {'original_round_seals': {}, 'rounds': {}, 'complete_coverage': args.episode is None}
    selected = set(args.episode or ())
    checked_ids = set()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in ROUNDS:
            episodes, seal = check_seals(raw, name)
            report['original_round_seals'][name] = seal
            rows = [episode for key, episode in episodes.items() if not selected or key in selected]
            checked_ids.update(row['id'] for row in rows)
            report['rounds'][name] = dict(sum(pool.map(lambda ep: audit_episode(raw, ep), rows), Counter()))
    check(checked_ids == selected if selected else len(checked_ids) == 2040, 'Requested episode grid mismatch')
    report['checked_at'] = datetime.now().astimezone().isoformat()
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()

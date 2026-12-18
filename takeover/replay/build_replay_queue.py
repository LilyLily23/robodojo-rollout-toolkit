"""Build an exact-source replay queue from the frozen pre-repair delivery."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def clone(source, target, expected):
    if digest(source) != expected:
        raise ValueError(f'Frozen input differs from its verified SHA-256: {source}')
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f'Existing staged replay input differs: {target}')
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('--shards', type=int, default=100)
    args = parser.parse_args()
    stage = args.stage.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    input_dir = out / 'inputs'
    input_dir.mkdir(exist_ok=True)
    root = stage / 'bundle'
    candidates = [json.loads(line) for line in (stage / 'catalog/accepted.jsonl').read_text().splitlines()]
    if len({r['id'] for r in candidates}) != len(candidates) or len(candidates) != 720:
        raise ValueError('Unexpected source identities in the baseline')
    entries = []
    for row in candidates:
        key = row['id']
        files = row['files']
        source = row['source_files']
        ep = json.loads((root / files['episode']['relative_dest']).read_bytes())
        limit = int(ep['L'])
        recorded = int(row['switch_step'])
        anchor = int(ep['restore_report']['anchor_plan']['anchor_step'])
        # The original t0 jobs restored the first available physical sample.
        switch = max(recorded, anchor) if recorded == 0 else recorded
        horizon = min(int(row['suffix_steps']), limit)
        if not 0 < anchor <= switch or not 0 < horizon <= limit:
            raise ValueError(f'Non-replayable historical parameters: {key}')
        suffix_name = f'{key}.npz'
        clone(root / files['suffix']['relative_dest'], input_dir / suffix_name, files['suffix']['sha256'])
        if source['host'] == 'slurm':
            traj, obj = source['traj'], source['objstate']
        elif source['host'] == 'a100':
            traj, obj = (str(args.run / 'inputs' / f'{key}-{name}.npz') for name in ('traj', 'objstate'))
            for name, sha in (('traj', key), ('objstate', row['source_objstate_sha256'])):
                clone(root / row['source_relative_dir'] / f'{name}.npz', input_dir / f'{key}-{name}.npz', sha)
        else:
            raise ValueError(f'Unexpected source host {source["host"]!r}')
        entry = dict(id=key, task=row['task'], policy=row['expert'], **{'pass': row['round']},
                     selector=row['selector'], layout=row['layout'], t=float(Path(row['relative_dir']).name[1:]),
                     attempt=row['winning_attempt'], npz=str(args.run / 'inputs' / suffix_name), traj=traj, objstate=obj,
                     switch_step=switch, requested_switch_step=recorded, L=limit, anchor_step=anchor,
                     suffix_steps=horizon, replay_original_steps=row['suffix_steps'],
                     rel=row.get('legacy_relative_dir') or row['relative_dir'], source_traj_sha256=key,
                     source_objstate_sha256=row['source_objstate_sha256'], source_suffix_sha256=files['suffix']['sha256'])
        (out / f'{key}.json').write_text(json.dumps(entry, separators=(',', ':')) + '\n')
        entries.append(entry)
    groups = [[] for _ in range(args.shards)]
    costs = [0] * args.shards
    for x in sorted(entries, key=lambda r: (-r['suffix_steps'], r['task'], r['id'])):
        i = min(range(args.shards), key=costs.__getitem__)
        groups[i].append(x['id'])
        costs[i] += 260 + x['suffix_steps']
    for i, group in enumerate(groups):
        if not group:
            raise ValueError('Empty replay shard')
        (out / f'{i}.list').write_text('\n'.join(group) + '\n')
    report = {'sources': len(entries), 'by_task': Counter(r['task'] for r in entries),
              't0_actual_step_1': [r['id'] for r in entries if r['requested_switch_step'] == 0],
              'limited_original_suffix': [r['id'] for r in entries if r['suffix_steps'] < r['replay_original_steps']],
              'shards': args.shards, 'max_cells_per_shard': max(map(len, groups)),
              'paths': sum(path.stat().st_size for path in input_dir.iterdir())}
    (out / 'queue-summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

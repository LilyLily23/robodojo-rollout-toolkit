"""Prepare a target-local copy of an archived DAgger index."""

from pathlib import Path
import json
import os

root = Path('/shared/public/hehexie/Sim')
old_prefix = '/mnt/public/hhx/Sim/'
source = root / 'v2/dagger_v1/dataset_v1/index.jsonl'
target = source.with_name('index.new-cluster.jsonl')
rows = []
missing = set()
with source.open() as stream:
    for row in stream:
        data = json.loads(row)
        relative = Path(data['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Unexpected training sample path: {relative}')
        if not (source.parent / relative).is_dir():
            missing.add(str(source.parent / relative))
        path = data.get('traj_path')
        if path and path.startswith(old_prefix):
            mapped = root / path.removeprefix(old_prefix)
            if not mapped.is_file():
                missing.add(str(mapped))
            data['traj_path'] = str(mapped)
        rows.append(data)
if missing:
    raise SystemExit(f'{len(missing)} unresolved trajectory references. Examples: {sorted(missing)[:3]}')
if len(rows) != 4263:
    raise SystemExit(f'Expected 4263 index rows, read {len(rows)}')
paths = {row['traj_path'] for row in rows if row.get('traj_path')}
if len(paths) != 1717:
    raise SystemExit(f'Expected 1717 paired trajectories, resolved {len(paths)}')
partial = target.with_suffix('.tmp')
with partial.open('w') as out:
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), file=out)
assert target.parent.resolve() == target.parent and partial.resolve() == partial and target.resolve() == target
os.replace(partial, target)
print('Rewritten', len(rows), 'rows with', len(paths), 'valid paired trajectories:', target)

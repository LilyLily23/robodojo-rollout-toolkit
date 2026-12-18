"""Freeze and verify every published CAP native action before replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq

TASKS = {
    'bottles': 'put_bottles_into_dustbin',
    'fold_clothes': 'fold_clothes',
    'liquid': 'pour_liquid_into_cup',
    'mahjong': 'make_kong',
    'stack_bowls': 'stack_bowls',
    'tower': 'build_tower',
}


def checked_output(path, blob):
    if path.resolve() != path:
        raise ValueError(f'Unexpected path {path}')
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f'Published input has changed: {path}')
        return
    temporary = path.with_name(path.name + '.incoming')
    if temporary.resolve() != temporary:
        raise ValueError(f'Unexpected staging path {temporary}')
    with temporary.open('xb') as temp:
        temp.write(blob)
    temporary.rename(path)


def export_task(folder, manifest, parquet, output, logical_root):
    from io import BytesIO

    task = TASKS[folder]
    episodes_record = manifest['CAP_EPISODES.json']
    by_episode = {entry['episode_index']: entry for entry in episodes_record['payload']}
    info = manifest['meta/info.json']['payload']
    assert list(sorted(by_episode)) == list(range(info['total_episodes']))
    part = parquet / folder
    data_parts = sorted((part / 'data').glob('*/*.parquet'))
    episode_parts = sorted((part / 'meta/episodes').glob('*/*.parquet'))
    assert len(data_parts) == len(episode_parts) == 1, folder
    dataset = data_parts[0]
    dataset_sha = sha256(dataset.read_bytes()).hexdigest()
    meta = pq.read_table(episode_parts[0], columns=['episode_index', 'length', 'dataset_from_index', 'dataset_to_index'])
    columns = ['action', 'episode_index', 'frame_index', 'index', 'timestamp', 'cap.restore_boundary']
    data = pq.read_table(dataset, columns=columns)
    assert data.num_rows == info['total_frames']
    cursor = 0
    rows = []
    for row in sorted(meta.to_pylist(), key=lambda row: row['episode_index']):
        idx = row['episode_index']
        episode = by_episode[idx]
        case = episode['case']
        identity = re.fullmatch(r'(clean[12])_' + re.escape(task) + r'_s([0-9]+)_l([0-9]+)', case)
        if identity is None:
            raise ValueError(f'Unrecognized CAP case {case}')
        cohort, selector, layout = identity.groups()
        length = episode['frames']
        first = episode['first_native_step']
        terminal = episode['terminal_native_step']
        begin, end = row['dataset_from_index'], row['dataset_to_index']
        assert begin == cursor and first == 0 and terminal == length == row['length'] == end - begin > 0, case
        block = data.slice(begin, length)
        expected_steps = np.arange(length)
        assert np.array_equal(block['episode_index'].to_numpy(), np.full(length, idx)), case
        assert np.array_equal(block['index'].to_numpy(), expected_steps + begin), case
        assert np.array_equal(block['frame_index'].to_numpy(), expected_steps), case
        assert np.max(np.abs(block['timestamp'].to_numpy() - expected_steps / info['fps'])) < 1e-5, case
        boundaries = episode['restore_boundaries_before_steps']
        assert np.flatnonzero(block['cap.restore_boundary'].to_numpy()).tolist() == boundaries, case
        actions = np.asarray(block['action'].to_pylist(), dtype='<f4')
        assert actions.shape == (length, 14) and np.isfinite(actions).all(), case
        assert np.array_equal(actions[0], np.asarray(episode['first_action'], dtype='<f4')), case
        assert np.array_equal(actions[-1], np.asarray(episode['last_action'], dtype='<f4')), case
        file = BytesIO()
        np.save(file, actions, allow_pickle=False)
        blob = file.getvalue()
        relative = Path(folder) / f'{case}.npy'
        checked_output(output / relative, blob)
        rows.append(dict(case=case, task=task, cap_folder=folder, cohort=cohort, selector=int(selector),
                         layout=int(layout), episode_index=idx, first_native_step=first,
                         terminal_native_step=terminal, restore_boundary_steps=boundaries,
                         actions=str(logical_root / relative), actions_sha256=sha256(blob).hexdigest(),
                         source_parquet=str(dataset.relative_to(parquet)), source_parquet_sha256=dataset_sha,
                         source_row_range=[begin, end], cap_episode_metadata_sha256=episodes_record['sha256']))
        cursor = end
    assert cursor == data.num_rows and len(rows) == len(by_episode), folder
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('meta', type=Path)
    parser.add_argument('parquet', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('logical_root', type=Path)
    args = parser.parse_args()
    assert args.output.is_absolute() and args.logical_root.is_absolute()
    document = json.loads(args.meta.read_bytes())
    assert set(document['tasks']) == set(TASKS)
    cases = []
    for folder, manifest in sorted(document['tasks'].items()):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
        rows = export_task(folder, manifest, args.parquet, args.output, args.logical_root)
        cases.extend(rows)
        print(folder, len(rows), sum(row['terminal_native_step'] for row in rows), flush=True)
    lengths = sum(row['terminal_native_step'] for row in cases)
    boundaries = sum(len(row['restore_boundary_steps']) for row in cases)
    assert len(cases) == len({row['case'] for row in cases}) == 601 and lengths == 347143 and boundaries == 518
    packed = ''.join(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n' for row in cases)
    checked_output(args.output / 'actions.jsonl', packed.encode())
    print('Verified', len(cases), 'episodes,', lengths, 'exact action rows,', boundaries, 'restore steps', flush=True)


if __name__ == '__main__':
    main()

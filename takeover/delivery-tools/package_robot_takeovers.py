#!/usr/bin/env python3
"""Package the approved 20261126 VLA and CAP replays into a local arm4 tree."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq


SIM = Path('/media/star/Work/Sim')
VLA_PREFIX = 'data/valid_takeovers/'
VLA_SOURCE = SIM / 'delivery_20261126' / VLA_PREFIX
CAP_SOURCE = (SIM / '.delivery-20261126-stage/repair/cap-replay/release'
              / 'full_with_state_replay_20261126')
VLA_SEAL = 'd1aea8747123d54b3ec5567603e72027389b140f7f7f01b28b438d63d27b96ab'
CAP_SEAL = 'be5da24ebc2c4bfa22511f3af3603125b88dcbe4fa54fb81c96266d7da8fe0cd'
VLA_TASKS = {'build_tower': 184, 'fold_clothes': 166, 'pour_liquid_into_cup': 153,
             'put_bottles_into_dustbin': 53, 'stack_bowls': 88, 'make_kong': 40}
CAP_TASKS = {'tower': 'build_tower', 'fold_clothes': 'fold_clothes',
             'liquid': 'pour_liquid_into_cup', 'bottles': 'put_bottles_into_dustbin',
             'stack_bowls': 'stack_bowls', 'mahjong': 'make_kong'}
CAP_REVIEWED = {'tower': 175, 'fold_clothes': 69, 'liquid': 128, 'bottles': 56,
                'stack_bowls': 40, 'mahjong': 133}
CAP_ACCEPTED = {'tower': 175, 'fold_clothes': 36, 'liquid': 97, 'bottles': 51,
                'stack_bowls': 34, 'mahjong': 129}
CAMERAS = ('head', 'left_wrist', 'right_wrist')
VLA_ROLES = {'rerender', 'suffix', 'snapshot', 'rigid_trace', 'episode', 'best_of_3', *CAMERAS}
REWARD_SOURCE = 'env.reward_manager.get_reward(final_check=True)[0]'
SHA256 = re.compile(r'[0-9a-f]{64}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative(name):
    path = PurePosixPath(name)
    require(path.parts and not path.is_absolute() and '..' not in path.parts
            and path.as_posix() == name and all(ord(c) >= 32 and c != '\\' for c in name),
            f'Unsafe relative path {name!r}')
    return path


def regular(path):
    require(path.is_file() and path.resolve(strict=True) == path, f'Missing or linked file {path}')
    return path


def digest(path):
    with regular(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def manifest(root, expected_sha=None, prefix=''):
    data = regular(root / 'SHA256SUMS').read_bytes()
    require(expected_sha is None or sha256(data).hexdigest() == expected_sha,
            f'Unexpected release seal at {root}')
    result = {}
    for line in data.decode().splitlines():
        checksum, separator, name = line.partition('  ')
        require(separator and SHA256.fullmatch(checksum), f'Invalid manifest entry {line!r}')
        relative(name)
        if name.startswith(prefix):
            name = name.removeprefix(prefix)
            relative(name)
            require(name not in result and name != 'SHA256SUMS', f'Duplicate manifest entry {name}')
            result[name] = checksum
    return result


def file_set(root):
    result = set()
    for path in root.rglob('*'):
        require(not path.is_symlink() and (path.is_dir() or path.is_file()), f'Unexpected entry {path}')
        if path.is_file():
            result.add(path.relative_to(root).as_posix())
    return result


def read_json(root, checksums, name):
    data = regular(root / relative(name)).read_bytes()
    require(sha256(data).hexdigest() == checksums[name], f'Source checksum mismatch for {name}')
    return json.loads(data)


def read_jsonl(root, checksums, name, key):
    data = regular(root / relative(name)).read_bytes()
    require(sha256(data).hexdigest() == checksums[name], f'Source checksum mismatch for {name}')
    result = {}
    for line in data.splitlines():
        row = json.loads(line)
        identity = row[key]
        require(identity not in result, f'Duplicate {key} {identity} in {name}')
        result[identity] = row
    return result


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')


def copy_files(source, target, checksums, workers):
    def copy(name):
        destination = target / relative(name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(regular(source / name), destination)
        require(digest(destination) == checksums[name], f'Payload checksum mismatch for {name}')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(copy, sorted(checksums)):
            pass


def seal_tree(root, copied):
    files = file_set(root)
    require(copied.keys() <= files and 'SHA256SUMS' not in files, f'Incomplete output at {root}')
    with (root / 'SHA256SUMS').open('x', encoding='utf-8') as stream:
        for name in sorted(files):
            checksum = copied[name] if name in copied else digest(root / name)
            stream.write(f'{checksum}  {name}\n')
    return len(files)


def check_reward(verdict, steps, label):
    reward = verdict['reward']
    require(verdict['source'] == REWARD_SOURCE and verdict['verdict'] == 'pass'
            and verdict['armed']['armed'] is True and verdict['take_action_cnt'] == steps
            and verdict['pass_threshold'] == 0.999 and math.isfinite(reward) and reward > 0.999
            and verdict['raw_rewards'][verdict['env_idx']] == reward,
            f'Same-run native reward did not pass for {label}')


def vla_path(name):
    require(name.startswith(VLA_PREFIX + 'replays/'), f'Expected an approved replay path, got {name}')
    return relative(name.removeprefix(VLA_PREFIX)).as_posix()


def vla_arrays(root, files, row):
    identity = row['id']
    switch, count = row['switch_step'], row['suffix_steps']
    with np.load(regular(root / files['suffix']), allow_pickle=False) as data:
        expected = {f'suffix_action_{side}_ee_{signal}' for side in ('left', 'right')
                    for signal in ('joint_state', 'pose')}
        expected |= {f'suffix_{signal}_{side}_arm_joint_state' for side in ('left', 'right')
                     for signal in ('state', 'ee')}
        for key in expected:
            array = data[key]
            require(array.ndim == 2 and array.shape[0] == count and array.shape[1] > 0
                    and np.isfinite(array).all(), f'Invalid {key} in {identity}')
    with np.load(regular(root / files['snapshot']), allow_pickle=False) as data:
        indices = data['step_idx']
        meta = json.loads(data['meta'].item())
        require(indices.ndim == 1 and len(indices) > 0 and indices[-1] == switch
                and np.all(np.diff(indices) == 1) and meta['switch_step'] == switch
                and meta['source_traj_sha256'] == identity
                and meta['source_objstate_sha256'] == row['source_objstate_sha256']
                and meta['source_suffix_sha256'] == row['replay_input']['sha256'],
                f'Invalid snapshot clock or lineage in {identity}')
    with np.load(regular(root / files['rigid_trace']), allow_pickle=False) as data:
        require(np.array_equal(data['step_idx'], np.arange(switch, row['steps'] + 1))
                and all(len(data[key]) == count + 1 and np.isfinite(data[key]).all()
                        for key in ('positions', 'orientations', 'linear_velocity')),
                f'Invalid realized trace in {identity}')


def vla_payload(root, checksums, selected, qa):
    identity = selected['id']
    count, switch, end = (selected[key] for key in ('suffix_steps', 'switch_step', 'steps'))
    require(SHA256.fullmatch(identity) and identity == selected['source_traj_sha256']
            and selected['qa_outcome'] == 'accepted' and selected['valid'] is True
            and selected['reward_basis'] == 'repair_same_execution_real_verdict'
            and count > 0 and switch == max(1, selected['requested_switch_step']) and end == switch + count
            and selected['media_frame_contract'] == 'H' and selected['media_first_suffix_action_frame'] == 0
            and selected['media_frames'] == dict.fromkeys(CAMERAS, count)
            and qa['verified_terminal'] is True and not qa['reasons']
            and qa['state']['gate'] == selected['state_gate'] == 'pass'
            and qa['picture']['gate'] == selected['picture_gate'] in ('pass', 'pass_relaxed'),
            f'Invalid accepted VLA row {identity}')
    cell = PurePosixPath(vla_path(selected['relative_dir']))
    specs = selected['files']
    require(specs.keys() == selected['delivery_paths'].keys() == VLA_ROLES, f'Unexpected VLA roles in {identity}')
    files = {key: vla_path(name) for key, name in selected['delivery_paths'].items()}
    attempt = selected['winning_attempt']
    names = {'rerender': 'rerender.json', 'best_of_3': 'best_of_3.json',
             'episode': f'attempt{attempt}_episode.json', 'suffix': f'attempt{attempt}_suffix.npz',
             'snapshot': f'attempt{attempt}_objstate_takeover.npz', 'rigid_trace': f'attempt{attempt}_rigid_trace.npz',
             **{cam: f'attempt{attempt}_cam_{cam}_success.mp4' for cam in CAMERAS}}
    require(files == {role: (cell / filename).as_posix() for role, filename in names.items()},
            f'VLA files are outside their winning attempt in {identity}')
    for key, spec in specs.items():
        name = files[key]
        require(spec['relative_dest'] == VLA_PREFIX + name and spec['sha256'] == checksums[name]
                and regular(root / name).stat().st_size == spec['bytes'], f'Invalid VLA file descriptor for {name}')
    require(set(qa['decode']) == set(CAMERAS) and all(
        qa['decode'][cam] == {'frames': count, 'sha256': checksums[files[cam]]} for cam in CAMERAS),
        f'Three-camera decode evidence differs in {identity}')
    require(qa['state']['sha256'] == {key: checksums[files[key]] for key in ('suffix', 'snapshot', 'rigid_trace')},
            f'Realized-state hashes differ in {identity}')
    old_evidence = selected['evidence']
    receipt = vla_path(old_evidence['receipt'])
    result = vla_path(old_evidence['result'])
    receipt_dir = PurePosixPath('replays', old_evidence['profile'], identity)
    require(receipt == (receipt_dir / 'rerender.json').as_posix()
            and result == files['rerender'] and cell.is_relative_to(receipt_dir)
            and qa['rerender_json'] == receipt.replace('replays/', 'results/', 1)
            and old_evidence['receipt_sha256'] == qa['rerender_sha256'] == checksums[receipt]
            and old_evidence['result_sha256'] == qa['result_sha256'] == checksums[result],
            f'Rerender evidence paths or hashes differ in {identity}')
    outer = read_json(root, checksums, receipt)
    inner = read_json(root, checksums, result)
    verdict = qa['real_verdict']
    check_reward(verdict, end, identity)
    require(outer == {'id': identity, 'result': str(PurePosixPath(result).relative_to(receipt_dir)),
                      'real_success': True, 'suffix_steps': count}
            and inner['id'] == identity and inner['task'] == selected['task']
            and inner['attempt'] == attempt and inner['expert'] == selected['expert']
            and inner['real_success'] is True and inner['real_verdict'] == verdict
            and verdict['reward'] == selected['reward'] and inner['suffix_steps'] == count and inner['steps'] == end
            and inner['switch_step'] == switch and inner['source_suffix_sha256'] == selected['replay_input']['sha256']
            and inner['first_frame'] == 'after first recorded suffix action'
            and sorted(inner['videos']) == sorted(names[cam] for cam in CAMERAS)
            and inner['replayed_suffix']['path'] == names['suffix']
            and inner['objstate_takeover']['path'] == names['snapshot'] and inner['rigid_trace'] == names['rigid_trace'],
            f'Winning rerender content differs in {identity}')
    require('path' not in selected['replay_input'], f'Unexpected separate replay input in {identity}')
    episode = read_json(root, checksums, files['episode'])
    winner = read_json(root, checksums, files['best_of_3'])
    require(episode['artifacts'] == {key: selected['delivery_paths'][key] for key in VLA_ROLES - {'episode', 'best_of_3'}}
            and winner['episode'] == selected['delivery_paths']['episode'] and winner['complete'] is True
            and winner['success'] is True and winner['execution_count'] == 1
            and all(record['id'] == identity and record['evidence'] == old_evidence
                    and record['real_verdict'] == verdict and record['switch_step'] == switch
                    and record['suffix_steps'] == count for record in (episode, winner)),
            f'Winning episode metadata differs in {identity}')
    vla_arrays(root, files, selected)
    return files, receipt, episode, winner


def vla_provenance(row, checksums, files, source):
    records = {}
    for role, spec in (source['source_inventory'] | source['source_media']).items():
        name = spec['relative_dest'].removeprefix(VLA_PREFIX)
        require(source['source_paths'][role] == VLA_PREFIX + name
                and name.startswith(f"sources/{row['id']}/") and checksums[name] == spec['sha256'],
                f"Source provenance mismatch for {row['id']} {role}")
        records[role] = {'origin_host': spec['host'], 'origin_path': spec['path'],
                         'prior_release_path': name, 'sha256': spec['sha256']}
    require(records['traj']['sha256'] == row['source_traj_sha256']
            and records['objstate']['sha256'] == row['source_objstate_sha256'],
            f"Wrong archival hashes for {row['id']}")
    return {'id': row['id'], 'archival_input_files': records,
            'replay_input_sha256': row['replay_input']['sha256'],
            'historical_suffix_sha256': row['replay_input']['baseline_suffix_sha256'],
            'historical_cell_path': row['legacy_relative_dir'],
            'prior_release_metadata_sha256': {role: checksums[files[role]] for role in ('episode', 'best_of_3')}}


def write_vla_tsv(path, rows):
    columns = ('id', 'task', 'cohort', 'component', 'expert', 'round', 'selector', 'layout',
               'switch_step', 'winning_attempt', 'suffix_steps', 'media_frame_contract',
               'media_first_suffix_action_frame', 'reward', 'reward_basis', 'picture_gate',
               'source_traj_sha256', 'source_objstate_sha256', 'relative_dir')
    aliases = {'winner_ledger': 'best_of_3', 'winner_episode': 'episode', 'suffix_npz': 'suffix',
               'takeover_snapshot': 'snapshot', 'rigid_trace': 'rigid_trace', **{cam: cam for cam in CAMERAS}}
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=(*columns, 'media_frames', *aliases), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in columns} | {'media_frames': row['media_frames']['head']}
                            | {key: row['delivery_paths'][role] for key, role in aliases.items()})


def package_vla(target, workers):
    root = VLA_SOURCE
    checksums = manifest(root, VLA_SEAL, VLA_PREFIX)
    previous = read_json(root, checksums, 'SUMMARY.json')
    selected = read_jsonl(root, checksums, 'INDEX.jsonl', 'id')
    sources = read_jsonl(root, checksums, 'SOURCES.jsonl', 'id')
    qa = read_jsonl(root, checksums, 'evidence/qa.jsonl', 'id')
    require(sources.keys() == qa.keys() and all(sources[key]['outcome'] == qa[key]['outcome'] for key in qa)
            and selected.keys() == {key for key, row in qa.items() if row['outcome'] == 'accepted'}
            and Counter(row['outcome'] for row in qa.values()) == {'accepted': 684, 'failed': 36}
            and previous['independent_full_decode'] is True, 'VLA index and released acceptance records differ')
    task_counts = Counter(row['task'] for row in selected.values())
    experts = Counter(row['expert'] for row in selected.values())
    require(task_counts == VLA_TASKS and experts == {'wallx': 667, 'vpp2': 17}, 'Unexpected VLA task or expert counts')

    rows, reviews, provenance = [], [], []
    copied, replays = {}, set()
    for identity, row in selected.items():
        files, receipt, episode, winner = vla_payload(root, checksums, row, qa[identity])
        paths = {*files.values(), receipt}
        require(len(paths) == len(VLA_ROLES) + 1 and replays.isdisjoint(paths), f'Overlapping VLA files in {identity}')
        replays.update(paths)
        copied.update({name: checksums[name] for name in paths - {files['episode'], files['best_of_3']}})
        evidence = dict(row['evidence'], receipt=receipt, result=files['rerender'])
        episode.update(evidence=evidence, artifacts={role: files[role] for role in episode['artifacts']})
        winner.update(evidence=evidence, episode=files['episode'])
        for name, record in ((files['episode'], episode), (files['best_of_3'], winner)):
            write_json(target / name, record)
        specs = {role: {'host': 'local', 'path': name, 'relative_dest': name,
                        'sha256': copied[name] if name in copied else digest(target / name),
                        'bytes': (root / name if name in copied else target / name).stat().st_size}
                 for role, name in files.items()}
        local = {key: value for key, value in row.items()
                 if not key.startswith(('source_', 'delivery_source_'))
                 and key not in ('historical_selection', 'legacy_relative_dir')}
        local.update(source_traj_sha256=row['source_traj_sha256'], source_objstate_sha256=row['source_objstate_sha256'],
                     relative_dir=vla_path(row['relative_dir']), files=specs, delivery_paths=files, evidence=evidence)
        rows.append(local)
        review = {key: value for key, value in qa[identity].items() if key != 'attempts'}
        reviews.append(dict(review, rerender_json=receipt))
        provenance.append(vla_provenance(row, checksums, files, sources[identity]))
    require(replays == {name for name in checksums if name.startswith('replays/')},
            'VLA file plan differs from the approved replay manifest')
    copy_files(root, target, copied, workers)
    write_jsonl(target / 'INDEX.jsonl', rows)
    write_vla_tsv(target / 'INDEX.tsv', rows)
    write_jsonl(target / 'evidence/qa.jsonl', reviews)
    write_jsonl(target / 'evidence/source-provenance.jsonl', provenance)
    write_json(target / 'evidence/rebuild-inputs.json', read_json(root, checksums, 'evidence/rebuild-inputs.json'))
    summary = {
        'kind': 'accepted-only', 'unique_vla_sources': len(rows), 'by_outcome': {'accepted': len(rows)},
        'by_task': task_counts, 'by_expert': experts, 'by_component': Counter(row['component'] for row in rows),
        'by_source_cohort': Counter(row['cohort'] for row in rows),
        'picture_gate': Counter(row['picture_gate'] for row in rows), 'media_frame_contract': {'H': len(rows)},
        'suffix_steps': sum(row['suffix_steps'] for row in rows), 'winning_videos': len(rows) * len(CAMERAS),
        'independent_full_decode': previous['independent_full_decode'],
        'provenance': {'source_release': str(root), 'source_manifest_sha256': VLA_SEAL,
                       'cutoff_beijing': previous['cutoff_beijing'],
                       'source_release_controls_sha256': {name: checksums[name] for name in
                                                         ('INDEX.jsonl', 'SOURCES.jsonl', 'SUMMARY.json', 'evidence/qa.jsonl')}},
    }
    write_json(target / 'SUMMARY.json', summary)
    (target / 'README.md').write_text(
        '# VLA takeovers\n\n'
        'Read `INDEX.jsonl` or `INDEX.tsv` from this directory. File and evidence links are relative to '
        'this VLA root. Each replay contains three camera clips, the applied expert actions and realized '
        'robot states in the suffix, the takeover snapshot, and the realized rigid-body trace through the terminal step. '
        'Each clip has H frames for H actions and begins after the first suffix action.\n\n'
        'The original outer and inner `rerender.json` receipts retain their source SHA256. The outer '
        '`result` is relative to the outer receipt. The inner clip, suffix, snapshot, and trace links are '
        'relative to the inner receipt. Its `cell`, `npz`, `objstate`, and runtime paths record inputs '
        'and locations at execution time. See `evidence/source-provenance.jsonl` for historical paths '
        'and hashes used for audit. The released full-decode evidence in `evidence/qa.jsonl` is bound '
        'to the shipped camera hashes.\n\n'
        'Run `sha256sum -c SHA256SUMS` from this directory to verify the packaged tree.\n', encoding='utf-8')
    return summary, seal_tree(target, copied)


CAP_META_COLUMNS = ['episode_index', 'length', 'data/chunk_index', 'data/file_index',
                    'dataset_from_index', 'dataset_to_index', 'meta/episodes/chunk_index', 'meta/episodes/file_index',
                    *(f'videos/observation.images.{camera}/{field}' for camera in CAMERAS
                      for field in ('chunk_index', 'file_index', 'from_timestamp', 'to_timestamp'))]


def cap_episode_files(folder, info, index, meta, checksums):
    case = index['case']
    require(index['video_source'] == 'videos' and index['full_video_files'].keys() == set(CAMERAS)
            and index['terminal_frames'].keys() == set(CAMERAS), f'CAP cameras differ for {case}')
    files = set()
    for camera in CAMERAS:
        key = f'observation.images.{camera}'
        prefix = f'videos/{key}/'
        video = info['video_path'].format(video_key=key, chunk_index=meta[prefix + 'chunk_index'],
                                          file_index=meta[prefix + 'file_index'])
        terminal = index['terminal_frames'][camera]
        require(video == index['full_video_files'][camera] and relative(video).parts[:2] == ('videos', key)
                and meta[prefix + 'from_timestamp'] == 0
                and math.isclose(meta[prefix + 'to_timestamp'], index['frames'] / info['fps'])
                and terminal['path'] == f'terminal_frames/{case}/{camera}.png'
                and terminal['sha256'] == checksums[f"{folder}/{terminal['path']}"],
                f'CAP video or terminal link differs for {case}/{camera}')
        files.update((video, terminal['path']))
    return files


def cap_task(root, folder, checksums, accepted, expected):
    task_root = root / folder
    declared = {name.removeprefix(folder + '/'): value for name, value in checksums.items()
                if name.startswith(folder + '/')}
    meta_files = sorted(name for name in declared if name.startswith('meta/episodes/') and name.endswith('.parquet'))
    require(meta_files, f'No LeRobot episode metadata for {folder}')
    info = read_json(task_root, declared, 'meta/info.json')
    index = read_json(task_root, declared, 'CAP_EPISODES.json')
    state = read_json(task_root, declared, 'STATE_PROVENANCE.json')
    delivery = read_json(task_root, declared, 'STATE_DELIVERY.json')
    require(delivery == expected and info['codebase_version'] == 'v3.0' and info['fps'] == 25
            and len(index) == len(state) == len(accepted) == info['total_episodes'] == expected['episodes']
            and [row['episode_index'] for row in index] == list(range(len(index)))
            and {row['case'] for row in index} == accepted.keys()
            and info['splits'] == {'train': f'0:{len(index)}'}, f'CAP task or index differs for {folder}')
    require(all(declared[name] == value for name, value in delivery['changed_sha256'].items()),
            f'CAP task checksums differ for {folder}')
    episodes = {}
    for name in meta_files:
        meta_rows = pq.ParquetFile(regular(task_root / name)).read(columns=CAP_META_COLUMNS).to_pylist()
        for row in meta_rows:
            expected_name = f"meta/episodes/chunk-{row['meta/episodes/chunk_index']:03d}/file-{row['meta/episodes/file_index']:03d}.parquet"
            require(row['episode_index'] not in episodes and name == expected_name, f'CAP episode shard differs in {folder}')
            episodes[row['episode_index']] = row
    require(set(episodes) == set(range(len(index))), f'CAP Parquet episode IDs differ in {folder}')
    files = {'CAP_EPISODES.json', 'STATE_DELIVERY.json', 'STATE_PROVENANCE.json', 'meta/info.json',
             'meta/stats.json', 'meta/tasks.parquet', *meta_files}
    expected_shards = defaultdict(list)
    row_offset = 0
    for record, state_row in zip(index, state):
        case = record['case']
        decision = accepted[case]
        i, frames = record['episode_index'], record['frames']
        meta = episodes[i]
        boundaries = record['restore_boundaries_before_steps']
        require(frames > 0 and frames == decision['steps'] == state_row['frames_valid'] == meta['length']
                and record['first_native_step'] == 0 and record['terminal_native_step'] == frames
                and boundaries == sorted(set(boundaries)) == decision['restore_boundary_steps']
                and all(0 < step < frames for step in boundaries)
                and not state_row['missing_native_steps'] and len(state_row['terminal_state']) == expected['state_dim']
                and np.isfinite(state_row['terminal_state']).all()
                and all(record[key] == decision[key] == state_row[key] for key in
                        ('case', 'episode_index', 'source_episode_index', 'replay_receipt_sha256'))
                and meta['dataset_from_index'] == row_offset and meta['dataset_to_index'] == row_offset + frames,
                f'CAP metadata, accepted outcome, and rows disagree for {case}')
        shard = info['data_path'].format(chunk_index=meta['data/chunk_index'], file_index=meta['data/file_index'])
        require(relative(shard).parts[0] == 'data', f'CAP data link differs for {case}')
        expected_shards[shard].append((i, row_offset, frames, boundaries))
        row_offset += frames
        linked = cap_episode_files(folder, info, record, meta, checksums)
        require(len(linked) == 2 * len(CAMERAS) and files.isdisjoint(linked), f'CAP camera path reused for {case}')
        files.update(linked)
    frames = row_offset
    restore_count = 0
    for name, records in expected_shards.items():
        cols = ('index', 'episode_index', 'frame_index', 'observation.state', 'observation.state_valid',
                'cap.restore_boundary', 'cap.physical_transition_valid')
        table = pq.ParquetFile(regular(task_root / name)).read(columns=cols)
        arrays = {key: table[key].to_numpy() for key in cols}
        vectors = np.stack(arrays['observation.state'])
        require(vectors.shape == (len(table), expected['state_dim']) and np.isfinite(vectors).all()
                and np.all(arrays['observation.state_valid']), f'Invalid CAP realized state in {folder}/{name}')
        shard_offset = 0
        for index_id, start, count, boundaries in records:
            end = shard_offset + count
            view = slice(shard_offset, end)
            actual_boundaries = np.flatnonzero(arrays['cap.restore_boundary'][view]).tolist()
            transitions = np.flatnonzero(~arrays['cap.physical_transition_valid'][view]).tolist()
            require(np.array_equal(arrays['index'][view], np.arange(start, start + count))
                    and np.array_equal(arrays['frame_index'][view], np.arange(count))
                    and np.all(arrays['episode_index'][view] == index_id)
                    and actual_boundaries == boundaries and transitions == [step - 1 for step in boundaries],
                    f'CAP frame clock or restore flags differ for {folder} episode {index_id}')
            restore_count += len(boundaries)
            shard_offset = end
        require(shard_offset == len(table), f'Extra CAP data rows in {folder}/{name}')
        files.add(name)
    require(files == declared.keys() == file_set(task_root)
            and frames == info['total_frames'] == expected['frames'] == expected['valid_frames']
            and expected['invalid_frames'] == 0 and restore_count == expected['restore_boundary_frames'],
            f'CAP accepted payload or frame count differs for {folder}')
    return {f'{folder}/{name}': declared[name] for name in files}


def package_cap(target, workers):
    root = CAP_SOURCE
    checksums = manifest(root, CAP_SEAL)
    previous = read_json(root, checksums, 'CAP_REPLAY_DELIVERY.json')
    outcomes = read_jsonl(root, checksums, 'CAP_REPLAY_OUTCOMES.jsonl', 'case')
    require(previous['kind'] == 'full' and previous['cohort_size'] == len(outcomes) == 601
            and Counter(row['outcome'] for row in outcomes.values()) == previous['outcomes'] == {'accepted': 522, 'rejected': 79}
            and Counter(row['cap_folder'] for row in outcomes.values()) == CAP_REVIEWED
            and previous['datasets'].keys() == CAP_TASKS.keys(), 'Unexpected CAP original cohort')
    accepted = defaultdict(dict)
    for case, row in outcomes.items():
        folder = row['cap_folder']
        require(CAP_TASKS[folder] == row['task'] and relative(case).parts == (case,), f'Invalid CAP case {case}')
        if row['outcome'] == 'accepted':
            check_reward(row['same_run_real_verdict'], row['steps'], case)
            accepted[folder][case] = row
    require({folder: len(rows) for folder, rows in accepted.items()} == CAP_ACCEPTED, 'CAP accepted task counts differ')
    copied = {}
    for folder, rows in accepted.items():
        copied.update(cap_task(root, folder, checksums, rows, previous['datasets'][folder]))
    require(copied.keys() == checksums.keys() - {'CAP_REPLAY_DELIVERY.json', 'CAP_REPLAY_OUTCOMES.jsonl', 'README.md'},
            'CAP accepted task file plan differs from the release manifest')
    copy_files(root, target, copied, workers)
    write_jsonl(target / 'CAP_REPLAY_OUTCOMES.jsonl', (row for row in outcomes.values() if row['outcome'] == 'accepted'))
    count = sum(CAP_ACCEPTED.values())
    datasets = {folder: {key: value for key, value in details.items() if key != 'source_base'} | {'root': folder}
                for folder, details in previous['datasets'].items()}
    summary = {
        'kind': 'accepted-only', 'cohort_size': count, 'outcomes': {'accepted': count},
        'total_frames': sum(row['frames'] for row in datasets.values()),
        'by_task': {CAP_TASKS[folder]: size for folder, size in CAP_ACCEPTED.items()}, 'datasets': datasets,
        **{key: previous[key] for key in ('frame_clock', 'state_validity', 'transition_validity')},
        'provenance': {'source_release': str(root), 'source_manifest_sha256': CAP_SEAL,
                       'source_release_controls_sha256': {name: checksums[name] for name in
                                                         ('CAP_REPLAY_DELIVERY.json', 'CAP_REPLAY_OUTCOMES.jsonl')},
                       'source_dataset': previous['source_dataset'],
                       'input_metadata_sha256': previous['input_metadata_sha256'], 'qa_sha256': previous['qa_sha256'],
                       'original_cohort_size': previous['cohort_size'], 'original_outcomes': previous['outcomes'],
                       'original_cases_by_folder': CAP_REVIEWED},
    }
    write_json(target / 'CAP_REPLAY_DELIVERY.json', summary)
    (target / 'README.md').write_text(
        '# CAP takeovers\n\n'
        'Each task directory is a self-contained LeRobot v3 dataset. `CAP_REPLAY_OUTCOMES.jsonl` records '
        'the accepted cases. `CAP_EPISODES.json` media and terminal image paths are relative to each task '
        'directory. `replay_receipt`, `state_source`, `source_base` and paths in source provenance describe '
        'the original inputs and executions.\n\n'
        'At 25 Hz, LeRobot row k and video frame k show the state before action k. The terminal PNG '
        'shows native step N. A restore before step k appears on row k, and the transition into that '
        'row has a false `cap.physical_transition_valid` flag.\n\n'
        'Run `sha256sum -c SHA256SUMS` from this directory to verify the packaged tree.\n', encoding='utf-8')
    return summary, seal_tree(target, copied)


def output_parent(argument):
    path = Path(os.path.abspath(argument))
    protected = (SIM / 'delivery_20261126', SIM / '.delivery-20261126-stage', Path('/mnt'), Path('/shared'))
    require(path.resolve() == path and not any(path.is_relative_to(tree) or tree.is_relative_to(path)
                                               for tree in protected), f'Unsafe output path {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_vacant(parent):
    for child in ('vla', 'cap'):
        require(not os.path.lexists(parent / child), f'Output already exists: {parent / child}')


def package(parent, workers):
    lock = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require_vacant(parent)
        with TemporaryDirectory(prefix='.robot-takeovers-', dir=parent) as directory:
            stage = Path(directory)
            vla, vla_files = package_vla(stage / 'vla', workers)
            cap, cap_files = package_cap(stage / 'cap', workers)
            require_vacant(parent)
            staged_vla = stage / 'vla'
            vla_identity = staged_vla.stat().st_dev, staged_vla.stat().st_ino
            staged_vla.rename(parent / 'vla')
            try:
                (stage / 'cap').rename(parent / 'cap')
            except OSError:
                installed = (parent / 'vla').lstat()
                if (installed.st_dev, installed.st_ino) == vla_identity:
                    (parent / 'vla').rename(staged_vla)
                raise
    finally:
        os.close(lock)
    return {'arm4': str(parent),
            'vla': {'episodes': vla['unique_vla_sources'], 'by_task': vla['by_task'], 'by_expert': vla['by_expert'],
                    'suffix_steps': vla['suffix_steps'], 'videos': vla['winning_videos'], 'sealed_files': vla_files},
            'cap': {'episodes': cap['cohort_size'], 'by_task': cap['by_task'],
                    'frames': cap['total_frames'], 'sealed_files': cap_files}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm4', type=Path, help='Local arm4 parent with vacant vla and cap paths')
    parser.add_argument('--workers', type=int, default=4, help='Number of parallel copy and hash workers (default: 4)')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    try:
        result = package(output_parent(args.arm4), args.workers)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f'Packaging stopped: {exc}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

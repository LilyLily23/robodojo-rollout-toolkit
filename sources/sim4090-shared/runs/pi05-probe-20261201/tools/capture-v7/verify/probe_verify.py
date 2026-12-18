#!/usr/bin/env python3
"""Validate, seal and replicate the two RoboDojo Pi-05 hidden capture rounds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import ModuleType
from zipfile import BadZipFile, ZipFile
from zlib import error as ZipDataError


RAW_MODULE = '_pi05_probe_raw_sync'


def load_raw():
    if RAW_MODULE in sys.modules:  # The SSH receiver receives the same helper over stdin.
        return sys.modules[RAW_MODULE]
    here = Path(__file__).resolve().parent
    configured = os.environ.get('PI05_PROBE_RAW_SYNC')
    candidates = [Path(configured)] if configured else [
        here / 'raw_sync.py', here.parent.parent / 'raw-sync' / 'raw_sync.py',
    ]
    for path in candidates:
        if path.is_file():
            module = ModuleType(RAW_MODULE)
            module.__file__ = str(path)
            exec(compile(path.read_bytes(), module.__file__, 'exec'), vars(module))
            return module
    raise ValueError('Place the unchanged raw_sync.py next to probe_verify.py or set PI05_PROBE_RAW_SYNC')


raw = load_raw()
require = raw.require
ROUNDS = ('round-03', 'round-04')
DATASET = 'pi05-probe-20261201'
SOURCE_ROOT = raw.SLURM_ROOT.with_name(DATASET)
VERSION = 2
SCHEMA = 'pi05-probe-round-v1'
HIDDEN_SCHEMA = 'pi05-hidden-v1'
SEED_TASKS = ('build_tower', 'fold_clothes', 'pour_liquid_into_cup',
              'put_bottles_into_dustbin', 'stack_bowls', 'make_kong')
GRID = {(task, selector, layout): index for index, (task, selector, layout) in enumerate(
    (task, selector, layout) for task in SEED_TASKS for selector in range(3) for layout in range(raw.TASKS[task])
)}
HORIZON = 50
CAMERAS = tuple(f'cam_{camera}' for camera in raw.CAMERAS)
ACTION_KEYS = ('action_left_arm_joint_state', 'action_left_ee_joint_state',
               'action_right_arm_joint_state', 'action_right_ee_joint_state')
IDENTITY_FIELDS = ('round', 'task', 'selector', 'layout', 'query_idx', 'policy_seed', 'dataset')
CLOCKS = ('monotonic_ns', 'unix_ns')
SERVER_EVENTS = ('request_received', 'action_ready', 'capture_written')
RPC_TYPES = {'CALL.get_action': 'call', 'INFER': 'infer'}
BF16_SHAPES = {
    'vlm_pooled': (19, 4, 2048),
    'ae_pooled': (19, 10, 1024),
    'ae_final_tokens': (10, 50, 1024),
    'ae_selected_tokens': (3, 2, 50, 1024),
}
TOKEN_LENGTH = 200
ARRAY_SPECS = {
    **{name: (shape, 'bfloat16', '<u2') for name, shape in BF16_SHAPES.items()},
    'token_ids': ((TOKEN_LENGTH,), 'int32', '<i4'),
    'token_mask': ((TOKEN_LENGTH,), 'bool', '|b1'),
    'modality_valid_counts': ((4,), 'int32', '<i4'),
    'instruction_token_mask': ((TOKEN_LENGTH,), 'bool', '|b1'),
    'state_token_mask': ((TOKEN_LENGTH,), 'bool', '|b1'),
    'text_span_known': ((), 'bool', '|b1'),
    'denoise_t': ((10,), 'float32', '<f4'),
    'selected_layers': ((3,), 'int32', '<i4'),
    'selected_steps': ((2,), 'int32', '<i4'),
    'selected_t': ((2,), 'float32', '<f4'),
    'predicted_actions': ((HORIZON, 14), 'float64', '<f8'),
}
ARRAY_MANIFEST = {name: {'shape': list(shape), 'dtype': dtype, 'storage_dtype': storage}
                  for name, (shape, dtype, storage) in ARRAY_SPECS.items()}
ALIGNMENT = 'probe/alignment.jsonl'
QUERY_FILES = {'query.json', 'arrays.npz'}
ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, EOFError,
          BadZipFile, ZipDataError, subprocess.TimeoutExpired)


def expected_seed(round_name, task, selector, layout, dataset):
    canary = 'canary' in dataset
    require(dataset == DATASET or canary, f'Unexpected probe dataset {dataset}')
    require(not canary or (round_name == ROUNDS[0] and selector == 0 and layout in (0, 1)),
            'Cell is outside the canary plan')
    return (2026129000 if canary else 2026121000) + ROUNDS.index(round_name) * len(GRID) + GRID[task, selector, layout]


def query_count(steps):
    return (steps + HORIZON - 1) // HORIZON


def query_path(index):
    return Path('hidden', f'query-{index:06d}')


def expected_files(suffix, queries):
    names = raw.names_for(suffix) | {ALIGNMENT}
    return names | {(Path('probe') / query_path(index) / name).as_posix()
                    for index in range(queries) for name in QUERY_FILES}


def check_tree(cell, suffix, queries):
    raw.real_directory(cell)
    raw.check_names(cell, raw.names_for(suffix) | {'probe'})
    probe = cell / 'probe'
    raw.real_directory(probe)
    raw.check_names(probe, {'alignment.jsonl', 'hidden'})
    hidden = probe / 'hidden'
    raw.real_directory(hidden)
    raw.directories(hidden, (query_path(index).name for index in range(queries)))
    for index in range(queries):
        raw.check_names(probe / query_path(index), QUERY_FILES)


def file_stats(cell, names):
    return {name: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            for name in names for info in (raw.pristine_file(cell / name),)}


def same_fields(actual, expected, fields):
    return all(type(actual.get(key)) is type(expected[key]) and actual[key] == expected[key] for key in fields)


def inspect_alignment(row, identity, index, previous, steps, frames):
    require(isinstance(row, dict) and type(row.get('schema_version')) is int and row['schema_version'] == 1 and
            same_fields(row, identity, IDENTITY_FIELDS), 'Alignment identity or schema differs from the cell')
    require(row['probe_chunk'] == query_path(index).as_posix(), 'Wrong aligned hidden chunk path')
    require(row['rpc'] in RPC_TYPES and isinstance(row['request_id'], str) and row['request_id'],
            'Invalid aligned action RPC or request ID')
    start, end = index * HORIZON, min((index + 1) * HORIZON, steps)
    interval = {'control_step': start, 'executed_start_step': start,
                'executed_end_step': end, 'predicted_steps': HORIZON}
    require(same_fields(row, interval, interval), f'Invalid action interval, expected [{start}, {end}) of {HORIZON}')
    tick, dt, sim_time = row['physics_step'], row['physics_dt_s'], row['sim_time_s']
    require(type(tick) is int and tick >= 0 and raw.finite_number(dt) and dt > 0 and
            raw.finite_number(sim_time) and math.isclose(sim_time, tick * dt, rel_tol=1e-12, abs_tol=1e-12),
            'Sim time must equal nonnegative physics_step * positive physics_dt_s')
    if previous is not None:
        require(tick >= previous['physics_step'] and dt == previous['physics_dt_s'],
                'Physics step moved backwards or physics dt changed')
    cameras = row['video_frames']
    require(isinstance(cameras, dict) and cameras.keys() == set(CAMERAS), 'Alignment must reference all three cameras')
    for camera, link in cameras.items():
        frame = link['frame_idx']
        require(raw.finite_number(link['video_fps']) and link['video_fps'] == 25 and
                type(frame) is int and 0 <= frame < frames and
                (previous is None or frame > previous['video_frames'][camera]['frame_idx']),
                f'{camera}: frame index must increase and fit the decoded 25 fps video')
    return start, end


def inspect_clocks(row, timing, previous):
    require(isinstance(timing, dict) and timing.keys() == {f'{event}_{clock}' for event in SERVER_EVENTS for clock in CLOCKS}
            and isinstance(row['server'], dict) and row['server'].keys() == timing.keys()
            and same_fields(row['server'], timing, timing), 'Server timing differs from the alignment index')
    for clock in CLOCKS:
        values = [row[f'request_{clock}'], *(timing[f'{event}_{clock}'] for event in SERVER_EVENTS), row[f'response_{clock}']]
        require(all(type(value) is int and 0 < value < 2**63 for value in values) and
                all(left <= right for left, right in zip(values, values[1:])) and values[0] < values[-1] and
                (previous is None or previous[f'response_{clock}'] <= values[0]),
                f'Invalid {clock} order for request, inference, capture and response')


def inspect_pack(path, action_prefix):
    import numpy as np

    with ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(ARRAY_SPECS) and set(names) == {f'{name}.npy' for name in ARRAY_SPECS},
                'Unexpected, duplicate or missing hidden NPZ members')
    with np.load(path, allow_pickle=False) as pack:
        arrays = {}
        for name, (shape, dtype, storage) in ARRAY_SPECS.items():
            array = pack[name]
            require(array.shape == shape and array.dtype.str == storage, f'{name}: expected {shape} {storage}, got {array.shape} {array.dtype.str}')
            if dtype == 'bfloat16':
                require(not np.any((array & 0x7F80) == 0x7F80), f'{name}: non-finite BF16 value')
            elif array.dtype.kind == 'f':
                require(np.isfinite(array).all(), f'{name}: non-finite {dtype} value')
            arrays[name] = array
    tokens, mask = arrays['token_ids'], arrays['token_mask']
    count = int(mask.sum())
    counts = arrays['modality_valid_counts']
    require(0 < count <= TOKEN_LENGTH and np.array_equal(mask, np.arange(TOKEN_LENGTH) < count) and
            np.all((tokens >= 0) & (tokens < 257152)) and not tokens[~mask].any(),
            'Token IDs, valid prefix or padding disagree')
    require(np.all(counts[:3] == 256) and counts[3] == count, 'Expected 256 patch tokens per camera and the valid text token count')
    instruction = arrays['instruction_token_mask']
    state = arrays['state_token_mask']
    require(not np.any((instruction & state) | ((instruction | state) & ~mask)), 'Instruction/state spans overlap or include padding')
    if arrays['text_span_known'].item():
        require(not instruction.any() or not state.any() or np.flatnonzero(instruction)[-1] < np.flatnonzero(state)[0],
                'Known instruction/state masks are out of sequence')
    else:
        require(not instruction.any() and not state.any(), 'Unknown instruction/state spans must have empty masks')
    denoise_t = arrays['denoise_t']
    require(np.array_equal(arrays['selected_layers'], [6, 12, 16]) and np.array_equal(arrays['selected_steps'], [1, 10]) and
            np.allclose(denoise_t, np.arange(10, 0, -1) / 10, atol=5e-7, rtol=0) and
            np.array_equal(arrays['selected_t'], denoise_t[[0, 9]]), 'Unexpected selected layers, denoise steps or t values')
    require(np.array_equal(arrays['predicted_actions'][:len(action_prefix)], action_prefix),
            'Executed trajectory actions differ from the captured action chunk')


def inspect_probe(cell, identity, steps, frames):
    import numpy as np

    rows = (cell / ALIGNMENT).read_bytes().splitlines()
    require(len(rows) == query_count(steps), 'Alignment row count differs from the expected number of action queries')
    with np.load(cell / 'traj.npz', allow_pickle=False) as bundle:
        actions = np.concatenate([bundle[key] for key in ACTION_KEYS], axis=1)
    requests = set()
    previous = None
    previous_rpc = None
    for index, line in enumerate(rows):
        try:
            identity['query_idx'] = index
            row = raw.json_read(line)
            start, end = inspect_alignment(row, identity, index, previous, steps, frames)
            require(row['request_id'] not in requests, 'Duplicate action RPC request ID')
            requests.add(row['request_id'])
            chunk = cell / 'probe' / query_path(index)
            metadata = raw.json_read((chunk / 'query.json').read_bytes())
            require(isinstance(metadata, dict) and metadata.get('schema') == HIDDEN_SCHEMA and
                    same_fields(metadata, identity, IDENTITY_FIELDS), 'Hidden query identity or schema differs from the cell')
            rpc = metadata['rpc']
            require(isinstance(rpc, dict) and rpc.keys() == {'request_id', 'type', 'step', 'evaluation_id', 'trial_id'} and
                    rpc['request_id'] == row['request_id'] and rpc['type'] == RPC_TYPES[row['rpc']] and
                    isinstance(rpc['evaluation_id'], str) and rpc['evaluation_id'] and type(rpc['step']) is int,
                    'Hidden RPC type or identity differs from alignment')
            if rpc['type'] == 'call':
                require(rpc['step'] == index and isinstance(rpc['trial_id'], str) and rpc['trial_id'],
                        'Expected CALL trial identity and sequential inference step')
            else:
                require(rpc['step'] == 0 and rpc['trial_id'] is None, 'Unexpected INFER wire step or trial ID')
            if previous_rpc is not None:
                require(same_fields(rpc, previous_rpc, ('evaluation_id', 'trial_id', 'type')),
                        'RPC evaluation ID, trial ID or transport changed within the cell')
            inspect_clocks(row, metadata['timing'], previous)
            require(raw.json_bytes(metadata['arrays']) == raw.json_bytes(ARRAY_MANIFEST),
                    'Hidden array manifest differs from the capture contract')
            inspect_pack(chunk / 'arrays.npz', actions[start:end])
            previous, previous_rpc = row, rpc
        except ERRORS as exc:
            raise ValueError(f'query-{index:06d}: {exc}') from exc


def inspect_cell(cell, round_name, task, selector, layout, previous=None):
    try:
        raw.real_directory(cell)
        episode_before = file_stats(cell, {'episode.json'})['episode.json']
        episode, seed = raw.inspect_episode(cell, round_name, task, selector, layout)
        provenance = episode['raw_rollout']
        require(seed == expected_seed(round_name, task, selector, layout, provenance['dataset']),
                'Policy seed differs from the campaign cell plan')
        suffix = 'success' if episode['success'] else 'fail'
        steps = episode['steps']
        queries = query_count(steps)
        names = expected_files(suffix, queries)
        check_tree(cell, suffix, queries)
        initial = file_stats(cell, names)
        require(episode_before == initial['episode.json'], 'Episode changed during verification')
        evidence = {
            'version': VERSION, 'id': provenance['episode_id'], 'dataset': provenance['dataset'],
            'policy_seed': seed, 'steps': steps, 'verdict': episode['real_verdict']['verdict'],
            'simulator_success': episode['success'], 'queries': queries, 'files': raw.file_digests(cell, names),
        }
        cached = (isinstance(previous, dict) and previous.keys() == evidence.keys() | {'frames'} and
                  all(previous[key] == value for key, value in evidence.items()) and
                  type(previous['frames']) is int and previous['frames'] > 0)
        if cached:
            evidence['frames'] = previous['frames']
        else:
            raw.inspect_traj(cell / 'traj.npz', steps)
            raw.inspect_state(cell / 'objstate.npz', steps, task, selector, layout)
            decoded_frames = {raw.inspect_video(cell / f'rollout_cam_{camera}_{suffix}.mp4') for camera in raw.CAMERAS}
            require(len(decoded_frames) == 1, 'Camera videos have different decoded frame counts')
            evidence['frames'] = decoded_frames.pop()
            identity = {'round': round_name, 'task': task, 'selector': selector, 'layout': layout,
                        'policy_seed': seed, 'dataset': provenance['dataset']}
            inspect_probe(cell, identity, steps, evidence['frames'])
        check_tree(cell, suffix, queries)
        require(initial == file_stats(cell, names), 'Cell changed during verification')
        return evidence, cached
    except ERRORS as exc:
        raise ValueError(f'{cell}: {exc}') from exc


def totals_for(records):
    total, counts = raw.summarize(records)
    total['queries'] = sum(record['queries'] for record in records)
    for record in records:
        counts[record['id'].split('/')[1]].setdefault('queries', 0)
        counts[record['id'].split('/')[1]]['queries'] += record['queries']
    return total, counts


def seal_round(root, round_name, workers):
    require(root.name == DATASET, f'Sealing requires the production dataset root {DATASET}')
    tree = raw.round_tree(root, round_name)
    with raw.locked(raw.round_lock(root, round_name)):
        if os.path.lexists(tree / raw.INTEGRITY):
            return verify_round(tree, round_name, None, workers)
        round_cells = list(raw.cells(tree, sealed=False))
        receipts = raw.round_lock(root, round_name).parent / 'cells'

        def inspect(spec):
            task, selector, layout, cell = spec
            receipt_path = receipts / raw.cell_path(task, selector, layout).with_suffix('.json')
            evidence, cached = inspect_cell(cell, round_name, task, selector, layout, raw.read_receipt(receipt_path))
            require(evidence['dataset'] == root.name, f'{cell}: dataset differs from the production root')
            if not cached:
                raw.write_atomic(receipt_path, raw.json_bytes(evidence))
            return evidence, cached

        with ThreadPoolExecutor(max_workers=workers) as pool:
            inspected = list(pool.map(inspect, round_cells))
        records = [record for record, _ in inspected]
        manifest = raw.manifest_for(records)
        totals, counts = totals_for(records)
        encoded = raw.json_bytes({
            'version': VERSION, 'schema': SCHEMA, 'round': round_name, 'dataset': DATASET,
            'sha256_manifest': raw.sha256_bytes(manifest), 'totals': totals, 'by_task': counts, 'episodes': records,
        })
        with tempfile.TemporaryDirectory(dir=tree.parent, prefix=f'.probe-seal-{round_name}-') as tmp:
            seal = Path(tmp) / raw.INTEGRITY
            raw.write_atomic(seal / raw.MANIFEST, manifest)
            raw.write_atomic(seal / raw.INVENTORY, encoded)
            require(not os.path.lexists(tree / raw.INTEGRITY), f'Seal already exists: {tree}')
            seal.rename(tree / raw.INTEGRITY)
        return {'round': round_name, 'seal': raw.sha256_bytes(encoded), 'totals': totals, 'by_task': counts,
                'verified_cell_receipts_reused': sum(cached for _, cached in inspected)}


def read_seal(tree, round_name, expected_digest=None):
    raw.real_directory(tree)
    integrity = tree / raw.INTEGRITY
    raw.real_directory(integrity)
    raw.check_names(integrity, {raw.MANIFEST, raw.INVENTORY})
    inventory_path, manifest_path = integrity / raw.INVENTORY, integrity / raw.MANIFEST
    raw.pristine_file(inventory_path)
    raw.pristine_file(manifest_path)
    encoded = inventory_path.read_bytes()
    digest = raw.sha256_bytes(encoded)
    require(expected_digest is None or digest == expected_digest,
            f'{tree}: seal {digest} differs from source {expected_digest}')
    inventory = raw.json_read(encoded)
    require(isinstance(inventory, dict) and inventory.get('version') == VERSION and inventory.get('schema') == SCHEMA
            and inventory.get('round') == round_name and inventory.get('dataset') == DATASET,
            f'{tree}: unsupported probe seal schema, dataset or round')
    manifest = manifest_path.read_bytes()
    require(raw.sha256_bytes(manifest) == inventory['sha256_manifest'], f'{tree}: checksum manifest does not match seal')
    return inventory, digest, manifest


def verify_round(tree, round_name, expected_digest, workers):
    inventory, digest, manifest = read_seal(tree, round_name, expected_digest)
    round_cells = list(raw.cells(tree, sealed=True))
    records = inventory['episodes']
    require(isinstance(records, list) and len(records) == len(round_cells), 'Seal episode count differs from the canonical grid')
    by_id = {record['id']: record for record in records}
    expected_ids = {f'{round_name}/{raw.cell_path(task, selector, layout).as_posix()}'
                    for task, selector, layout, _ in round_cells}
    require(by_id.keys() == expected_ids, 'Seal episodes do not match the canonical layout grid')
    require(raw.manifest_for(records) == manifest, 'Checksum paths or digests differ from the seal inventory')
    totals, counts = totals_for(records)
    require(totals == inventory['totals'] and counts == inventory['by_task'], 'Counts differ from the seal inventory')

    def verify(spec):
        task, selector, layout, cell = spec
        identity = f'{round_name}/{raw.cell_path(task, selector, layout).as_posix()}'
        record = by_id[identity]
        steps, queries = record['steps'], record['queries']
        require(record['version'] == VERSION and record['dataset'] == DATASET and
                type(record['policy_seed']) is int and record['policy_seed'] == expected_seed(round_name, task, selector, layout, DATASET) and
                type(steps) is int and 0 < steps <= raw.SCORE_LIMITS[task] and
                type(queries) is int and queries == query_count(steps) and
                record['verdict'] in ('pass', 'fail') and type(record['simulator_success']) is bool and
                type(record['frames']) is int and record['frames'] > 0, f'{identity}: invalid sealed cell evidence')
        suffix = 'success' if record['simulator_success'] else 'fail'
        names = expected_files(suffix, queries)
        require(record['files'].keys() == names and
                all(type(attrs['bytes']) is int and attrs['bytes'] > 0 and raw.SHA_RE.fullmatch(attrs['sha256'])
                    for attrs in record['files'].values()), f'{identity}: invalid sealed paths, sizes or digests')
        check_tree(cell, suffix, queries)
        initial = file_stats(cell, names)
        actual = raw.file_digests(cell, names)
        different = sorted(name for name in names if actual[name] != record['files'][name])
        require(not different, f'{cell}: SHA-256 or size differs for {different}')
        check_tree(cell, suffix, queries)
        require(initial == file_stats(cell, names), f'{cell}: cell changed during verification')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(verify, round_cells):
            pass
    return {'round': round_name, 'seal': digest, 'totals': totals, 'by_task': counts}


def prepare_destination(root, round_name, digest, workers):
    final = raw.round_tree(root, round_name)
    if os.path.lexists(final):
        return {'state': 'published', **verify_round(final, round_name, digest, workers)}
    claim = raw.round_lock(root, round_name).with_name('incoming-seal')
    if os.path.lexists(claim):
        raw.pristine_file(claim)
        require(claim.read_text().strip() == digest, f'{claim}: another seal already owns this round')
    else:
        raw.write_atomic(claim, f'{digest}\n'.encode())
    stage = raw.staging_tree(root, round_name)
    stage.mkdir(parents=True, exist_ok=True)
    raw.real_directory(stage)
    return {'state': 'incoming'}


def publish_destination(root, round_name, digest, workers):
    final = raw.round_tree(root, round_name)
    if os.path.lexists(final):
        return {'state': 'published', **verify_round(final, round_name, digest, workers)}
    claim = raw.round_lock(root, round_name).with_name('incoming-seal')
    raw.pristine_file(claim)
    require(claim.read_text().strip() == digest, f'{claim}: another seal already owns this round')
    stage = raw.staging_tree(root, round_name)
    result = verify_round(stage, round_name, digest, workers)
    require(not os.path.lexists(final), f'Final round already exists: {final}')
    stage.rename(final)
    return {'state': 'published', **result}


RECEIVER_BOOTSTRAP = '''
import json, sys, types
raw_source, probe_source = json.load(sys.stdin)
module = types.ModuleType('_pi05_probe_raw_sync')
module.__file__ = 'raw_sync.py'
sys.modules[module.__name__] = module
exec(compile(raw_source, module.__file__, 'exec'), vars(module))
exec(compile(probe_source, 'probe_verify.py', 'exec'), {'__name__': '__main__', '__file__': 'probe_verify.py'})
'''


def remote_control(host, port, command, *args):
    remote_command = shlex.join(['python3', '-B', '-c', RECEIVER_BOOTSTRAP, command, *map(str, args)])
    sources = [Path(raw.__file__).read_text(), Path(__file__).read_text()]
    output = raw.run([*raw.ssh_options(port), host, remote_command], capture_output=True, input=json.dumps(sources))
    return raw.json_read(output)


def sync_round(args):
    source_tree = raw.round_tree(args.source_root, args.round)
    remote_source = args.source == 'slurm'
    common = ['--round', args.round, '--workers', args.workers]
    if remote_source:
        origin = remote_control(args.slurm_host, args.slurm_port, 'read-seal', '--tree', source_tree, '--round', args.round)
        digest = origin['seal']
        source = f'{args.slurm_host}:{source_tree}'
    else:
        _, digest, _ = read_seal(source_tree, args.round)
        source = str(source_tree)
    require(raw.SHA_RE.fullmatch(digest), 'Invalid source seal digest')
    a100 = [args.a100_host, args.a100_port]
    remote_args = ['--root', args.a100_root, '--seal', digest, *common]
    with raw.locked(raw.round_lock(args.local_root, args.round)):
        local = prepare_destination(args.local_root, args.round, digest, args.workers)
        local_pending = local['state'] == 'incoming'
        if local_pending:
            local_tree = raw.staging_tree(args.local_root, args.round)
            raw.sync_files(source, local_tree, port=args.slurm_port if remote_source else None, checksum=args.checksum)
            local = verify_round(local_tree, args.round, digest, args.workers)
        else:
            local_tree = raw.round_tree(args.local_root, args.round)
        a100_state = remote_control(*a100, 'prepare-destination', *remote_args)
        if a100_state['state'] == 'incoming':
            a100_stage = raw.staging_tree(args.a100_root, args.round)
            guard = raw.round_lock(args.a100_root, args.round), raw.round_tree(args.a100_root, args.round)
            try:
                raw.sync_files(local_tree, f'{args.a100_host}:{a100_stage}', port=args.a100_port,
                               guard=guard, checksum=args.checksum)
            except ValueError:
                a100_state = remote_control(*a100, 'prepare-destination', *remote_args)
                if a100_state['state'] != 'published':
                    raise
            if a100_state['state'] == 'incoming':
                a100_state = remote_control(*a100, 'publish-destination', *remote_args)
        require(a100_state['state'] == 'published' and a100_state['seal'] == digest,
                'A100 did not independently verify and publish the source seal')
        if local_pending:
            final = raw.round_tree(args.local_root, args.round)
            require(not os.path.lexists(final), f'Final round already exists: {final}')
            local_tree.rename(final)
    return {'round': args.round, 'seal': digest, 'totals': local['totals'], 'by_task': local['by_task'],
            'local': str(raw.round_tree(args.local_root, args.round)),
            'a100': f'{args.a100_host}:{raw.round_tree(args.a100_root, args.round)}'}


def options_round(parser, workers=False):
    parser.add_argument('--round', choices=ROUNDS, required=True)
    if workers:
        parser.add_argument('--workers', type=int, default=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    cell = commands.add_parser('verify-cell', help='Validate raw outputs and aligned hidden capture for one cell')
    options_round(cell)
    cell.add_argument('--cell', type=raw.absolute_path, required=True)
    cell.add_argument('--task', choices=raw.TASKS, required=True)
    cell.add_argument('--selector', type=int, choices=range(3), required=True)
    cell.add_argument('--layout', type=int, required=True)
    cell.add_argument('--receipt', type=raw.absolute_path)
    seal = commands.add_parser('seal-round', help='Validate the full 1020-cell grid and atomically seal it')
    options_round(seal, workers=True)
    seal.add_argument('--source-root', type=raw.absolute_path, default=SOURCE_ROOT)
    verify = commands.add_parser('verify-round', help='Check the complete sealed tree and SHA-256 of every file')
    options_round(verify, workers=True)
    verify.add_argument('--tree', type=raw.absolute_path, required=True)
    verify.add_argument('--seal')
    sync = commands.add_parser('sync-round', help='Replicate a sealed round to the workstation and A100')
    options_round(sync, workers=True)
    sync.add_argument('--source', choices=('slurm', 'local'), default='slurm')
    sync.add_argument('--source-root', type=raw.absolute_path, default=SOURCE_ROOT)
    sync.add_argument('--local-root', type=raw.absolute_path, default=raw.LOCAL_DELIVERY)
    sync.add_argument('--a100-root', type=raw.absolute_path, default=raw.A100_DELIVERY)
    sync.add_argument('--slurm-host', type=raw.remote_host, default='hehexie@112.49.20.163')
    sync.add_argument('--a100-host', type=raw.remote_host, default='root@113.56.214.18')
    sync.add_argument('--slurm-port', type=int, default=65301)
    sync.add_argument('--a100-port', type=int, default=41275)
    sync.add_argument('--checksum', action='store_true')
    read = commands.add_parser('read-seal', help='Read the SHA-256 identity of the sealed inventory')
    options_round(read)
    read.add_argument('--tree', type=raw.absolute_path, required=True)
    for name in ('prepare-destination', 'publish-destination'):
        received = commands.add_parser(name, help='Internal receiver operation')
        options_round(received, workers=True)
        received.add_argument('--root', type=raw.absolute_path, required=True)
        received.add_argument('--seal', required=True)
    args = parser.parse_args()
    if hasattr(args, 'workers') and not 1 <= args.workers <= 32:
        parser.error('--workers must be in 1..32')
    if getattr(args, 'seal', None) is not None and not raw.SHA_RE.fullmatch(args.seal):
        parser.error('--seal must be a SHA-256 hex digest')
    try:
        if args.command == 'verify-cell':
            require(0 <= args.layout < raw.TASKS[args.task], f'Layout out of range for {args.task}')
            previous = None
            if args.receipt is not None:
                require(not args.receipt.resolve().is_relative_to(args.cell.resolve()), 'Receipt must be outside the raw cell')
                previous = raw.read_receipt(args.receipt)
            result, cached = inspect_cell(args.cell, args.round, args.task, args.selector, args.layout, previous)
            if args.receipt is not None and not cached:
                raw.write_atomic(args.receipt, raw.json_bytes(result))
        elif args.command == 'seal-round':
            result = seal_round(args.source_root, args.round, args.workers)
        elif args.command == 'verify-round':
            result = verify_round(args.tree, args.round, args.seal, args.workers)
        elif args.command == 'read-seal':
            _, digest, _ = read_seal(args.tree, args.round)
            result = {'round': args.round, 'seal': digest}
        elif args.command == 'sync-round':
            result = sync_round(args)
        else:
            operation = prepare_destination if args.command == 'prepare-destination' else publish_destination
            with raw.locked(raw.round_lock(args.root, args.round)):
                result = operation(args.root, args.round, args.seal, args.workers)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except ERRORS as exc:
        print(f'probe_verify: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

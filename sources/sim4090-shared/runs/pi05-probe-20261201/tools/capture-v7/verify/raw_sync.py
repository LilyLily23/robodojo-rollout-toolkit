#!/usr/bin/env python3
"""Validate, seal and replicate autonomous RoboDojo rollout rounds."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from zipfile import BadZipFile


TASKS = {
    'build_tower': 55,
    'fold_clothes': 55,
    'make_kong': 65,
    'pour_liquid_into_cup': 55,
    'put_bottles_into_dustbin': 55,
    'stack_bowls': 55,
}
CAMERAS = ('head', 'left_wrist', 'right_wrist')
ROUNDS = tuple(f'round-{number:02}' for number in range(1, 7))
SCORE_LIMITS = dict(zip(TASKS, (1050, 500, 600, 400, 700, 800)))
SCHEMA_VERSION = 1
INTEGRITY = '_integrity'
INVENTORY = 'inventory.json'
MANIFEST = 'SHA256SUMS'
SHA_RE = re.compile(r'[a-f0-9]{64}')
SLURM_ROOT = Path('/shared/public/hehexie/Sim/runs/raw-20261201')
LOCAL_DELIVERY = Path('/media/star/Work/Sim/delivery_20261201')
A100_DELIVERY = Path('/mnt/public/hhx/Sim/delivery_20261201')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def no_constants(value):
    raise ValueError(f'Non-finite JSON number {value}')


def unique_object(items):
    result = {}
    for name, value in items:
        require(name not in result, f'Duplicate JSON key {name}')
        result[name] = value
    return result


def json_read(data):
    return json.loads(data, parse_constant=no_constants, object_pairs_hook=unique_object)


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def sha256_file(path):
    with path.open('rb') as src:
        digest = hashlib.sha256()
        for chunk in iter(lambda: src.read(1024 * 1024), b''):
            digest.update(chunk)
        return digest.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as tmp:
        temporary_path = Path(tmp.name)
        tmp.write(content)
    try:
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


@contextmanager
def locked(path):
    require(path.resolve() == path.absolute(), f'Expected a direct lock path: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def real_directory(path):
    require(path.resolve() == path.absolute() and path.is_dir(), f'Expected a direct directory: {path}')


def directories(path, expected):
    actual = set()
    for child in path.iterdir():
        require(stat.S_ISDIR(child.lstat().st_mode), f'Unexpected path {child}')
        actual.add(child.name)
    need = set(expected)
    require(actual == need, f'{path}: missing {sorted(need - actual)[:10]}, unexpected {sorted(actual - need)[:10]}')


def cell_path(task, selector, layout):
    return Path(task, f'selector{selector}', f'layout{layout}')


def cells(tree, sealed):
    real_directory(tree)
    directories(tree, list(TASKS) + ([INTEGRITY] if sealed else []))
    for task, count in TASKS.items():
        directories(tree / task, (f'selector{i}' for i in range(3)))
        for selector in range(3):
            directories(tree / task / f'selector{selector}', (f'layout{i}' for i in range(count)))
            for layout in range(count):
                yield task, selector, layout, tree / cell_path(task, selector, layout)


def pristine_file(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_size > 0, f'Expected a nonempty regular file: {path}')
    return info


def names_for(suffix):
    return {'episode.json', 'traj.npz', 'objstate.npz'} | {
        f'rollout_cam_{camera}_{suffix}.mp4' for camera in CAMERAS
    }


def check_names(cell, expected):
    actual = {path.name for path in cell.iterdir()}
    require(actual == expected, f'{cell}: missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}')


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def check_provenance(episode, round_name, task, selector, layout):
    identity = f'{round_name}/{cell_path(task, selector, layout).as_posix()}'
    provenance = episode.get('raw_rollout')
    require(isinstance(provenance, dict), 'Missing raw_rollout provenance')
    require(provenance.get('episode_id') == identity and provenance.get('round') == round_name,
            f'Expected raw rollout ID {identity} and round {round_name}')
    require(provenance.get('policy') == 'pi05' and provenance.get('takeover') is False and
            provenance.get('policy_checkpoint') == 'RoboDojo-sim-arx_x5-joint-0/59999',
            'Expected autonomous pi05 checkpoint 59999 with takeover=false')
    dataset = provenance.get('dataset')
    require(isinstance(dataset, str) and re.fullmatch(r'[a-zA-Z0-9_.-]+', dataset) and dataset not in ('.', '..'),
            'Invalid raw_rollout dataset slug')
    seed = provenance.get('policy_seed')
    require(type(seed) is int and 0 < seed < 2**32, 'Expected positive uint32 policy_seed')
    return seed


def inspect_episode(cell, round_name, task, selector, layout):
    episode_path = cell / 'episode.json'
    pristine_file(episode_path)
    episode = json_read(episode_path.read_bytes())
    require(isinstance(episode, dict), 'Episode must be a JSON object')
    require(episode.get('task') == task and type(episode.get('selector')) is int and
            episode['selector'] == selector and type(episode.get('layout')) is int and episode['layout'] == layout,
            'Episode identifiers differ from the expected task, selector and layout')
    seed = check_provenance(episode, round_name, task, selector, layout)
    require(not {'step_hook', 'takeover', 'switch_step', 'switch_frame', 'replay_traj'} & episode.keys(),
            'Episode carries intervention or replay fields')
    steps = episode.get('steps')
    require(episode.get('episode_end') is True and type(steps) is int and 0 < steps <= SCORE_LIMITS[task],
            f'Expected a terminal episode with 1..{SCORE_LIMITS[task]} actions')
    require(type(episode.get('success')) is bool, 'Missing raw simulator success flag')
    require(type(episode.get('server_port')) is int and 1 <= episode['server_port'] <= 65535,
            'Invalid policy server port')
    require(finite_number(episode.get('wall_s')) and episode['wall_s'] >= 0, 'Invalid episode wall time')
    require('final_score' in episode and (episode['final_score'] is None or finite_number(episode['final_score'])),
            'Invalid final_score')
    curve = episode.get('score_curve')
    require(isinstance(curve, list) and len(curve) == steps // 25, 'Unexpected number of score-curve samples')
    for index, point in enumerate(curve, start=1):
        require(isinstance(point, list) and len(point) == 2 and point[0] == 25 * index and
                (point[1] is None or finite_number(point[1])), 'Malformed score-curve sample')
    verdict = episode.get('real_verdict')
    require(isinstance(verdict, dict) and verdict.get('verdict') in ('pass', 'fail'),
            'Missing conclusive simulator real_verdict')
    reward = verdict.get('reward')
    require(verdict.get('source') == 'env.reward_manager.get_reward(final_check=True)[0]' and
            verdict.get('take_action_cnt') == steps and finite_number(reward) and
            verdict.get('pass_threshold') == 0.999 and (reward > 0.999) == (verdict['verdict'] == 'pass'),
            'Final reward details do not match the verdict and episode')
    return episode, seed


def file_digests(cell, names):
    digests = {}
    for name in sorted(names):
        path = cell / name
        before = pristine_file(path)
        digest = sha256_file(path)
        after = pristine_file(path)
        require((before.st_ino, before.st_size, before.st_mtime_ns) ==
                (after.st_ino, after.st_size, after.st_mtime_ns), f'File changed while hashing: {path}')
        digests[name] = {'sha256': digest, 'bytes': after.st_size}
    return digests


def inspect_traj(path, steps):
    import numpy as np

    widths = {}
    for side in ('left', 'right'):
        widths.update({
            f'action_{side}_arm_joint_state': 6,
            f'state_{side}_arm_joint_state': 6,
            f'action_{side}_ee_joint_state': 1,
            f'ee_{side}_arm_joint_state': 7,
        })
    with np.load(path, allow_pickle=False) as traj:
        require(set(traj.files) == widths.keys() and len(traj.files) == len(widths),
                'Unexpected trajectory fields')
        for key, width in widths.items():
            array = traj[key]
            require(array.shape == (steps, width) and array.dtype == np.float64 and np.isfinite(array).all(),
                    f'Invalid trajectory array {key}')


def inspect_state(path, steps, task, selector, layout):
    import numpy as np

    def array(name, shape, kind, finite=True):
        value = bundle[name]
        consumed.add(name)
        require(value.ndim == len(shape) and all(want is None or got == want for got, want in zip(value.shape, shape))
                and value.dtype.kind in kind, f'Invalid state array {name}: {value.shape}, {value.dtype}')
        if finite:
            require(np.isfinite(value).all(), f'Non-finite values in {name}')
        return value

    def metadata(name, expected_type):
        value = json_read(array(name, (), 'U', finite=False).item())
        require(isinstance(value, expected_type), f'Invalid state metadata {name}')
        if expected_type is list:
            require(all(isinstance(entry, str) and entry for entry in value), f'Invalid name list {name}')
        return value

    consumed = set()
    key_order = ['left_arm_joint_state', 'right_arm_joint_state', 'left_ee_joint_state', 'right_ee_joint_state']
    with np.load(path, allow_pickle=False) as bundle:
        require(len(bundle.files) == len(set(bundle.files)), 'Duplicate object-state arrays')
        meta = metadata('meta', dict)
        expected = {'task': task, 'selector': selector, 'layout': layout, 'quat_convention': 'wxyz',
                    'n_steps': steps, 'record_every': 1, 'particle_every': 1, 'replay_traj': None,
                    'objstate_steps': None, 'robot_keys': key_order}
        require(all(key in meta and meta[key] == want for key, want in expected.items()),
                'Object state identity or every-step autonomous recording metadata is invalid')
        step_idx = array('step_idx', (steps,), 'iu')
        require(np.array_equal(step_idx, np.arange(1, steps + 1)), 'Object state must cover every action step')
        rigid = metadata('rigid_names', list)
        require(len(metadata('rigid_inst_names', list)) == len(rigid), 'Rigid names and instances differ')
        articulations = metadata('art_names', list)
        require(len(metadata('art_inst_names', list)) == len(articulations), 'Articulation names and instances differ')
        max_dof = array('art_max_dof', (), 'iu').item()
        require(not articulations and max_dof == 0, 'Unexpected articulation state for this task set')
        garments = metadata('garment_names', list)
        fluids = metadata('fluid_names', list)
        robots = metadata('robot_names', list)
        metadata('appearance', dict)
        require(len(rigid) == {'build_tower': 8, 'fold_clothes': 0, 'make_kong': 22,
                              'pour_liquid_into_cup': 2, 'put_bottles_into_dustbin': 4, 'stack_bowls': 3}[task],
                'Unexpected number of rigid state objects')
        require(len(garments) == (task == 'fold_clothes') and len(fluids) == (task == 'pour_liquid_into_cup'),
                'Missing or unexpected garment/fluid state')
        for key in ('rigid_pos', 'rigid_quat', 'rigid_linvel', 'rigid_angvel'):
            array(key, (steps, len(rigid), 4 if key == 'rigid_quat' else 3), 'f')
        kong = task == 'make_kong'
        arm_width = 7 if kong else 6
        require(robots[:2] == key_order[:2] and len(robots) == (3 if kong else 2) and
                (not kong or robots[2] in ('support_arm0', 'support_arm0_joint_state')),
                f'Unexpected robot state order: {robots}')
        require(array('robot_arm_width', (), 'iu').item() == arm_width and
                array('robot_grip_width', (), 'iu').item() == 2, 'Unexpected robot DOF widths')
        for key in ('robot_arm_pos', 'robot_arm_vel'):
            value = array(key, (steps, len(robots), arm_width), 'f', finite=not kong)
            if kong:
                require(np.isfinite(value[:, :, :6]).all() and np.isfinite(value[:, 2, 6]).all() and
                        np.isnan(value[:, :2, 6]).all(), f'Invalid active values or padding in {key}')
        for key in ('robot_grip_pos', 'robot_grip_vel'):
            array(key, (steps, len(robots), 2), 'f')
        if kong:
            for key in ('task_support_qlen', 'task_support_qtimes', 'task_support_checked'):
                array(key, (steps,), 'iu')
        if garments:
            array('garment_root', (steps, 1, 7), 'f')
            points = array('garment_0_points', (steps, None, 3), 'f')
            require(points.shape[1] > 0, 'No garment vertices recorded')
        if fluids:
            require(np.array_equal(array('fluid_step_idx', (steps,), 'iu'), step_idx),
                    'Fluid particle frames must cover every action step')
            particles = array('fluid_0_particles', (steps, None, 3), 'f')
            require(particles.shape[1] > 0, 'No liquid particles recorded')
        require(set(bundle.files) == consumed, f'Unexpected object state arrays: {sorted(set(bundle.files) - consumed)}')


def tool(name):
    path = shutil.which(name)
    if path is None:
        workstation_tool = Path('/home/star/miniconda3/envs/RoboDojo/bin') / name
        if workstation_tool.is_file():
            path = str(workstation_tool)
    require(path, f'{name} is required for video verification')
    return path


def run(command, **options):
    result = subprocess.run(command, text=True, **options)
    if result.returncode:
        detail = f': {result.stderr.strip()[:1000]}' if result.stderr else ''
        raise ValueError(f'{command[0]} exited {result.returncode}{detail}')
    return result.stdout


def inspect_video(path):
    document = json_read(run([
        tool('ffprobe'), '-v', 'error', '-show_entries',
        'stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames', '-of', 'json', str(path),
    ], capture_output=True, timeout=60))
    streams = document['streams']
    require(len(streams) == 1 and streams[0]['codec_type'] == 'video', f'Expected exactly one video stream: {path}')
    stream = streams[0]
    require(stream['codec_name'] == 'h264' and (stream['width'], stream['height']) == (640, 480) and
            Fraction(stream['avg_frame_rate']) == 25, f'Unexpected video encoding: {path}')
    progress = run([
        tool('ffmpeg'), '-nostdin', '-v', 'error', '-xerror', '-err_detect', 'explode',
        '-threads', '1', '-i', str(path), '-map', '0:v:0', '-an', '-sn', '-dn',
        '-progress', 'pipe:1', '-f', 'null', '-',
    ], capture_output=True, timeout=180)
    frames = [int(line.split('=', 1)[1]) for line in progress.splitlines() if line.startswith('frame=')]
    require(frames and frames[-1] > 0 and 'progress=end' in progress.splitlines() and
            frames[-1] == int(stream['nb_frames']), f'Video did not decode its declared frame count: {path}')
    return frames[-1]


def inspect_cell(cell, round_name, task, selector, layout, previous=None):
    try:
        real_directory(cell)
        episode, seed = inspect_episode(cell, round_name, task, selector, layout)
        suffix = 'success' if episode['success'] else 'fail'
        names = names_for(suffix)
        check_names(cell, names)
        initial_stats = {name: (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                         for name in names for info in (pristine_file(cell / name),)}
        evidence = {
            'version': SCHEMA_VERSION,
            'id': episode['raw_rollout']['episode_id'],
            'dataset': episode['raw_rollout']['dataset'],
            'policy_seed': seed,
            'steps': episode['steps'],
            'verdict': episode['real_verdict']['verdict'],
            'simulator_success': episode['success'],
            'files': file_digests(cell, names),
        }
        cached = (isinstance(previous, dict) and previous.keys() == evidence.keys() | {'frames'} and
                  all(previous[key] == value for key, value in evidence.items()) and
                  type(previous['frames']) is int and previous['frames'] > 0)
        if cached:
            evidence['frames'] = previous['frames']
        else:
            inspect_traj(cell / 'traj.npz', episode['steps'])
            inspect_state(cell / 'objstate.npz', episode['steps'], task, selector, layout)
            frames = {inspect_video(cell / f'rollout_cam_{camera}_{suffix}.mp4') for camera in CAMERAS}
            require(len(frames) == 1, 'The cameras have different decoded frame counts')
            evidence['frames'] = frames.pop()
        check_names(cell, names)
        end_stats = {name: (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                     for name in names for info in (pristine_file(cell / name),)}
        require(initial_stats == end_stats, 'Cell changed during verification')
        return evidence, cached
    except (OSError, ValueError, TypeError, KeyError, OverflowError, EOFError, BadZipFile, subprocess.TimeoutExpired) as exc:
        raise ValueError(f'{cell}: {exc}') from exc


def round_tree(root, round_name):
    return root / 'raw' / round_name


def round_lock(root, round_name):
    return root / '.raw-sync' / round_name / 'round.lock'


def summarize(records):
    counts = {task: dict.fromkeys(('pass', 'fail'), 0) for task in TASKS}
    total = dict.fromkeys(('episodes', 'files', 'bytes', 'pass', 'fail'), 0)
    for record in records:
        task = record['id'].split('/')[1]
        counts[task][record['verdict']] += 1
        total[record['verdict']] += 1
        total['episodes'] += 1
        total['files'] += len(record['files'])
        total['bytes'] += sum(value['bytes'] for value in record['files'].values())
    return total, counts


def manifest_for(records):
    files = {}
    for record in records:
        relative = record['id'].split('/', 1)[1]
        for name, attrs in record['files'].items():
            files[f'{relative}/{name}'] = attrs['sha256']
    return ''.join(f'{files[name]}  {name}\n' for name in sorted(files)).encode()


def read_receipt(path):
    try:
        pristine_file(path)
        return json_read(path.read_bytes())
    except (OSError, ValueError):
        return None


def seal_round(root, round_name, workers):
    tree = round_tree(root, round_name)
    with locked(round_lock(root, round_name)):
        if os.path.lexists(tree / INTEGRITY):
            return verify_round(tree, round_name, None, workers)
        round_cells = list(cells(tree, sealed=False))
        receipts = root / '.raw-sync' / round_name / 'cells'

        def inspect(spec):
            task, selector, layout, cell = spec
            receipt_path = receipts / cell_path(task, selector, layout).with_suffix('.json')
            evidence, cached = inspect_cell(cell, round_name, task, selector, layout, read_receipt(receipt_path))
            if not cached:
                write_atomic(receipt_path, json_bytes(evidence))
            return evidence, cached

        with ThreadPoolExecutor(max_workers=workers) as pool:
            inspected = list(pool.map(inspect, round_cells))
        records = [evidence for evidence, _ in inspected]
        dataset = {record['dataset'] for record in records}
        require(dataset == {root.name}, f'Expected dataset {root.name}, found {sorted(dataset)}')
        require(len({record['policy_seed'] for record in records}) == len(records), 'Duplicate policy seeds in round')
        manifest = manifest_for(records)
        total, counts = summarize(records)
        inventory = {
            'version': SCHEMA_VERSION, 'round': round_name, 'dataset': root.name,
            'sha256_manifest': sha256_bytes(manifest), 'totals': total, 'by_task': counts,
            'episodes': records,
        }
        encoded = json_bytes(inventory)
        with tempfile.TemporaryDirectory(dir=tree.parent, prefix=f'.seal-{round_name}-') as tmp:
            metadata_dir = Path(tmp) / INTEGRITY
            write_atomic(metadata_dir / MANIFEST, manifest)
            write_atomic(metadata_dir / INVENTORY, encoded)
            require(not os.path.lexists(tree / INTEGRITY), f'Seal already exists: {tree}')
            metadata_dir.rename(tree / INTEGRITY)
        return {'round': round_name, 'seal': sha256_bytes(encoded), 'totals': total, 'by_task': counts,
                'verified_cell_receipts_reused': sum(cached for _, cached in inspected)}


def read_seal(tree, round_name, expected_digest=None):
    real_directory(tree / INTEGRITY)
    check_names(tree / INTEGRITY, {MANIFEST, INVENTORY})
    inventory_path = tree / INTEGRITY / INVENTORY
    manifest_path = tree / INTEGRITY / MANIFEST
    pristine_file(inventory_path)
    pristine_file(manifest_path)
    raw = inventory_path.read_bytes()
    digest = sha256_bytes(raw)
    require(expected_digest is None or digest == expected_digest,
            f'{tree}: seal {digest} differs from source {expected_digest}')
    inventory = json_read(raw)
    require(inventory['version'] == SCHEMA_VERSION and inventory['round'] == round_name,
            f'{tree}: unsupported seal schema or round')
    manifest = manifest_path.read_bytes()
    require(sha256_bytes(manifest) == inventory['sha256_manifest'], f'{tree}: checksum manifest does not match seal')
    return inventory, digest, manifest


def verify_round(tree, round_name, expected_digest, workers):
    inventory, digest, manifest = read_seal(tree, round_name, expected_digest)
    by_id = {}
    seeds = set()
    for record in inventory['episodes']:
        identity = record['id']
        require(identity not in by_id and record['version'] == SCHEMA_VERSION and
                record['dataset'] == inventory['dataset'], 'Inconsistent or duplicate cell record in seal')
        seed = record['policy_seed']
        require(type(seed) is int and 0 < seed < 2**32 and seed not in seeds, 'Invalid or duplicate policy seed in seal')
        seeds.add(seed)
        require(record['verdict'] in ('pass', 'fail') and type(record['simulator_success']) is bool and
                type(record['steps']) is int and record['steps'] > 0 and
                type(record['frames']) is int and record['frames'] > 0, 'Invalid evidence in seal')
        suffix = 'success' if record['simulator_success'] else 'fail'
        require(set(record['files']) == names_for(suffix), f'{identity}: unexpected archived files')
        require(all(type(attrs['bytes']) is int and attrs['bytes'] > 0 and SHA_RE.fullmatch(attrs['sha256'])
                    for attrs in record['files'].values()), f'{identity}: malformed file digest or size')
        by_id[identity] = record
    round_cells = list(cells(tree, sealed=True))
    expected_ids = {f'{round_name}/{cell_path(task, selector, layout).as_posix()}'
                    for task, selector, layout, _ in round_cells}
    require(by_id.keys() == expected_ids, f'{tree}: seal episodes do not match the canonical layout grid')
    require(manifest_for(by_id.values()) == manifest, f'{tree}: inconsistent checksum paths or digests in seal')
    totals, counts = summarize(by_id.values())
    require(totals == inventory['totals'] and counts == inventory['by_task'], f'{tree}: inconsistent counts in seal')

    def verify(spec):
        task, selector, layout, cell = spec
        identity = f'{round_name}/{cell_path(task, selector, layout).as_posix()}'
        record = by_id[identity]
        require(record['steps'] <= SCORE_LIMITS[task], f'{identity}: step count exceeds the task limit')
        names = set(record['files'])
        check_names(cell, names)
        actual = file_digests(cell, names)
        different = sorted(name for name in names if actual[name] != record['files'][name])
        require(not different, f'{cell}: SHA-256 or size differs for {different}')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(verify, round_cells):
            pass
    return {'round': round_name, 'seal': digest, 'totals': totals, 'by_task': counts}


def staging_tree(root, round_name):
    return root / 'raw' / f'.incoming-{round_name}'


def prepare_destination(root, round_name, digest, workers):
    final = round_tree(root, round_name)
    if os.path.lexists(final):
        return {'state': 'published', **verify_round(final, round_name, digest, workers)}
    claim = round_lock(root, round_name).with_name('incoming-seal')
    if os.path.lexists(claim):
        pristine_file(claim)
        require(claim.read_text().strip() == digest, f'{claim}: another seal already owns this round')
    else:
        write_atomic(claim, f'{digest}\n'.encode())
    stage = staging_tree(root, round_name)
    stage.mkdir(parents=True, exist_ok=True)
    real_directory(stage)
    return {'state': 'incoming'}


def publish_destination(root, round_name, digest, workers):
    final = round_tree(root, round_name)
    if os.path.lexists(final):
        return {'state': 'published', **verify_round(final, round_name, digest, workers)}
    stage = staging_tree(root, round_name)
    result = verify_round(stage, round_name, digest, workers)
    require(not os.path.lexists(final), f'Final round already exists: {final}')
    stage.rename(final)
    return {'state': 'published', **result}


def ssh_options(port):
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'UpdateHostKeys=no',
            '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4', '-p', str(port)]


def remote_control(host, port, command, *args):
    remote_command = shlex.join(['python3', '-', command, *map(str, args)])
    output = run([*ssh_options(port), host, remote_command], capture_output=True,
                 input=Path(__file__).read_text())
    return json_read(output)


def sync_files(source, target, *, port=None, guard=None, checksum=False):
    options = ['-a', '--protect-args', '--partial-dir=.rsync-partial', '--timeout=300']
    if checksum:
        options.append('--checksum')
    if port is not None:
        options.extend(['-e', shlex.join(ssh_options(port))])
    if guard:
        lock, final = guard
        script = 'test ! -e "$1" && test ! -L "$1" || exit 42; shift; exec rsync "$@"'
        options.extend(['--rsync-path', shlex.join(['flock', str(lock), 'sh', '-c', script, 'raw-sync', str(final)])])
    run(['rsync', *options, '--', f'{source}/', f'{target}/'], capture_output=True)


def sync_round(args):
    source_tree = round_tree(args.source_root, args.round)
    remote_source = args.source == 'slurm'
    common = ['--round', args.round, '--workers', args.workers]
    if remote_source:
        origin = remote_control(args.slurm_host, args.slurm_port, 'read-seal', '--tree', source_tree,
                                '--round', args.round)
        source = f'{args.slurm_host}:{source_tree}'
    else:
        _, digest, _ = read_seal(source_tree, args.round)
        origin = {'seal': digest}
        source = str(source_tree)
    digest = origin['seal']
    require(SHA_RE.fullmatch(digest), 'Invalid source seal digest')
    a100 = [args.a100_host, args.a100_port]
    remote_args = ['--root', args.a100_root, '--seal', digest, *common]
    with locked(round_lock(args.local_root, args.round)):
        local = prepare_destination(args.local_root, args.round, digest, args.workers)
        if local['state'] == 'incoming':
            local_tree = staging_tree(args.local_root, args.round)
            sync_files(source, local_tree, port=args.slurm_port if remote_source else None,
                       checksum=args.checksum)
            local = verify_round(local_tree, args.round, digest, args.workers)
        else:
            local_tree = round_tree(args.local_root, args.round)
        a100_state = remote_control(*a100, 'prepare-destination', *remote_args)
        if a100_state['state'] == 'incoming':
            a100_stage = staging_tree(args.a100_root, args.round)
            try:
                sync_files(local_tree, f'{args.a100_host}:{a100_stage}', port=args.a100_port,
                           guard=(round_lock(args.a100_root, args.round), round_tree(args.a100_root, args.round)),
                           checksum=args.checksum)
            except ValueError:
                # A concurrent sender may already have published identical content.
                a100_state = remote_control(*a100, 'prepare-destination', *remote_args)
                if a100_state['state'] != 'published':
                    raise
            if a100_state['state'] == 'incoming':
                a100_state = remote_control(*a100, 'publish-destination', *remote_args)
        require(a100_state['state'] == 'published' and a100_state['seal'] == digest,
                'A100 did not independently verify and publish the source seal')
        if local.get('state') != 'published':
            final = round_tree(args.local_root, args.round)
            require(not os.path.lexists(final), f'Final round already exists: {final}')
            local_tree.rename(final)
    return {'round': args.round, 'seal': digest, 'totals': local['totals'], 'by_task': local['by_task'],
            'local': str(round_tree(args.local_root, args.round)),
            'a100': f'{args.a100_host}:{round_tree(args.a100_root, args.round)}'}


def absolute_path(value):
    return Path(os.path.abspath(value))


def remote_host(value):
    require(re.fullmatch(r'[a-zA-Z0-9_.-]+@[a-zA-Z0-9][a-zA-Z0-9_.-]*', value),
            f'Invalid SSH host {value}')
    return value


def options_round(parser, workers=False):
    parser.add_argument('--round', choices=ROUNDS, required=True)
    if workers:
        parser.add_argument('--workers', type=int, default=4, help='Parallel verification workers (default 4)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    cell = commands.add_parser('verify-cell', help='Validate the raw six-file cell and fully decode the cameras')
    options_round(cell)
    cell.add_argument('--cell', type=absolute_path, required=True)
    cell.add_argument('--task', choices=TASKS, required=True)
    cell.add_argument('--selector', type=int, choices=range(3), required=True)
    cell.add_argument('--layout', type=int, required=True)
    cell.add_argument('--receipt', type=absolute_path)
    seal = commands.add_parser('seal-round', help='Validate all 1020 cells and write the round inventory and checksums')
    options_round(seal, workers=True)
    seal.add_argument('--source-root', type=absolute_path, default=SLURM_ROOT)
    verify = commands.add_parser('verify-round', help='Independently verify all bytes in an already-sealed round')
    options_round(verify, workers=True)
    verify.add_argument('--tree', type=absolute_path, required=True)
    verify.add_argument('--seal')
    sync = commands.add_parser('sync-round', help='Send one sealed round to local and A100, verify, and publish')
    options_round(sync, workers=True)
    sync.add_argument('--source', choices=('slurm', 'local'), default='slurm')
    sync.add_argument('--source-root', type=absolute_path, default=SLURM_ROOT)
    sync.add_argument('--local-root', type=absolute_path, default=LOCAL_DELIVERY)
    sync.add_argument('--a100-root', type=absolute_path, default=A100_DELIVERY)
    sync.add_argument('--slurm-host', type=remote_host, default='hehexie@112.49.20.163')
    sync.add_argument('--a100-host', type=remote_host, default='root@113.56.214.18')
    sync.add_argument('--slurm-port', type=int, default=65301)
    sync.add_argument('--a100-port', type=int, default=41275)
    sync.add_argument('--checksum', action='store_true', help='Reconcile staged files when hashes failed on a prior sync')
    read = commands.add_parser('read-seal', help='Read the SHA-256 identity of the round attestation')
    options_round(read)
    read.add_argument('--tree', type=absolute_path, required=True)
    for name in ('prepare-destination', 'publish-destination'):
        received = commands.add_parser(name, help='Internal receiver operation')
        options_round(received, workers=True)
        received.add_argument('--root', type=absolute_path, required=True)
        received.add_argument('--seal', required=True)
    args = parser.parse_args()
    if hasattr(args, 'workers') and not 1 <= args.workers <= 32:
        parser.error('--workers must be in 1..32')
    if getattr(args, 'seal', None) and not SHA_RE.fullmatch(args.seal):
        parser.error('--seal must be a SHA-256 hex digest')
    try:
        if args.command == 'verify-cell':
            require(0 <= args.layout < TASKS[args.task], f'Layout out of range for {args.task}')
            previous = None
            if args.receipt:
                require(not args.receipt.resolve().is_relative_to(args.cell.resolve()),
                        'The receipt must be outside the raw cell')
                previous = read_receipt(args.receipt)
            result, cached = inspect_cell(args.cell, args.round, args.task, args.selector, args.layout, previous)
            if args.receipt and not cached:
                write_atomic(args.receipt, json_bytes(result))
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
            receive = prepare_destination if args.command == 'prepare-destination' else publish_destination
            with locked(round_lock(args.root, args.round)):
                result = receive(args.root, args.round, args.seal, args.workers)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError, EOFError, BadZipFile,
            subprocess.TimeoutExpired) as exc:
        print(f'raw_sync: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

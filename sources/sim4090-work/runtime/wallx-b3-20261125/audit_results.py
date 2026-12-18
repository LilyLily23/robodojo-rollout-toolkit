#!/usr/bin/env python3
"""Audit committed WallX b3 outputs against the frozen rollout manifest."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from threading import Lock

import cv2
import numpy as np

CAMERAS = ('head', 'left_wrist', 'right_wrist')
COMPLETE = {'pass', 'reward_fail', 'picture_fail'}
PICTURE_LOCK = Lock()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_json(path):
    return json.loads(path.read_text())


def frame_count(path):
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                            '-show_entries', 'stream=nb_frames', '-of', 'json', str(path)],
                           capture_output=True, text=True, check=True, timeout=60)
    return int(json.loads(probe.stdout)['streams'][0]['nb_frames'])


def check_video(path, frames, decode=False):
    if decode:
        result = subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-nostats',
                                 '-progress', 'pipe:1', '-threads', '1', '-i', str(path),
                                 '-map', '0:v:0', '-fps_mode', 'passthrough', '-f', 'null', '-'],
                                check=True, capture_output=True, text=True, timeout=150)
        lines = result.stdout.splitlines()
        counts = [int(line.removeprefix('frame=')) for line in lines if line.startswith('frame=')]
        require(counts and lines[-1] == 'progress=end', f'{path.name}: missing final decoder frame count')
        actual = counts[-1]
    else:
        actual = frame_count(path)
    require(actual == frames, f'{path.name}: {actual} frames, expected {frames}')


def picture_box(path, frame):
    reader = cv2.VideoCapture(str(path))
    try:
        reader.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = reader.read()
    finally:
        reader.release()
    require(ok and image.shape[0] >= 300 and image.shape[1] >= 420,
            f'{path.name}: could not read frame {frame} at full size')
    return float((image[264:300, 240:420].mean(axis=2) > 150).mean())


def check_picture(row, new_video, step):
    source = Path(row['traj']).parent
    originals = list(source.glob('rollout_cam_head_*.mp4'))
    require(len(originals) == 1, f'Expected one same-source head reference in {source}')
    original = originals[0]
    steps = int(read_json(source / 'episode.json')['steps'])
    nframes = frame_count(original)
    index = min(round(step * nframes / steps), nframes - 1)
    delta = picture_box(new_video, 0) - picture_box(original, index)
    return dict(gate='pass' if delta <= 0.02 else 'pass_relaxed' if delta <= 0.05 else 'fail',
                reference_frame=index, reference=str(original), dfrac=round(delta, 7))


def check_soft_fields(data, task, capture):
    kind, position_field = {
        'fold_clothes': ('garment', 'points'),
        'pour_liquid_into_cup': ('fluid', 'particles'),
    }[task]
    names = json.loads(str(data[f'{kind}_names']))
    require(bool(names), f'Snapshot contains no {kind} objects')
    window = data['step_idx']
    position_steps = data['fluid_step_idx'] if kind == 'fluid' else window
    require(np.array_equal(position_steps, window) or np.array_equal(position_steps, window[-1:]),
            f'{kind} positions do not align with the capture window')
    surfaces = json.loads(str(data['meta']))['isosurface']
    has_velocity = has_surface = False
    for i, name in enumerate(names):
        stem = f'{kind}_{i}'
        positions = data[f'{stem}_{position_field}']
        require(positions.ndim == 3 and len(positions) == len(position_steps)
                and positions.size and positions.shape[-1] == 3 and np.isfinite(positions).all(),
                f'Invalid positions for {name}')
        velocity_key = f'{stem}_vel'
        if velocity_key in data:
            velocities = data[velocity_key]
            require(velocities.shape == (len(window), *positions.shape[1:]),
                    f'Velocities do not align with the capture window for {name}')
            has_velocity = True
        points_key = f'{stem}_isosurface_points'
        faces_key = f'{stem}_isosurface_faces'
        require((points_key in data) == (faces_key in data), f'Incomplete isosurface for {name}')
        if points_key in data:
            points, faces = data[points_key], data[faces_key]
            require(points.ndim == 2 and points.shape[-1] == 3 and np.isfinite(points).all()
                    and faces.ndim == 2 and faces.shape[-1] == 3 and np.issubdtype(faces.dtype, np.integer)
                    and (not faces.size or (faces.min() >= 0 and faces.max() < len(points))),
                    f'Invalid isosurface for {name}')
            digest = hashlib.sha256(points.astype(np.float32, copy=False).tobytes())
            digest.update(faces.astype(np.int32, copy=False).tobytes())
            surface = surfaces[name]
            require((surface['vertices'], surface['faces'], surface['digest'])
                    == (len(points), len(faces), digest.hexdigest()[:16]),
                    f'Isosurface does not match the recorded digest for {name}')
            has_surface = True
    require(has_velocity == bool(capture['has_velocities']) and has_surface == bool(capture['has_isosurface']),
            'Soft snapshot presence metadata disagrees with arrays')


def check_make_kong(data, capture):
    tiles = json.loads(str(data['rigid_names']))
    robots = json.loads(str(data['robot_names']))
    arms = {'left_arm_joint_state', 'right_arm_joint_state', 'support_arm0_joint_state'}
    require(len(tiles) == capture['n_rigid'] == 22 and len(robots) == len(arms) and set(robots) == arms,
            'make_kong snapshot is missing tiles or arm state')
    for key, width in (('rigid_pos', 3), ('rigid_quat', 4)):
        values = data[key]
        require(values.ndim == 3 and len(values) and values.shape[1:] == (len(tiles), width)
                and np.isfinite(values).all(), f'Invalid make_kong {key}')
    qlen, queries, checked = (data[key] for key in
                              ('task_support_qlen', 'task_support_qtimes', 'task_support_checked'))
    require(all(a.ndim == 1 and a.size and np.issubdtype(a.dtype, np.integer)
                for a in (qlen, queries, checked)), 'Invalid make_kong support-arm counters')
    require(qlen[-1] >= 0 and checked[-1] in (0, 1), 'Invalid make_kong support-arm task state')


def check_snapshot_window(data, task, selector, layout, step, budget):
    steps = data['step_idx']
    require(steps.ndim == 1 and steps.size and np.issubdtype(steps.dtype, np.integer)
            and steps[-1] == step and np.all(np.diff(steps) == 1), 'Invalid snapshot step sequence')
    meta = json.loads(str(data['meta']))
    require(meta['window_steps'] == steps.tolist() and meta['n_frames'] == len(steps)
            and meta['anchor_step'] == steps[0] and meta['switch_step'] == step,
            'Snapshot window metadata disagrees with its saved steps')
    require((meta['task'], meta['selector'], meta['layout'], meta['task_L'], meta['policy'])
            == (task, selector, layout, budget, 'WallX'), 'Wrong snapshot identity')
    return int(steps[0]), len(steps)


def check_attempt(cell, label, step, budget, attempt, verdict, decode):
    stem = f'attempt{attempt}'
    ep = read_json(cell / f'{stem}_episode.json')
    task, selector, layout, obj = label
    require(ep['task'] == task and ep['selector'] == selector and ep['layout'] == layout
            and ep['restore_objstate'] == obj and ep['expert'] == 'WallX' and ep['mode'] == 'restore',
            f'{stem}: wrong source or rollout identity')
    suffix_steps = ep['suffix_steps']
    require(ep['switch_step'] == ep['expert_start_step'] == step and ep['L'] == budget
            and 0 < suffix_steps <= budget and ep['steps'] == step + suffix_steps
            and ep['step_lim'] == step + budget, f'{stem}: wrong switch or suffix budget')
    reward = ep['real_verdict']
    require(reward['armed']['armed'] is True and reward['verdict'] == verdict
            and np.isfinite(reward['reward']) and (reward['reward'] > .999) == (verdict == 'pass')
            and ep['real_success'] == (verdict == 'pass'),
            f'{stem}: inconsistent true reward')
    with np.load(cell / f'{stem}_suffix.npz', allow_pickle=False) as suffix:
        actions = [suffix[k] for k in suffix.files if k.startswith('suffix_action_')]
        require(actions and all(x.ndim == 2 and len(x) == suffix_steps and x.shape[1]
                                and np.isfinite(x).all() for x in actions),
                f'{stem}: missing or invalid suffix action data')
        for arm in ('left_arm_joint_state', 'right_arm_joint_state'):
            joints, poses = (suffix[f'suffix_{kind}_{arm}'] for kind in ('state', 'ee'))
            require(joints.shape == (suffix_steps, 6) and poses.shape == (suffix_steps, 7)
                    and np.isfinite(joints).all() and np.isfinite(poses).all(),
                    f'{stem}: invalid joint or end-effector trajectory for {arm}')
    capture = ep['objstate_takeover']
    require(capture['path'] == f'{stem}_objstate_takeover.npz' and capture['capture_status'] == 'recorded',
            f'{stem}: missing or mismatched snapshot')
    snapshot = cell / capture['path']
    with snapshot.open('rb') as stream:
        require(hashlib.file_digest(stream, 'sha256').hexdigest() == capture['sha256'], f'{stem}: bad snapshot hash')
    with np.load(snapshot, allow_pickle=False) as data:
        snapshot_start, snapshot_frames = check_snapshot_window(data, task, selector, layout, step, budget)
        if task in ('fold_clothes', 'pour_liquid_into_cup'):
            check_soft_fields(data, task, capture)
        if task == 'make_kong':
            check_make_kong(data, capture)
        padded = {'robot_arm_vel', 'robot_grip_vel', 'art_joint_vel'}
        velocities = [k for k in data.files if k.endswith(('_vel', '_linvel', '_angvel'))]
        for name in velocities:
            value = data[name]
            if name in padded:
                # The archive pads shorter joints with NaNs in both arrays.
                positions = data[name.removesuffix('_vel') + '_pos']
                padding = np.isnan(positions)
                valid = (value.shape == positions.shape and np.array_equal(np.isnan(value), padding)
                         and not np.isinf(value).any() and not np.isinf(positions).any()
                         and not (padding[..., :-1] & ~padding[..., 1:]).any())
            else:
                valid = np.isfinite(value).all()
            require(valid, f'{stem}: invalid snapshot {name}')
    outcome = 'success' if verdict == 'pass' else 'fail'
    expected_frames = suffix_steps + 1
    videos = [cell / f'{stem}_cam_{camera}_{outcome}.mp4' for camera in CAMERAS]
    for video in videos:
        check_video(video, expected_frames, decode=decode)
    rewarm = (ep.get('restore_report') or {}).get('rewarm') or {}
    return dict(number=attempt, verdict=verdict, reward=reward['reward'], suffix_steps=suffix_steps,
                frames=expected_frames, decoded=decode, joint_error_rad=ep.get('replay_dev'),
                anchor_step=rewarm.get('anchor_step'),
                object_rewarm_error_max_m=rewarm.get('final_pos_err_max_m'),
                snapshot_start_step=snapshot_start, snapshot_frames=snapshot_frames,
                snapshot_velocity_modes=capture.get('velocity_modes', {}),
                snapshot_has_velocities=capture['has_velocities'],
                snapshot_has_isosurface=capture['has_isosurface'],
                videos=[str(v.relative_to(cell)) for v in videos]), videos[0]


def audit(row, result_root, decode_mode):
    cell = result_root / row['output_path']
    result = {key: row[key] for key in ('cohort', 'round', 'task', 'selector', 'layout', 't', 'step', 'budget', 'output_path')}
    ledger = cell / 'best_of_3.json'
    if not ledger.is_file():
        return dict(result, status='pending')
    try:
        document = read_json(ledger)
        if document.get('complete') is not True:
            return dict(result, status='incomplete', history=document.get('real_attempt_outcomes'))
        switch_step, budget = int(row['step']), int(row['budget'])
        require(document['switch_step'] == switch_step and document['L'] == budget, 'Best-of-3 ledger has the wrong switch or budget')
        attempts = document['real_attempt_outcomes']
        n = len(attempts)
        verdicts = [a['verdict'] for a in attempts]
        success = document['real_success'] is True
        allowed = ['fail'] * (n-1) + ['pass'] if success else ['fail'] * 3
        require(1 <= n <= 3 and document['attempts'] == n and verdicts == allowed
                and [a['attempt'] for a in attempts] == list(range(1, n+1)), 'Bad best-of-3 attempt sequence')
        values = []
        source = row['task'], int(row['selector']), int(row['layout']), row['objstate']
        for a in attempts:
            value, head = check_attempt(cell, source, switch_step, budget, a['attempt'], a['verdict'],
                                        decode=decode_mode == 'all' or (decode_mode == 'pass' and a['verdict'] == 'pass'))
            values.append(value)
        result['attempts'] = values
        if not success:
            return dict(result, status='reward_fail')
        try:
            # Serial reference seeking avoids the historical parallel OpenCV issue.
            with PICTURE_LOCK:
                picture = check_picture(row, head, switch_step)
        except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
            return dict(result, status='picture_unverified', detail=str(exc))
        status = 'picture_fail' if picture['gate'] == 'fail' else 'pass'
        return dict(result, status=status, picture=picture)
    except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.SubprocessError) as exc:
        detail = str(exc)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            detail += ': ' + exc.stderr.decode('utf-8', 'replace')[:300] if isinstance(exc.stderr, bytes) else ': ' + exc.stderr[:300]
        return dict(result, status='invalid', detail=detail)


def export_verdicts(path, rows):
    keys = ('cohort', 'round', 'task', 'selector', 'layout', 'step', 'budget', 'status',
            'attempts', 'winning_attempt', 'reward_final', 'picture_gate', 'dfrac',
            'max_joint_error_rad', 'max_object_rewarm_error_m', 'output_path', 'detail')
    destination = path.resolve()
    with NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=destination.parent,
                            prefix=destination.name + '.', delete=False) as stream:
        writer = csv.DictWriter(stream, keys, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            picture = row.get('picture', {})
            history = row.get('attempts', [])
            final = history[-1] if history else {}
            joint = [a['joint_error_rad'] for a in history if a.get('joint_error_rad') is not None]
            obj = [a['object_rewarm_error_max_m'] for a in history if a.get('object_rewarm_error_max_m') is not None]
            writer.writerow(dict({k: row.get(k) for k in keys}, attempts=len(history),
                                 winning_attempt=final.get('number') if final.get('verdict') == 'pass' else None,
                                 reward_final=final.get('reward'), picture_gate=picture.get('gate'),
                                 dfrac=picture.get('dfrac'), max_joint_error_rad=max(joint, default=None),
                                 max_object_rewarm_error_m=max(obj, default=None)))
    Path(stream.name).replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument('--canary-only', action='store_true')
    subset.add_argument('--output-path', action='append', help='Audit only the given manifest output path. Repeat to add more.')
    parser.add_argument('--full-decode', choices=('pass', 'all'), default=None)
    parser.add_argument('--tsv', type=Path)
    args = parser.parse_args()
    base = args.run.resolve(strict=True)
    manifest = base / 'plan/rollouts.tsv'
    with manifest.open(newline='') as stream:
        each = [r for r in csv.DictReader(stream, delimiter='\t') if r['status'] == 'rerun']
    if args.canary_only:
        keys = set()
        for path in (base / 'canary').glob('*.cells'):
            selector, layout, time, _, _, _, prefix = path.read_text().strip().split('\t')
            keys.add(f'{prefix}/{path.stem}/selector{selector}/layout{layout}/t{float(time):g}')
        each = [r for r in each if r['output_path'] in keys]
        require(len(each) == len(keys), 'Invalid canary key selection')
    if args.output_path:
        wanted = set(args.output_path)
        each = [r for r in each if r['output_path'] in wanted]
        require(len(each) == len(wanted), 'One or more selected paths are absent from the rerun manifest')
    cv2.setNumThreads(1)
    workers = max(1, min(4, int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda row: audit(row, base / 'production/results', args.full_decode), each))
    by_task = defaultdict(Counter)
    for row in results:
        by_task[row['task']][row['status']] += 1
    counts = Counter(r['status'] for r in results)
    summary = dict(rollouts=len(results), counts=counts, by_task=by_task,
                   manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   full_decode=args.full_decode, rows=results)
    if args.tsv is not None:
        export_verdicts(args.tsv, results)
        summary['verdict_tsv'] = str(args.tsv.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if set(counts) <= COMPLETE else 2


if __name__ == '__main__':
    raise SystemExit(main())

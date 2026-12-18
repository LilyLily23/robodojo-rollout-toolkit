"""Verify replay lineage, task reward, all RGB frames and static background noise."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np

CAMERAS = ('head', 'left_wrist', 'right_wrist')
QA_VERSION = 6
ROIS = {'right_rail': (565, 90, 604, 112), 'left_rail': (36, 90, 75, 112),
        'metal': (152, 48, 488, 70), 'wall': (152, 8, 488, 27)}
cv2.setNumThreads(1)


def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def nested(root, name):
    result = (root / name).resolve(strict=True)
    if result == root or not result.is_relative_to(root):
        raise ValueError(f'Output path escapes its replay directory: {name}')
    return result


def decode(path, output, loglevel='error'):
    return subprocess.Popen(['ffmpeg', '-hide_banner', '-nostdin', '-loglevel', loglevel,
                             '-xerror', '-threads', '1', '-filter_threads', '1', '-i', str(path),
                             '-map', '0:v:0', '-an', '-sn', '-dn', '-fps_mode', 'passthrough',
                             '-progress', 'pipe:2', *output], stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def video_properties(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'Could not open video header {path.name}')
        return tuple(cap.get(key) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    finally:
        cap.release()


def read_video(path, count, measure_head):
    shape = video_properties(path)
    if shape != (640, 480, 25):
        raise ValueError(f'Unexpected image clock or dimensions in {path.name}: {shape}')
    if not measure_head:
        with decode(path, ['-f', 'null', '-']) as process:
            _out, progress = process.communicate(timeout=180)
        if process.returncode:
            raise ValueError(f'Decode failure for {path.name}: {progress[-500:]!r}')
        observed = re.findall(rb'^frame=([0-9]+)', progress, re.MULTILINE)
        if not observed or int(observed[-1]) != count:
            raise ValueError(f'Expected {count} decoded frames in {path.name}, found {observed[-1:]}')
        return {'frames': count, 'sha256': digest(path)}, {}
    windows = {}
    chunk = []
    seen = 0
    # Save the small ROI arrays while streaming each full frame through the decoder.
    with decode(path, ['-c:v', 'rawvideo', '-threads:v', '1', '-pix_fmt', 'gray', '-f', 'rawvideo', '-']) as process:
        try:
            while True:
                raw = process.stdout.read(640 * 480)
                if not raw:
                    break
                if len(raw) != 640 * 480:
                    raise ValueError(f'Partial raw frame in {path.name}')
                image = np.frombuffer(raw, dtype=np.uint8).reshape(480, 640)
                chunk.append({label: image[y0:y1, x0:x1].copy()
                              for label, (x0, y0, x1, y1) in ROIS.items()})
                seen += 1
                if len(chunk) == 16 or seen == count:
                    windows[seen - len(chunk)] = {label: noise(np.stack([frame[label] for frame in chunk]))
                                                   for label in ROIS}
                    chunk.clear()
        except BaseException:
            process.kill()
            raise
        status = process.wait(timeout=30)
        errors = process.stderr.read()
    if status or seen != count:
        raise ValueError(f'{path.name}: got {seen}/{count} frames; decoder {status}, {errors[-500:]!r}')
    return {'frames': count, 'sha256': digest(path)}, windows


def noise(tiles):
    if len(tiles) < 4:
        return {'frames': len(tiles), 'stable_pairs': 0, 'adjacent_hf': None}
    tiles = tiles.astype(np.float32)
    blurred = np.stack([cv2.GaussianBlur(f, (0, 0), 1.35) for f in tiles])
    hp = (tiles - blurred)[:, 3:-3, 3:-3]
    hp -= hp.mean(axis=(1, 2), keepdims=True)
    hf_delta = np.diff(hp, axis=0)
    low = np.stack([cv2.GaussianBlur(f, (0, 0), 3.0) for f in tiles])[:, 3:-3, 3:-3]
    low_delta = np.diff(low, axis=0)
    luma = tiles.mean(axis=(1, 2))
    pair_luma = np.abs(np.diff(luma))
    # Motion through the region produces larger low-frequency changes than
    # stochastic per-pixel grain on a stationary surface.
    stable = (np.mean(np.abs(low_delta), axis=(1, 2)) <= 3.5) & (pair_luma <= 4)
    hf = np.sqrt(np.mean(hf_delta[stable] ** 2, axis=(1, 2)) / 2)
    return {'frames': len(tiles), 'stable_pairs': int(stable.sum()), 'luma_mean': float(luma.mean()),
            'luma_sd': float(luma.std()), 'adjacent_hf': float(np.median(hf)) if len(hf) >= 4 else None}


def source_alignment(path, snapshot, switch):
    with np.load(path, allow_pickle=False) as archived:
        indices = np.flatnonzero(archived['step_idx'] == switch)
        if len(indices) != 1:
            raise ValueError('Actual switch does not identify one archived state row')
        row = int(indices[0])
        rigid = json.loads(str(archived['rigid_names'].item()))
        live = json.loads(str(snapshot['rigid_names'].item()))
        if len(rigid) != len(live) or len(set(rigid)) != len(rigid) or set(rigid) != set(live):
            raise ValueError('The restored live rigid objects differ from the archived layout')
        order = [rigid.index(name) for name in live]
        delta = snapshot['rigid_pos'][-1] - archived['rigid_pos'][row, order]
        orient = snapshot['rigid_quat'][-1].astype(np.float64)
        basis = archived['rigid_quat'][row, order].astype(np.float64)
        scale = np.linalg.norm(orient, axis=1) * np.linalg.norm(basis, axis=1)
        if not np.isfinite(delta).all() or not np.isfinite(scale).all() or (scale == 0).any():
            raise ValueError('Invalid source or realized rigid pose at the switch')
        cosine = np.abs(np.einsum('ij,ij->i', orient, basis)) / scale
        angle = np.degrees(2 * np.arccos(np.clip(cosine, 0, 1)))
        soft = {}
        for kind, field, axis in (('garment', 'points', 'step_idx'), ('fluid', 'particles', 'fluid_step_idx')):
            original = json.loads(str(archived[f'{kind}_names'].item()))
            actual = json.loads(str(snapshot[f'{kind}_names'].item()))
            if len(original) != len(actual):
                raise ValueError(f'The number of {kind} objects differs at the switch')
            soft[kind] = len(actual)
            if not original:
                continue
            indices = np.flatnonzero(archived[axis] == switch)
            if len(indices) != 1 or snapshot[axis][-1] != switch:
                raise ValueError(f'No unique archived and realized {kind} sample at switch')
            values = []
            for i in range(len(original)):
                key = f'{kind}_{i}_{field}'
                was = archived[key][int(indices[0])].astype(np.float64)
                now = snapshot[key][-1].astype(np.float64)
                if was.shape != now.shape or was.ndim != 2 or was.shape[1] != 3 or not was.size:
                    raise ValueError(f'Restored {kind} particle array shape differs from its source')
                diff = now-was
                if not np.isfinite(diff).all():
                    raise ValueError(f'The restored {kind} array has a nonfinite position')
                displacement = np.linalg.norm(diff, axis=1)
                values.append({'particles': len(was), 'rms_m': float(np.sqrt(np.mean(displacement**2))),
                               'p95_m': float(np.percentile(displacement, 95)),
                               'centroid_error_m': float(np.linalg.norm(diff.mean(axis=0)))})
            soft[f'source_{kind}_alignments'] = values
    return {'source_switch_step': switch, 'source_max_rigid_error_m': float(np.linalg.norm(delta,axis=-1).max(initial=0)),
            'source_max_rigid_rotation_degrees': float(angle.max(initial=0)), **soft}


def inspect_state(entry, detail, out):
    count = int(entry['suffix_steps'])
    first, last = entry['switch_step'], detail['steps']
    snap = nested(out, detail['objstate_takeover']['path'])
    trace = nested(out, detail['rigid_trace'])
    replayed = nested(out, detail['replayed_suffix']['path'])
    sha = {'snapshot': digest(snap), 'rigid_trace': digest(trace), 'suffix': digest(replayed)}
    if sha['suffix'] != detail['replayed_suffix']['sha256'] or sha['snapshot'] != detail['objstate_takeover']['sha256']:
        raise ValueError('Captured source/suffix digest differs from replay metadata')
    if digest(entry['npz']) != entry['source_suffix_sha256']:
        raise ValueError('Historical action tensor changed')
    with np.load(replayed, allow_pickle=False) as created, np.load(entry['npz'], allow_pickle=False) as original:
        actions = {k for k in original.files if k.startswith('suffix_action_')}
        if not actions or actions != {k for k in created.files if k.startswith('suffix_action_')}:
            raise ValueError('Historical and replay action schemas differ')
        for key in actions:
            if not np.array_equal(created[key], original[key][:count]):
                raise ValueError(f'Historical action values changed: {key}')
        for key in created.files:
            if len(created[key]) != count or not np.isfinite(created[key]).all():
                raise ValueError(f'Invalid replay sample count or value in {key}')
        for arm in ('left', 'right'):
            for key in (f'suffix_state_{arm}_arm_joint_state', f'suffix_ee_{arm}_arm_joint_state'):
                if key not in created:
                    raise ValueError(f'Missing realized camera-frame pose: {key}')
    with np.load(snap, allow_pickle=False) as state, np.load(trace, allow_pickle=False) as series:
        steps = series['step_idx']
        if state['step_idx'][-1] != first or not np.array_equal(steps, np.arange(first, last + 1)):
            raise ValueError('Snapshot or rigid episode frame clock differs from the action clock')
        keys = series['names'].tolist()
        positions, velocities = series['positions'], series['linear_velocity']
        if not keys and positions.shape == velocities.shape == (count + 1, 0):
            # The first validation run encoded the empty rigid axis without XYZ.
            positions = positions.reshape(count + 1, 0, 3)
            velocities = velocities.reshape(count + 1, 0, 3)
        snapshot_names = json.loads(str(state['rigid_names'].item()))
        if keys != snapshot_names or not np.allclose(positions[0], state['rigid_pos'][-1], atol=1e-6):
            raise ValueError('First rigid trace row differs from takeover snapshot')
        # Shape is also defined for purely deformable tasks with zero rigid bodies.
        if positions.shape != (count + 1, len(keys), 3) or velocities.shape != positions.shape:
            raise ValueError('Malformed rigid body trace')
        if not all(np.isfinite(series[k]).all() for k in ('positions', 'orientations', 'linear_velocity')):
            raise ValueError('Nonfinite PhysX body state')
        metrics = {key: detail['replay'][key] for key in ('max_joint_error_rad', 'p95_joint_error_rad', 'first_joint_error_rad')}
        if Path(entry['objstate']).is_file():
            if digest(entry['objstate']) != entry['source_objstate_sha256']:
                raise ValueError('Archived object-state bytes differ from the declared source')
            metrics.update(source_alignment(entry['objstate'], state, first))
        metrics.update(track_bodies=len(keys), snap_last_step=int(state['step_idx'][-1]),
                       max_40ms_body_displacement_m=float(np.linalg.norm(np.diff(positions, axis=0), axis=-1).max(initial=0)),
                       max_body_speed_m_s=float(np.linalg.norm(velocities, axis=-1).max(initial=0)))
        if entry['task'] == 'stack_bowls':
            bowls = [i for i, key in enumerate(keys) if key.startswith('rigid/') and 'bowl' in key]
            if len(bowls) != 3:
                raise ValueError(f'Expected three registered bowl bodies in {keys!r}')
            end = positions[-1, bowls, :]
            order = np.argsort(end[:, 2])
            sorted_bowls = end[order]
            deltas = np.diff(sorted_bowls, axis=0)
            quat = series['orientations'][-1, np.asarray(bowls)[order]].astype(np.float64)
            quat /= np.linalg.norm(quat, axis=1, keepdims=True)
            inclinations = np.degrees(np.arccos(np.clip(1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2), -1, 1)))
            metrics['end_bowl_centres_m'] = sorted_bowls.tolist()
            metrics['end_bowl_adjacent_xy_m'] = np.linalg.norm(deltas[:, :2], axis=1).tolist()
            metrics['end_bowl_adjacent_z_m'] = deltas[:, 2].tolist()
            metrics['end_bowl_inclinations_degrees'] = inclinations.tolist()
    report = detail['restore_report']
    metrics['prefix_rewarm_max_error_m'] = report['rewarm'].get('final_pos_err_max_m', 0)
    return {'gate': 'pass', 'sha256': sha, 'metrics': metrics}


def verify_anchor(entry, detail, profile):
    report = detail['restore_report']
    plan = report['anchor_plan']
    source = Path(entry['objstate'])
    anchor, ordered, switch = plan['anchor_step'], entry['anchor_step'], entry['switch_step']
    if type(anchor) is not int or not 1 <= anchor <= switch or plan['switch_step'] != switch:
        raise ValueError('Restore anchor disagrees with the source switch clock')
    if (profile.endswith('_exact') and anchor != switch
            or profile.endswith('_earlier') and anchor > ordered
            or not profile.endswith(('_exact', '_earlier')) and anchor != ordered):
        raise ValueError('Restore anchor differs from the replay profile')
    if not source.is_file():
        return {'restore_anchor_step': anchor}
    with np.load(source, allow_pickle=False) as archive:
        indices = np.flatnonzero(archive['step_idx'] == anchor)
        if len(indices) != 1:
            raise ValueError('Restore anchor does not identify a single archived state')
        names = set(json.loads(archive['rigid_names'].item()))
        speeds = [float(np.linalg.norm(archive[key][indices[0]], axis=-1).max(initial=0))
                  for key in ('rigid_linvel', 'rigid_angvel')]
    if not np.isfinite(speeds).all():
        raise ValueError('Archived rigid velocities contain nonfinite values')
    motion = report.get('rigid_motion')
    must_correct = '_motion' in profile or speeds[0] > .02 or speeds[1] > .15
    if must_correct and motion is None:
        raise ValueError('Moving anchor has no source-bound rigid velocity readback')
    if motion is not None:
        if motion['source_step'] != anchor or set(motion['bodies']) != names or motion['atol'] != 1e-5:
            raise ValueError('Rigid readback is incomplete or belongs to a different archived anchor')
        for name, values in motion['bodies'].items():
            errors = [values[key] for key in ('position_error_m', 'quaternion_component_error',
                                              'linear_error_m_per_s', 'angular_error_rad_per_s')]
            if not all(np.isfinite(error) and 0 <= error <= 1e-5 for error in errors):
                raise ValueError(f'Archived anchor readback failed for {name}')
    return {'restore_anchor_step': anchor, 'anchor_max_linear_velocity_m_s': speeds[0],
            'anchor_max_angular_velocity_rad_s': speeds[1], 'rigid_motion_readback': motion is not None}


def verify(entry_path, root, profile, threshold, risks):
    entry = json.loads(entry_path.read_bytes())
    key = entry['id']
    relative = f'results/{profile}/{key}/rerender.json'
    answer = {'id': key, 'qa_version': QA_VERSION, 'risk_groups': risks.get(key, []),
              'outcome': 'failed', 'rerender_json': None, 'reasons': []}
    try:
        receipt_path = nested(root, relative)
        receipt = json.loads(receipt_path.read_bytes())
        answer.update(rerender_json=relative, rerender_sha256=digest(receipt_path))
        result = nested(receipt_path.parent, receipt['result'])
        detail = json.loads(result.read_bytes())
        answer.update(result_sha256=digest(result), real_verdict=detail['real_verdict'])
        expected = int(entry['suffix_steps'])
        if receipt['id'] != key or any(detail[k] != entry[k] for k in (
                'id', 'task', 'selector', 'layout', 'switch_step', 'suffix_steps', 'L',
                'source_objstate_sha256', 'source_suffix_sha256', 'source_traj_sha256')):
            raise ValueError('Mismatched replay identity, time or source hashes')
        if detail['steps'] != detail['switch_step'] + expected or expected > entry['L']:
            raise ValueError('Recorded action horizon excludes or overruns its budget')
        render = detail['render']
        if render['profile'] != profile or not render['visibility_stable'] or render.get('physics_steps_in_warmup') != 0:
            raise ValueError('Renderer profile changed, advanced physics, or altered rigid visibility')
        if profile.startswith('dlaa_after_restore') and (render['settings']['/rtx/post/aa/op'] != 4
                or render['settings']['/rtx/reflections/enabled'] is not True
                or render['render_passes_per_action'] != 1):
            raise ValueError('Captured replay did not retain the validated DLAA and reflections settings')
        answer['state'] = inspect_state(entry, detail, result.parent)
        metrics = answer['state']['metrics']
        metrics.update(verify_anchor(entry, detail, profile))
        if metrics.get('source_max_rigid_error_m', 0) > 0.02 or metrics.get('source_max_rigid_rotation_degrees', 0) > 20:
            answer['reasons'].append('rigid geometry at takeover differs from the archived source')
            answer['state']['gate'] = 'review'
        if metrics['max_40ms_body_displacement_m'] > 0.18 or metrics['prefix_rewarm_max_error_m'] > 0.10:
            answer['reasons'].append('rigid body excursion requires inspection')
            answer['state']['gate'] = 'review'
        if 'end_bowl_centres_m' in metrics:
            xy = metrics['end_bowl_adjacent_xy_m']
            dz = metrics['end_bowl_adjacent_z_m']
            tilt = metrics['end_bowl_inclinations_degrees']
            if max(xy) > 0.04 or min(dz) < 0.005 or max(tilt) > 45 or tilt[0] > 7:
                answer['reasons'].append('three bowls do not occupy a single upright final stack')
                answer['state']['gate'] = 'fail'
        videos = {}
        for camera in CAMERAS:
            [name] = [name for name in detail['videos'] if f'_cam_{camera}_' in name]
            videos[camera] = nested(result.parent, name)
        summary, windows = {}, {}
        for camera, path in videos.items():
            summary[camera], camera_windows = read_video(path, expected, camera == 'head')
            if camera_windows:
                windows = camera_windows
        answer['decode'] = summary
        rail = [data['right_rail']['adjacent_hf'] for data in windows.values()
                if data['right_rail']['adjacent_hf'] is not None]
        grain = float(np.median(rail)) if rail else None
        upper = float(np.percentile(rail, 90)) if rail else None
        gate = 'pass' if upper is not None and upper <= threshold else 'review'
        answer['picture'] = {'gate': gate, 'report': {'method': 'full sequential decode; fixed head-camera rail and control regions in nonoverlapping 16-frame windows',
                                                     'rail_hf_median': grain, 'rail_hf_p90': upper,
                                                     'stable_rail_windows': len(rail), 'limit': threshold, 'windows': windows}}
        if gate != 'pass':
            answer['reasons'].append('visible rail noise remains or the static background could not be scored')
        if not detail['real_success'] or detail['real_verdict']['verdict'] != 'pass' or float(detail['real_verdict']['reward']) <= 0.999:
            answer['reasons'].append('task reward failed on the recorded replay')
        if detail['real_verdict']['verdict'] not in ('pass', 'fail') or not np.isfinite(detail['real_verdict']['reward']):
            raise ValueError('Replay has no finite same-run terminal reward')
        if entry.get('replay_original_steps', expected) > expected:
            answer['replay_input'] = {'kind': 'historical-prefix', 'path': str(Path(entry['npz']).relative_to(root)),
                                      'sha256': entry['source_suffix_sha256']}
        answer['verified_terminal'] = True
        if not answer['reasons']:
            answer['outcome'] = 'accepted'
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        answer['reasons'].append(f'{type(exc).__name__}: {exc}')
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('queue', type=Path)
    parser.add_argument('profile')
    parser.add_argument('output', type=Path)
    parser.add_argument('--risk-map', type=Path)
    parser.add_argument('--noise-limit', type=float, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    paths = sorted(p for p in args.queue.glob('*.json') if re.fullmatch(r'[0-9a-f]{64}', p.stem))
    if not paths:
        raise ValueError('Empty replay QA queue')
    risks = json.loads(args.risk_map.read_text()) if args.risk_map else {}
    root = args.root.resolve(strict=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(lambda p: verify(p, root, args.profile, args.noise_limit, risks), paths))
    temp = args.output.with_suffix('.tmp')
    temp.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows))
    temp.replace(args.output)
    print('Replay audit', len(rows), Counter(row['outcome'] for row in rows), flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Replay one CAP episode on the approved RoboDojo repair runtime."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import importlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np


FPS = 25
SUBSTEPS = 10
PHYSICS_DT = 0.004
WARMUP_PASSES = 64
RIGID_READBACK_ATOL = 1e-5
VIEW_NAMES = ('head', 'left_wrist', 'right_wrist')
ACTION_SLICES = {
    'left_arm_joint_state': slice(0, 6),
    'left_ee_joint_state': slice(6, 7),
    'right_arm_joint_state': slice(7, 13),
    'right_ee_joint_state': slice(13, 14),
}
TARGET_ARMS = ('left_arm_joint_state', 'right_arm_joint_state')
RIGID_FIELDS = ('rigid_pos', 'rigid_quat', 'rigid_linvel', 'rigid_angvel')
ROBOT_FIELDS = ('robot_arm_pos', 'robot_arm_vel', 'robot_grip_pos', 'robot_grip_vel')


def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def checked_source(path, expected):
    source = Path(path)
    if not source.is_absolute() or not re.fullmatch(r'[a-f0-9]{64}', expected):
        raise ValueError(f'Expected an absolute source path and SHA-256: {path}')
    if digest(source) != expected:
        raise ValueError(f'Source SHA-256 differs: {source}')
    return source


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f'{name} must be a non-negative integer')
    return value


def array_row(data, key, row, width=None, allow_padding=False):
    value = np.asarray(data[key][row])
    if value.dtype.kind != 'f' or (width is not None and value.shape[-1:] != (width,)):
        raise ValueError(f'Malformed snapshot {key} at row {row}: {value.shape}')
    if np.isinf(value).any() or (not allow_padding and not np.isfinite(value).all()):
        raise ValueError(f'Non-finite snapshot {key} at row {row}')
    return value


def validate_snapshot(data, spec):
    steps = np.asarray(data['step_idx'])
    if steps.ndim != 1 or steps.dtype.kind not in 'iu' or np.any(steps[1:] <= steps[:-1]):
        raise ValueError(f'Expected increasing unique snapshot steps in {spec["objstate"]}')
    step = integer(spec.get('snapshot_step', spec['step']), 'snapshot_step')
    hit = np.flatnonzero(steps == step)
    if len(hit) != 1:
        raise ValueError(f'Expected one exact snapshot for S{step} in {spec["objstate"]}')
    row = int(hit[0])
    if spec.get('snapshot_row', row) != row:
        raise ValueError(f'Declared snapshot row differs for S{step}')
    if 'physical_state_valid' in data and not bool(data['physical_state_valid'][row]):
        raise ValueError(f'Snapshot S{step} is marked invalid')
    for names_key in ('rigid_names', 'art_names', 'garment_names', 'fluid_names', 'robot_names'):
        names = data.get(names_key, [])
        if not isinstance(names, list) or len(names) != len(set(names)):
            raise ValueError(f'Invalid {names_key} in {spec["objstate"]}')
    for key, width in zip(RIGID_FIELDS, (3, 4, 3, 3)):
        if data.get('rigid_names') or key in data:
            if array_row(data, key, row, width).shape != (len(data.get('rigid_names', [])), width):
                raise ValueError(f'Invalid rigid shape for {key} at S{step}')
    if not set(TARGET_ARMS).issubset(data.get('robot_names', [])):
        raise ValueError(f'Target robot pose is missing at S{step}')
    for key in ROBOT_FIELDS:
        values = array_row(data, key, row, allow_padding=True)
        if values.ndim != 2 or len(values) != len(data['robot_names']):
            raise ValueError(f'Invalid robot shape for {key} at S{step}')
        width = 6 if '_arm_' in key else 2
        for target in TARGET_ARMS:
            sample = values[data['robot_names'].index(target), :width]
            if sample.shape != (width,) or not np.isfinite(sample).all():
                raise ValueError(f'Missing {target} {key} at S{step}')
    if data.get('art_names'):
        array_row(data, 'art_joint_pos', row, allow_padding=True)
        array_row(data, 'art_joint_vel', row, allow_padding=True)
        array_row(data, 'art_root', row, 7)
    if data.get('garment_names'):
        array_row(data, 'garment_root', row, 7)
        for index, _name in enumerate(data['garment_names']):
            points = array_row(data, f'garment_{index}_points', row, 3)
            if points.ndim != 2 or not len(points):
                raise ValueError(f'Empty or malformed garment particle row at S{step}')
    if data.get('fluid_names'):
        fluid_rows = np.flatnonzero(data['fluid_step_idx'] == step)
        if len(fluid_rows) != 1:
            raise ValueError(f'Missing exact fluid sample at S{step}')
        for index, _name in enumerate(data['fluid_names']):
            points = array_row(data, f'fluid_{index}_particles', int(fluid_rows[0]), 3)
            if points.ndim != 2 or not len(points):
                raise ValueError(f'Empty or malformed fluid particle row at S{step}')
    return row, step


def load_entry(path, objstate):
    payload = path.read_bytes()
    entry = json.loads(payload)
    for key in ('case', 'task'):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', entry[key]) or entry[key] in ('.', '..'):
            raise ValueError(f'Invalid CAP {key}: {entry[key]!r}')
    for key in ('selector', 'layout', 'terminal_native_step'):
        integer(entry[key], key)
    cohort = entry.setdefault('cohort', entry['case'].split('_', 1)[0])
    canonical_case = f'{cohort}_{entry["task"]}_s{entry["selector"]}_l{entry["layout"]}'
    if cohort not in ('clean1', 'clean2') or entry['case'] != canonical_case:
        raise ValueError(f'CAP cohort, task, selector and layout disagree with {entry["case"]}')
    if integer(entry.get('first_native_step', 0), 'first_native_step') != 0:
        raise ValueError('A full CAP case must begin at native S0')
    count = entry['terminal_native_step']
    if count == 0 or integer(entry.get('length', count), 'length') != count:
        raise ValueError('Invalid CAP terminal step or action count')
    source = checked_source(entry['actions'], entry['actions_sha256'])
    if source.suffix == '.npy':
        actions = np.load(source, allow_pickle=False)
    elif source.suffix == '.npz':
        with np.load(source, allow_pickle=False) as data:
            if 'action_key' in entry or 'action' in data.files:
                actions = data[entry.get('action_key', 'action')]
            else:
                actions = np.concatenate([data['action__' + key] for key in ACTION_SLICES], axis=1)
    else:
        raise ValueError(f'Unsupported action source: {source}')
    if actions.dtype.kind != 'f' or actions.shape != (count, 14) or not np.isfinite(actions).all():
        raise ValueError(f'Expected {count} finite floating-point 14-channel actions')
    if not isinstance(entry['boundaries'], list):
        raise ValueError('boundaries must be a list in native step order')
    boundaries, loaded = {}, {}
    previous = -1
    for spec in entry['boundaries']:
        step = integer(spec['step'], 'boundary step')
        if not previous < step < count:
            raise ValueError(f'Invalid or unordered restore before S{step}')
        previous = step
        identity = spec['objstate'], spec['objstate_sha256']
        if identity not in loaded:
            source = checked_source(*identity)
            loaded[identity] = objstate.load_objstate(str(source))
        archive = loaded[identity]
        row, archive_step = validate_snapshot(archive, spec)
        boundaries[step] = spec, archive, row, archive_step
    return entry, sha256(payload).hexdigest(), actions, boundaries


def load_initial_state(entry, objstate):
    spec = entry.get('initial_state')
    if spec is None:
        return None
    if entry['task'] != 'pour_liquid_into_cup' or any(boundary['step'] == 0 for boundary in entry['boundaries']):
        raise ValueError('The saved-S0 diagnostic requires a liquid case with no S0 restore boundary')
    if integer(spec.get('snapshot_step', 0), 'initial_state.snapshot_step') != 0:
        raise ValueError('The saved initialization snapshot must be at native S0')
    path = checked_source(spec['objstate'], spec['objstate_sha256'])
    archive = objstate.load_objstate(str(path))
    row, step = validate_snapshot(archive, {**spec, 'step': 0})
    velocity_path = checked_source(spec['fluid_velocity'], spec['fluid_velocity_sha256'])
    if velocity_path.suffix != '.npy':
        raise ValueError('Expected a native .npy fluid velocity sidecar')
    velocities = np.load(velocity_path, mmap_mode='r', allow_pickle=False)
    names = archive.get('fluid_names', [])
    if not names or not np.array_equal(archive['fluid_step_idx'], archive['step_idx']):
        raise ValueError('S0 initialization requires matching physical and fluid step indices')
    if (velocities.ndim != 4 or velocities.dtype != np.float32
            or velocities.shape[:2] != (len(archive['step_idx']), len(names))
            or velocities.shape[-1] != 3 or not np.isfinite(velocities[row]).all()):
        raise ValueError(f'Invalid native fluid velocity sidecar: {velocities.shape} {velocities.dtype}')
    for index, name in enumerate(names):
        samples = velocities[:, index]
        if samples.shape != archive[f'fluid_{index}_particles'].shape:
            raise ValueError(f'Mismatched particle count for saved fluid velocity: {name}')
        archive[f'fluid_{index}_vel'] = samples
    return spec, archive, row, step


def clock(env):
    return int(env.take_action_cnt[0]), int(env.sim._sim_step_counter)


def require_clock(env, expected, context):
    if clock(env) != expected:
        raise RuntimeError(f'{context}: expected action/physics clock {expected}, got {clock(env)}')


def start_dlaa(env, capture, settings):
    if settings.get(capture.AA) != 2 or settings.get('/rtx/rendermode') != 'RaytracedLighting':
        raise RuntimeError('DLAA warmup must begin in RTX real-time with FXAA active')
    start = clock(env)
    capture.set_render_settings(settings, {capture.AA: 4})
    for _ in range(WARMUP_PASSES):
        capture.frame(env)
    require_clock(env, start, 'DLAA render-only warmup')
    return {'fxaa_op': 2, 'dlaa_op': settings.get(capture.AA), 'warmup_passes': WARMUP_PASSES,
            'physics_steps_in_warmup': 0}


def recorder(env, robots, objstate):
    return objstate.ObjStateRecorder(
        env.scene_manager, env_idx=0, robot_manager=env.robot_manager,
        robots=robots, particle_every=1, verbose=False, env=env)


def capture_snapshot(env, robots, objstate, step, target, side):
    state = recorder(env, robots, objstate)
    state.capture(step)
    state.save(str(target), {'native_step': step, 'boundary_side': side})


def delta_report(before, after):
    changes = {}
    fields = RIGID_FIELDS + ROBOT_FIELDS + ('art_joint_pos', 'art_joint_vel', 'art_root', 'garment_root')
    for key, value in before.items():
        if key not in fields and not re.fullmatch(r'(garment_\d+_points|fluid_\d+_particles)', key):
            continue
        left = np.asarray(value, dtype=np.float64)
        right = np.asarray(after[key], dtype=np.float64)
        if left.shape != right.shape or not np.array_equal(np.isnan(left), np.isnan(right)):
            raise RuntimeError(f'Boundary snapshot shape or padding changed: {key}')
        if np.isinf(left).any() or np.isinf(right).any():
            raise RuntimeError(f'Infinite boundary state: {key}')
        if key == 'rigid_quat' and left.size:
            left /= np.linalg.norm(left, axis=-1, keepdims=True)
            right /= np.linalg.norm(right, axis=-1, keepdims=True)
            cosine = np.clip(np.abs(np.sum(left * right, axis=-1)), 0, 1)
            changes['rigid_orientation_max_deg'] = float(np.degrees(2 * np.arccos(cosine)).max())
        else:
            changes[key] = float(np.max(np.abs(right - left)[np.isfinite(left)], initial=0))
    return changes


def rigid_targets(env, archive, row, objstate):
    indices = {key: i for i, key in enumerate(archive.get('rigid_names', []))}
    targets = {}
    for key, _instance, obj in objstate.build_index(env.scene_manager, 0)['rigid']:
        if key in indices:
            column = indices[key]
            pos, quat, lin, ang = (archive[field][row, column] for field in RIGID_FIELDS)
            targets[key] = (obj, pos, quat, np.concatenate((lin, ang)))
    return targets


def rigid_observation(target, capture):
    obj, pos, quat, velocity = target
    view = obj._rigid_prim_view
    state = obj.get_current_dynamic_state()
    measured_pos = capture.cpu(state.position).reshape(3)
    measured_quat = capture.cpu(state.orientation).reshape(4)
    measured_velocity = capture.cpu(view.get_velocities()).reshape(6)
    if not np.isfinite(np.r_[measured_pos, measured_quat, measured_velocity]).all():
        raise RuntimeError('Non-finite rigid state during CAP pose and velocity readback')
    quat_sign = -1 if np.dot(measured_quat, quat) < 0 else 1
    return {
        'physics_handle_active': bool(view.is_physics_handle_valid()),
        'max_abs_position_error_m': float(np.max(np.abs(measured_pos - pos))),
        'max_abs_quaternion_component_error': float(np.max(np.abs(quat_sign * measured_quat - quat))),
        'max_abs_linear_velocity_error_m_per_s': float(np.max(np.abs(measured_velocity[:3] - velocity[:3]))),
        'max_abs_angular_velocity_error_rad_per_s': float(np.max(np.abs(measured_velocity[3:] - velocity[3:]))),
        'measured_linear_and_angular_velocity': measured_velocity.tolist(),
    }


def rigid_observations(targets, capture):
    return {key: rigid_observation(target, capture) for key, target in targets.items()}


@contextmanager
def trace_native_restore(objstate, targets, capture, phases):
    write_render_pose = objstate.write_render_pose
    sync_sim_to_usd = objstate.sync_sim_to_usd
    by_object = {id(target[0]): name for name, target in targets.items()}
    phases['legacy_after_velocity_set_before_usd_pose'] = {}
    phases['legacy_after_usd_pose_authoring'] = {}

    def tracked_write(obj, position, orientation, *args, **kwargs):
        name = by_object.get(id(obj))
        if name is not None:
            phases['legacy_after_velocity_set_before_usd_pose'][name] = rigid_observation(targets[name], capture)
        result = write_render_pose(obj, position, orientation, *args, **kwargs)
        if name is not None:
            phases['legacy_after_usd_pose_authoring'][name] = rigid_observation(targets[name], capture)
        return result

    def tracked_sync(*args, **kwargs):
        phases['legacy_before_usd_sync'] = rigid_observations(targets, capture)
        result = sync_sim_to_usd(*args, **kwargs)
        phases['legacy_after_usd_sync'] = rigid_observations(targets, capture)
        return result

    objstate.write_render_pose = tracked_write
    objstate.sync_sim_to_usd = tracked_sync
    try:
        yield
    finally:
        objstate.write_render_pose = write_render_pose
        objstate.sync_sim_to_usd = sync_sim_to_usd


def reapply_rigid_states(targets, prior):
    reposed = []
    for name, (obj, pos, quat, velocity) in targets.items():
        view = obj._rigid_prim_view
        if not view.is_physics_handle_valid():
            raise RuntimeError(f'No live rigid physics view for {name}')
        errors = prior[name]
        if max(errors['max_abs_position_error_m'],
               errors['max_abs_quaternion_component_error']) > RIGID_READBACK_ATOL:
            # The USD mirror has already been delivered. Keep this correction
            # tensor-only so there is no further xform stage notification.
            obj.set_world_pose(position=pos, orientation=quat)
            reposed.append(name)
        # Write all six components at once through Isaac's RigidPrim API.
        packed = view._backend_utils.convert(velocity.reshape(1, 6), device=view._device, dtype='float32')
        view.set_velocities(packed)
    return reposed


def check_rigid_readback(step, phases):
    for phase in ('after_exact_tensor_set', 'after_canonical_capture'):
        differences = phases[phase]
        failures = {name: values for name, values in differences.items()
                    if not values['physics_handle_active'] or max(
                        error for key, error in values.items() if key.startswith('max_abs_')) > RIGID_READBACK_ATOL}
        if failures:
            print(f'[cap] S{step} rigid phases: {json.dumps(phases)}', flush=True)
            raise RuntimeError(f'S{step} archived rigid readback outside {RIGID_READBACK_ATOL} in {phase}: {failures}')


def initial_fluid_readback(archive, prepared, phase, output=None):
    from pxr import Usd

    _steps, row, targets = prepared
    proof, samples = {}, {}
    for index, (name, (obj, positions, source)) in enumerate(targets.items()):
        source_index = archive['fluid_names'].index(source)
        desired_position = positions[row]
        desired_velocity = archive[f'fluid_{source_index}_vel'][row]
        point_instancer = obj.point_instancer
        live_position = np.asarray(point_instancer.GetPositionsAttr().Get(Usd.TimeCode.Default()), dtype=np.float32)
        live_velocity = np.asarray(point_instancer.GetVelocitiesAttr().Get(Usd.TimeCode.Default()), dtype=np.float32)
        if not np.array_equal(desired_position.view(np.uint32), live_position.view(np.uint32)):
            raise RuntimeError(f'Saved S0 particles differ during {phase}: {name}')
        if not np.array_equal(desired_velocity.view(np.uint32), live_velocity.view(np.uint32)):
            raise RuntimeError(f'Saved S0 velocities differ during {phase}: {name}')
        proof[name] = {'archived_instance': source, 'particles': len(live_position),
                       'positions_bitwise_equal': True, 'velocities_bitwise_equal': True}
        samples[f'fluid_{index}_particles'] = live_position
        samples[f'fluid_{index}_vel'] = live_velocity
    if output is not None:
        np.savez_compressed(output, step_idx=[0], fluid_step_idx=[0], fluid_names=json.dumps(list(targets)),
                            **{name: array[None, ...] for name, array in samples.items()})
    return proof


def restore_boundary(env, step, boundary, robots, out, objstate, capture, fluids, settings, *,
                     initialization=False):
    spec, archive, row, archive_step = boundary
    before_clock = clock(env)
    before_visibility = capture.visibility(env)
    if before_clock[0] != step:
        raise RuntimeError(f'Restore does not start at its native step S{step}')

    # Execute both FXAA fences at this native step. The first retires the DLAA
    # render path before any teleport. The second delivers the restored USD scene
    # before switching back to DLAA and warming its temporal state.
    capture.set_render_settings(settings, {capture.AA: 2})
    capture.frame(env)
    require_clock(env, before_clock, 'FXAA fence before restore')
    state_dir = out / ('initialization' if initialization else 'boundaries')
    before_file = state_dir / f'S{step:06d}-before.npz'
    after_file = state_dir / f'S{step:06d}-after.npz'
    capture_snapshot(env, robots, objstate, step, before_file, 'before_restore')

    rm = env.robot_manager
    robot_map = {rm.process_name(robot.arm_name): robot for robot in robots}
    if set(archive['robot_names']) != set(robot_map):
        raise ValueError(f'S{step} archived robots differ from live robots: {archive["robot_names"]}, {list(robot_map)}')
    archive_robots = [robot_map[name] for name in archive['robot_names']]
    for key in ROBOT_FIELDS:
        for index, robot in enumerate(archive_robots):
            width = len(robot.arm_joint_indices) if '_arm_' in key else len(robot.gripper_joint_indices)
            values = archive[key][row][index, :width]
            if values.shape != (width,) or not np.isfinite(values).all():
                raise ValueError(f'S{step} lacks {key} for {archive["robot_names"][index]}')
    controls = rm.control_manager.control_queue[0]
    drained = 0
    while not controls.is_empty():
        controls.pop()
        drained += 1

    restore_data, prepared_fluid = archive, None
    if archive.get('fluid_names'):
        restore_data, prepared_fluid = fluids.prepare_fluid_archive(env, archive, archive_step)
    targets = rigid_targets(env, archive, row, objstate)
    rigid_phases = {}
    with trace_native_restore(objstate, targets, capture, rigid_phases):
        report = objstate.restore_objstate(
            env.scene_manager, restore_data, row, env_idx=0, robot_manager=rm,
            robots=archive_robots, verbose=False, strict=True)
    task_state = objstate.restore_task_state(env, archive, row, verbose=False)
    if task_state and (task_state.get('error') or task_state['qlen_after'] != task_state['qlen_target']):
        raise RuntimeError(f'S{step} task state failed to restore: {task_state}')
    fluid_initial = None
    if prepared_fluid is not None:
        fluid_report = fluids.complete_fluid_restore(env, prepared_fluid)
        if initialization:
            fluid_initial = {'after_usd_write': initial_fluid_readback(archive, prepared_fluid, 'USD write')}
        surfaces = {}
        for name, (obj, _samples, source) in prepared_fluid[2].items():
            index = archive['fluid_names'].index(source)
            vkey = f'fluid_{index}_isosurface_points'
            fkey = f'fluid_{index}_isosurface_faces'
            if vkey not in archive or fkey not in archive:
                surfaces[name] = {'mode': 'mesh_unavailable_in_archive'}
                continue
            vertices, faces = archive[vkey], archive[fkey]
            status = objstate.write_isosurface(obj, vertices, faces)
            actual = objstate.isosurface_mesh(obj)[2]
            expected = objstate.mesh_digest(vertices, faces)
            if status != 'usd_mesh:ok' or actual != expected:
                raise RuntimeError(f'S{step} liquid Isosurface readback differs for {name}: {status}')
            surfaces[name] = {'mode': status, 'digest': actual}
        if fluid_initial is not None:
            for item in fluid_report['objects'].values():
                item['velocity'] = 'archived_native_sidecar'
        report['fluid_verification'] = fluid_report
        report['fluid_isosurface'] = surfaces
    require_clock(env, before_clock, 'Restore writes')
    if capture.visibility(env) != before_visibility:
        raise RuntimeError(f'Restore changed rigid visibility at S{step}')
    capture.frame(env)
    require_clock(env, before_clock, 'FXAA fence after restore')
    rigid_phases['after_fxaa_fence'] = rigid_observations(targets, capture)
    render = start_dlaa(env, capture, settings)
    prior = rigid_observations(targets, capture)
    rigid_phases['after_dlaa_warmup'] = prior
    reposed = reapply_rigid_states(targets, prior)
    rigid_phases['after_exact_tensor_set'] = rigid_observations(targets, capture)
    obs = capture.frame(env)
    rigid_phases['after_canonical_capture'] = rigid_observations(targets, capture)
    check_rigid_readback(step, rigid_phases)
    if fluid_initial is not None:
        fluid_file = state_dir / 'S000000-fluid-after.npz'
        fluid_initial['after_canonical_capture'] = initial_fluid_readback(
            archive, prepared_fluid, 'canonical S0 capture', output=fluid_file)
        fluid_initial['file'] = str(fluid_file.relative_to(out))
        report['initial_fluid_readback'] = fluid_initial
    if capture.visibility(env) != before_visibility:
        raise RuntimeError(f'Render warmup changed rigid visibility at S{step}')
    capture_snapshot(env, robots, objstate, step, after_file, 'after_restore')
    require_clock(env, before_clock, 'Completed restore and render warmup')
    result = {
        'step': step, 'input': spec, 'snapshot_row': row, 'snapshot_step': archive_step,
        'before': str(before_file.relative_to(out)), 'after': str(after_file.relative_to(out)),
        'action_count': before_clock[0], 'physics_step': before_clock[1],
        'restore_action_delta': 0, 'restore_physics_delta': 0, 'visibility_stable': True,
        'fxaa_fences': 2, 'render': render, 'control_entries_drained': drained,
        'task_state': task_state, 'restore': report,
        'rigid_readback': {'field_atol': RIGID_READBACK_ATOL, 'poses_reapplied': reposed, 'phases': rigid_phases},
        'max_abs_state_change': delta_report(objstate.load_objstate(str(before_file)),
                                             objstate.load_objstate(str(after_file))),
    }
    print(f'[cap] restore S{step}, archive S{archive_step}, DLAA {WARMUP_PASSES} passes, tick={before_clock[1]}',
          flush=True)
    return result, obs


def save_trajectory(path, state_path, actions, boundary_steps, ee_world, physics_steps):
    count = len(actions)
    step = np.arange(count + 1, dtype=np.int32)
    boundary = np.isin(step, boundary_steps)
    terminal = step == count
    ee_world = np.asarray(ee_world, dtype=np.float32)
    if (ee_world.ndim != 3 or ee_world.shape[0] != len(step) or ee_world.shape[2] != 7
            or not np.isfinite(ee_world).all() or np.any(np.linalg.norm(ee_world[..., 3:], axis=-1) == 0)):
        raise RuntimeError('Failed to collect finite world end-effector poses and rotations')
    with np.load(state_path, allow_pickle=False) as archive:
        robot_names = json.loads(str(archive['robot_names']))
        arms, grips = archive['robot_arm_pos'], archive['robot_grip_pos']
        rigid = archive['rigid_quat']
        if not np.array_equal(archive['step_idx'], step) or not np.isfinite(rigid).all():
            raise RuntimeError('Invalid canonical object observation sequence')
        channels = []
        for name in TARGET_ARMS:
            index = robot_names.index(name)
            channels.extend((arms[:, index, :6], grips[:, index, :2]))
        state = np.concatenate(channels, axis=1)
    if state.shape != (count + 1, 16) or not np.isfinite(state).all():
        raise RuntimeError('Failed to collect the 16 measured CAP target joints')
    np.savez_compressed(path, action=actions, state=state, step_idx=step,
                        state_valid=np.ones_like(terminal), ee_world_pose=ee_world,
                        ee_robot_names=np.asarray(robot_names), quat_convention='wxyz',
                        physics_step=np.asarray(physics_steps, dtype=np.int64),
                        time_seconds=step.astype(np.float64) / FPS,
                        action_pre_observation_index=step[:-1], action_post_observation_index=step[1:],
                        continuity_break_before=boundary, physical_transition_valid=~boundary[1:],
                        terminal_observation=terminal)


def save_videos(env, out, count):
    expected = {'cam_' + view: count + 1 for view in VIEW_NAMES}
    actual = {key: writer.n_frames for key, writer in env.video_writers.get(0, {}).items()}
    if actual != expected:
        raise RuntimeError(f'Camera frame count differs: {actual}, expected {expected}')
    env.save_video(0, str(out / 'episode.mp4'), 'replay')
    names = {}
    for view in VIEW_NAMES:
        encoded = out / f'episode_cam_{view}_replay.mp4'
        if not encoded.is_file() or encoded.stat().st_size == 0:
            raise RuntimeError(f'Video encoder did not finish {view}')
        encoded.rename(out / f'{view}.mp4')
        names[view] = f'{view}.mp4'
    return names, {view: actual['cam_' + view] for view in VIEW_NAMES}


def replay(env, out, entry, actions, boundaries, objstate, capture, fluids, verifier, *, initial_state=None):
    import carb.settings
    from PIL import Image

    env.reset(seed=[entry['layout']])
    if (clock(env)[0] != 0 or int(env.obs_manager.collect_freq) != FPS
            or int(env.obs_manager.collect_interval) != SUBSTEPS
            or not np.isclose(float(env.sim.sim.get_physics_dt()), PHYSICS_DT, atol=1e-10, rtol=0)):
        raise RuntimeError('CAP replay requires the native 25 Hz action clock and 10 × 4 ms physics')
    count = len(actions)
    if int(env.seed_manager.eval_seed) != entry['selector'] or env.current_env_seed_map.get(0) != entry['layout']:
        raise RuntimeError('The loaded source selector or saved layout does not match the case')
    scene_path = Path(env.seed_manager.seed_info[entry['layout']]['scene_layout'])
    scene = {'config_name': env.seed_manager.config_name, 'selector': entry['selector'],
             'layout': entry['layout'], 'scene_layout': str(scene_path), 'scene_layout_sha256': digest(scene_path)}
    env.step_lim = max(count + 1, integer(entry.get('native_limit', count + 1), 'native_limit'))
    rm = env.robot_manager
    robots = [robot for robot in rm.robot_list if robot.robot_type == 'arm']
    target = {rm.process_name(robot.arm_name): robot for robot in robots if robot.type == 'target'}
    if set(target) != set(TARGET_ARMS):
        raise RuntimeError(f'Unexpected target action arms: {list(target)}')
    for name, robot in target.items():
        gripper_key = name.replace('_arm_', '_ee_')
        if (rm.process_name(robot.gripper_name) != gripper_key or len(robot.arm_joint_indices) != 6
                or len(robot.gripper_joint_indices) != 2 or robot.ee_type != 'gripper'):
            raise RuntimeError(f'Unexpected target controller dimensions for {name}')

    settings = carb.settings.get_settings()
    original_visibility = capture.visibility(env)
    initialization, initial_obs = None, None
    if initial_state is not None:
        (out / 'initialization').mkdir()
        initialization, initial_obs = restore_boundary(
            env, 0, initial_state, robots, out, objstate, capture, fluids, settings, initialization=True)
        initialization['mode'] = 'saved_native_s0_diagnostic'
        initialization['reward_history_injected'] = False
    verdict_arm = verifier.arm(env)
    if sum(verdict_arm['registered'].values()) == 0:
        raise RuntimeError('No real task reward predicates registered')
    if initialization:
        initial_render = initialization['render']
    else:
        initial_render = None if 0 in boundaries else start_dlaa(env, capture, settings)
    start = clock(env)[1]
    states = recorder(env, robots, objstate)
    ee_world, physics_steps, restore_records = [], [], []
    frames = out / 'terminal_frames'
    frames.mkdir()
    terminal_frames = {view: str((frames / f'{view}.png').relative_to(out)) for view in VIEW_NAMES}
    if boundaries:
        (out / 'boundaries').mkdir()
    is_episode_end = env.is_episode_end
    get_reward = env.reward_manager.get_reward
    allow_final, final_checks = False, 0

    def counted_reward(final_check=True):
        nonlocal final_checks
        if final_check:
            if not allow_final or final_checks:
                raise RuntimeError('Unexpected additional final reward check during CAP replay')
            final_checks += 1
        return get_reward(final_check=final_check)

    def continue_recorded_actions():
        # Preserve the native per-action reward update and failure side effects.
        # CAP decides its end from the archive action count, so only the final
        # check at the emitted terminal state is allowed to consume predicates.
        env.reward_manager.get_reward(final_check=False)
        return False

    env.reward_manager.get_reward = counted_reward
    env.is_episode_end = continue_recorded_actions
    try:
        for step in range(count + 1):
            expected = step, start + step * SUBSTEPS
            require_clock(env, expected, f'Beginning native S{step}')
            if step in boundaries:
                boundary_report, obs = restore_boundary(
                    env, step, boundaries[step], robots, out, objstate, capture, fluids, settings)
                restore_records.append(boundary_report)
            elif step == 0 and initial_obs is not None:
                obs = initial_obs
            else:
                obs = capture.frame(env)
            colors = capture.image_arrays(obs)
            env._stream_vision(0, {'vision': {key: {'color': image} for key, image in colors.items()}})
            states.capture(step)
            ee_world.append([rm.get_real_endpose(robot, env_idx_list=[0], is_relative=False)[0]
                             for robot in robots])
            physics_steps.append(clock(env)[1])
            require_clock(env, expected, f'Recording native S{step}')
            if step == count:
                for view in VIEW_NAMES:
                    Image.fromarray(colors['cam_' + view]).save(out / terminal_frames[view])
            else:
                env.take_action({key: actions[step, span].tolist() for key, span in ACTION_SLICES.items()})
                require_clock(env, (step + 1, expected[1] + SUBSTEPS), f'Applying native action {step}')
        if capture.visibility(env) != original_visibility:
            raise RuntimeError('Rigid visibility differs at the end of the CAP episode')
        allow_final = True
        verdict = verifier.read(env)
        require_clock(env, (count, start + count * SUBSTEPS), 'Terminal reward')
        if final_checks != 1 or verdict['verdict'] not in ('pass', 'fail'):
            raise RuntimeError(f'Indeterminate terminal CAP reward: {verdict}')
        videos, camera_frames = save_videos(env, out, count)
    finally:
        env.is_episode_end = is_episode_end
        env.reward_manager.get_reward = get_reward
        env._abort_video_writers()

    state_path = out / 'objstate.npz'
    states.save(str(state_path), {'case': entry['case'], 'task': entry['task'],
                                 'observations': 'pre_action_then_terminal', 'fps': FPS})
    save_trajectory(out / 'trajectory.npz', state_path, actions, list(boundaries), ee_world, physics_steps)
    return {'frames': count + 1, 'steps': count, 'actions': count, 'frame_rate': FPS,
            'frame_alignment': 'pre_action_then_terminal', 'terminal_native_step': count,
            'physics_dt_seconds': PHYSICS_DT, 'physics_substeps_per_action': SUBSTEPS,
            'first_physics_step': start, 'terminal_physics_step': clock(env)[1],
            'initial_render': initial_render, 'restore_boundaries_before_steps': list(boundaries),
            'initialization': initialization, 'diagnostic_only': initialization is not None,
            'boundaries': restore_records, 'camera_frames': camera_frames, 'videos': videos,
            'terminal_frames': terminal_frames, 'trajectory': 'trajectory.npz', 'objstate': 'objstate.npz',
            'scene': scene, 'final_reward_checks': final_checks, 'reward_registration': verdict_arm,
            'real_verdict': verdict, 'success': verdict['verdict'] == 'pass'}


def create_environment(app, entry, eval_config, eval_out):
    from omegaconf import OmegaConf
    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    import src.eval_client.eval_env as eval_env
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config

    env_configs = Path(ENV_CONFIG_PATH)
    eval_config = eval_config or env_configs / 'arx_x5.yml'
    cfg = load_yaml(str(eval_config))
    cfg.update(task_name=entry['task'], num_envs=1, device_id=0, eval_batch=False,
               policy_name='cap_replay', additional_info='cap_replay', seed=entry['selector'],
               physx_monitor_enabled=False, eval_num=1)
    registry = importlib.import_module(f'task.{BENCHMARK}.task_registry')
    task_config = registry.task_config_path(str(Path(ROOT_DIR) / 'task' / BENCHMARK / 'config'), entry['task'])
    env_cfg = OmegaConf.create({
        **{key: load_yaml(str(env_configs / key / f'{cfg["config"][key]}.yml'))
           for key in ('sim', 'scene', 'camera', 'robot')},
        'eval_cfg': cfg, 'task_env': load_yaml(task_config),
        'deploy_cfg': {'port': 1, 'host': '127.0.0.1', 'policy_name': 'cap_replay'},
    })
    env_cfg, _ = process_config(env_cfg, task_name=entry['task'])
    OmegaConf.update(env_cfg, 'sim.scene.num_envs', 1, force_add=True)
    OmegaConf.update(env_cfg, 'camera.default_frequency', FPS, force_add=True)
    OmegaConf.update(env_cfg, 'sim.render.antialiasing_mode', 'FXAA', force_add=True)
    env_cfg.sim.seed = [0]

    class OfflinePolicy:
        def __init__(self, **_kwargs):
            pass

        def call(self, func_name, **_kwargs):
            if func_name != 'reset':
                raise RuntimeError(f'Unexpected policy call during CAP replay: {func_name}')

    real_client = eval_env.WsModelClient
    eval_env.WsModelClient = OfflinePolicy
    try:
        return eval_env.create_eval_env(env_cfg, app, resume_state={'save_dir': str(eval_out)})
    finally:
        eval_env.WsModelClient = real_client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entry', required=True, type=Path, help='JSON for one full CAP case')
    parser.add_argument('--out', type=Path, help='New output directory for this case')
    parser.add_argument('--rd-root', type=Path, default=os.environ.get('RD_ROOT'), help='Approved RoboDojo checkout')
    parser.add_argument('--runtime', type=Path, default=Path(__file__).resolve().parent.parent / 'runtime-v5',
                        help='Approved repair runtime containing objstate, repair_capture and real_verdict')
    parser.add_argument('--eval-config', type=Path, help='Alternate read-only eval YAML, when supported by source lineage')
    parser.add_argument('--validate-only', action='store_true', help='Verify sources and exact snapshot rows using CPU only')
    preliminary, remainder = parser.parse_known_args()
    runtime = preliminary.runtime.resolve(strict=True)
    sys.path.insert(0, str(runtime))
    import objstate

    if Path(objstate.__file__).resolve().parent != runtime:
        raise RuntimeError('objstate did not come from the selected repair runtime')
    entry, entry_sha, actions, boundaries = load_entry(preliminary.entry, objstate)
    initial_state = load_initial_state(entry, objstate)
    if preliminary.validate_only:
        if remainder:
            parser.error('Unexpected arguments in --validate-only mode')
        print(json.dumps({'case': entry['case'], 'entry_sha256': entry_sha, 'actions': len(actions),
                          'actions_sha256': entry['actions_sha256'],
                          'restore_boundaries_before_steps': list(boundaries),
                          'saved_initial_state': initial_state is not None}, ensure_ascii=False))
        return
    if preliminary.rd_root is None or preliminary.out is None:
        parser.error('--rd-root and --out are required for simulation')
    repo = preliminary.rd_root.resolve(strict=True)
    sys.path[1:1] = [str(repo), str(repo / 'XPolicyLab')]
    from isaaclab.app import AppLauncher
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args, zero_delay_active
    import repair_capture
    import fluid_state
    import real_verdict

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.enable_cameras:
        parser.error('CAP replay requires --enable_cameras')
    out = args.out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'CAP replay output already exists: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    eval_config = args.eval_config.resolve(strict=True) if args.eval_config else None
    extra = os.environ.get('RD_KIT_ARGS', '').strip()
    if extra:
        args.kit_args = ((args.kit_args or '') + ' ' + extra).strip()
    add_zero_delay_kit_args(args)
    os.environ['RD_TKO_WARM_HIDE'] = '0'
    os.environ['RD_TKO_GARMENT_MATCH'] = 'strip'
    os.environ.setdefault('ROBODOJO_RUN_ID', f'cap_replay_{entry["case"]}_{os.getpid()}')
    material_root = os.environ.get('RD_REPAIR_MATERIAL_ROOT')
    if material_root:
        from seed_materials import seed_for_campaign

        seed_for_campaign(material_root, os.environ.get('XDG_CACHE_HOME'))
    os.chdir(repo)
    with tempfile.TemporaryDirectory(prefix=f'.{out.name}-', dir=out.parent) as scratch:
        private = Path(scratch)
        result_dir = private / 'result'
        result_dir.mkdir()
        app = AppLauncher(args).app
        env = None
        try:
            if not zero_delay_active():
                raise RuntimeError('Kit zero-delay capture settings are inactive')
            env = create_environment(app, entry, eval_config, private / 'eval')
            result = replay(env, result_dir, entry, actions, boundaries, objstate,
                            repair_capture, fluid_state, real_verdict, initial_state=initial_state)
            files = {str(path.relative_to(result_dir)): {'bytes': path.stat().st_size, 'sha256': digest(path)}
                     for path in sorted(result_dir.rglob('*')) if path.is_file()}
            receipt = {'schema': 'cap_replay_v1', 'driver_version': 3,
                       'case': entry['case'], 'task': entry['task'],
                       'cohort': entry['cohort'], 'selector': entry['selector'], 'layout': entry['layout'],
                       'entry_sha256': entry_sha, 'actions_sha256': entry['actions_sha256'],
                       'input': entry, 'eval_config': str(eval_config or repo / 'env_cfg' / 'arx_x5.yml'),
                       **result, 'real_success': result['success'], 'files': files}
            (result_dir / 'receipt.json').write_text(
                json.dumps(objstate.json_safe(receipt), indent=2, allow_nan=False, ensure_ascii=False) + '\n',
                encoding='utf-8')
            if out.exists() or out.is_symlink():
                raise FileExistsError(f'CAP replay output already exists: {out}')
            result_dir.rename(out)
            print(f'[cap] {entry["case"]} frames={result["frames"]} reward={result["real_verdict"]["reward"]}',
                  flush=True)
        finally:
            try:
                if env is not None:
                    env.close()
            finally:
                app.close()


if __name__ == '__main__':
    main()

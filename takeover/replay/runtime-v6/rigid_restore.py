"""Reapply archived rigid motion after USD pose authoring clears PhysX velocities."""

import numpy as np

from repair_capture import cpu

ATOL = 1e-5


def pose_error(state, position, rotation):
    live_pos = cpu(state.position).reshape(3)
    live_rot = cpu(state.orientation).reshape(4)
    if np.dot(live_rot, rotation) < 0:
        live_rot = -live_rot
    return float(np.max(np.abs(live_pos - position))), float(np.max(np.abs(live_rot - rotation)))


def restore_rigid_motion(env, source, row, objstate):
    indices = {name: i for i, name in enumerate(source.get('rigid_names', []))}
    action = int(env.take_action_cnt[0])
    tick = int(env.sim._sim_step_counter)
    bodies = {}
    for name, _instance, obj in objstate.build_index(env.scene_manager, 0)['rigid']:
        if name not in indices:
            continue
        j = indices[name]
        pos, quat = (source[field][row, j] for field in ('rigid_pos', 'rigid_quat'))
        rates = np.concatenate((source['rigid_linvel'][row, j], source['rigid_angvel'][row, j]))
        view = obj._rigid_prim_view
        if not view.is_physics_handle_valid() or not np.isfinite(np.r_[pos, quat, rates]).all():
            raise RuntimeError(f'Invalid archived rigid motion or no live physics handle for {name}')
        live_before = cpu(view.get_velocities()).reshape(6)
        reposed = max(pose_error(obj.get_current_dynamic_state(), pos, quat)) > ATOL
        if reposed:
            obj.set_world_pose(position=pos, orientation=quat)
        values = view._backend_utils.convert(rates.reshape(1, 6), device=view._device, dtype='float32')
        view.set_velocities(values)
        p_error, q_error = pose_error(obj.get_current_dynamic_state(), pos, quat)
        live = cpu(view.get_velocities()).reshape(6)
        diff = np.abs(live - rates)
        if not np.isfinite(np.r_[p_error, q_error, live]).all() or max(p_error, q_error, diff.max()) > ATOL:
            raise RuntimeError(f'Archived rigid state readback failed for {name}')
        bodies[name] = {'position_error_m': p_error, 'quaternion_component_error': q_error,
                        'linear_error_m_per_s': float(diff[:3].max()), 'angular_error_rad_per_s': float(diff[3:].max()),
                        'prior_linear_error_m_per_s': float(np.abs(live_before[:3]-rates[:3]).max()),
                        'prior_angular_error_rad_per_s': float(np.abs(live_before[3:]-rates[3:]).max()), 'reposed': reposed}
    if action != int(env.take_action_cnt[0]) or tick != int(env.sim._sim_step_counter):
        raise RuntimeError('The rigid restore advanced the action or physics clock')
    return {'stage': 'after_usd_pose_and_warmup', 'atol': ATOL, 'physics_step': tick,
            'source_step': int(source['step_idx'][row]), 'bodies': bodies}

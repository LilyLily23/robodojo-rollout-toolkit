"""Render repaired suffixes without editing prim visibility or advancing physics."""

import json
import os
from pathlib import Path

import numpy as np

AA = '/rtx/post/aa/op'
SPP = '/rtx/directLighting/sampledLighting/samplesPerPixel'
DENOISER = '/rtx-transient/dldenoiser/enabled'
SPECULAR_SPP = '/rtx/reflections/sampledLighting/samplesPerPixel'
GI_SPP = '/rtx/indirectDiffuse/fetchSampleCount'
REFLECTIONS = '/rtx/reflections/enabled'
LIMITED_AA = '/rtx-transient/post/aa/limitedOps'
AUTO_EXPOSURE = '/rtx/post/tonemap/autoExposure/enabled'
CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


def profile():
    name = os.environ.get('RD_REPAIR_RENDER', 'fxaa16')
    if name == 'fxaa16':
        return name, {SPP: 16, DENOISER: True}, 4
    if name in ('fxaa', 'frozen_probe', 'dlaa_after_restore',
                'dlaa_after_restore_exact', 'dlaa_after_restore_earlier',
                'dlaa_after_restore_motion', 'dlaa_after_restore_motion_earlier',
                'dlaa_after_restore_motion_exact'):
        return name, {}, 1
    if name == 'fxaa_specular':
        return name, {SPECULAR_SPP: 16, GI_SPP: 8}, 2
    raise ValueError(f'Unknown replay render profile: {name}')


def visibility(env):
    from pxr import Usd, UsdGeom, UsdPhysics

    out = {}
    for prim in env.stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        shape = UsdGeom.Imageable(prim)
        if shape:
            out[str(prim.GetPath())] = str(shape.ComputeVisibility(Usd.TimeCode.Default()))
    if not out:
        raise RuntimeError('No rigid-body visibility opinions could be read')
    return out


def frame(env):
    env.obs_manager.render_for_capture()
    obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
    if not all(cam in obs.get('vision', {}) for cam in CAMERAS):
        raise RuntimeError('Missing camera in replay observation')
    return obs


def image_arrays(obs):
    colors = {}
    for cam in CAMERAS:
        color = obs['vision'][cam]['color']
        if hasattr(color, 'cpu'):
            color = color.cpu().numpy()
        color = np.asarray(color)
        if color.ndim != 3 or color.shape[-1] != 3 or color.dtype != np.uint8:
            raise ValueError(f'Unexpected RGB shape or dtype for {cam}: {color.shape} {color.dtype}')
        colors[cam] = color
    return colors


def sampled_frame(env, passes):
    obs = frame(env)
    if passes == 1:
        return obs
    sums = {cam: data.astype(np.uint16) for cam, data in image_arrays(obs).items()}
    for _ in range(passes - 1):
        obs = frame(env)
        for cam, color in image_arrays(obs).items():
            sums[cam] += color
    for cam, values in sums.items():
        obs['vision'][cam]['color'] = ((values + passes // 2) // passes).astype(np.uint8)
    return obs


def prepare(env, out_dir):
    import carb.settings

    name, overrides, passes = profile()
    settings = carb.settings.get_settings()
    if settings.get('/rtx/rendermode') != 'RaytracedLighting' or settings.get(AA) != 2:
        raise RuntimeError('Repaired clips require RTX real-time with FXAA from scene creation')
    before = visibility(env)
    start = int(env.take_action_cnt[0])
    tick = int(env.sim._sim_step_counter)
    env._abort_video_writers(env_idx_list=[0])
    set_render_settings(settings, overrides)
    use_dlaa = name.startswith('dlaa_after_restore')
    if use_dlaa:
        set_render_settings(settings, {AA: 4})
    warmup = 64 if use_dlaa else 24
    for _ in range(warmup):
        frame(env)
    after = visibility(env)
    if before != after or int(env.take_action_cnt[0]) != start or int(env.sim._sim_step_counter) != tick:
        raise RuntimeError('Render-only warmup changed rigid visibility or advanced physics')
    if os.environ.get('RD_REPAIR_PROBE') == '1':
        from PIL import Image

        debug = Path(out_dir) / 'render_probe'
        debug.mkdir(exist_ok=True)
        for number in range(6):
            obs = sampled_frame(env, passes)
            for cam, color in image_arrays(obs).items():
                Image.fromarray(color).save(debug / f'{cam}_{number}.png')
        (debug / 'visibility.json').write_text(json.dumps(after, indent=2) + '\n')
    observed = {key: settings.get(key) for key in (
        AA, SPP, SPECULAR_SPP, GI_SPP, DENOISER, REFLECTIONS, LIMITED_AA, AUTO_EXPOSURE,
        '/rtx/rendermode', '/rtx/indirectDiffuse/enabled', '/rtx/directLighting/enabled',
        '/rtx/rtpt/cached/enabled', '/rtx/reflections/denoiser/enabled')}
    return {'profile': name, 'render_passes_per_action': passes, 'warmup_passes': warmup,
            'settings': observed, 'visibility_stable': True, 'physics_steps_in_warmup': 0,
            'rigid_prims': len(after), 'invisible_rigid_prims': sum(v == 'invisible' for v in after.values())}


def set_render_settings(settings, changes):
    for key, value in changes.items():
        if settings.get(key) is None:
            raise ValueError(f'Missing installed renderer setting {key}')
        settings.set(key, value)
        if settings.get(key) != value:
            raise RuntimeError(f'Render setting {key} differs from {value!r}')


def frozen_probe(env, out):
    import carb.settings
    from PIL import Image

    settings = carb.settings.get_settings()
    changes = [('fxaa_native', {}, 1), ('fxaa_averaged', {}, 16),
               ('fxaa_specular_16', {SPECULAR_SPP: 16}, 1),
               ('fxaa_gi_8', {GI_SPP: 8}, 1),
               ('fxaa_no_reflections', {REFLECTIONS: False}, 1),
               ('fxaa_without_ray_reconstruction', {DENOISER: False}, 1),
               ('dlaa_new_history', {AA: 4}, 1)]
    state = int(env.sim._sim_step_counter), int(env.take_action_cnt[0]), visibility(env)
    notes = {}
    for name, override, passes in changes:
        restore = {key: settings.get(key) for key in override}
        if any(value is None for value in restore.values()):
            notes[name] = {'missing': [key for key, value in restore.items() if value is None]}
            continue
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        try:
            set_render_settings(settings, override)
            for _ in range(64 if name == 'dlaa_new_history' else 12):
                frame(env)
            for number in range(12):
                for cam, color in image_arrays(sampled_frame(env, passes)).items():
                    Image.fromarray(color).save(folder / f'{cam}_{number:02d}.png')
            notes[name] = {'override': override, 'render_passes_per_frame': passes,
                           'observed': {key: settings.get(key) for key in (AA, SPP, SPECULAR_SPP,
                                                                         GI_SPP, REFLECTIONS, DENOISER)}}
        finally:
            set_render_settings(settings, restore)
    if state != (int(env.sim._sim_step_counter), int(env.take_action_cnt[0]), visibility(env)):
        raise RuntimeError('Frozen comparison changed the simulated state')
    (out / 'probe.json').write_text(json.dumps(notes, indent=2) + '\n')
    return notes


class RigidTrace:
    def __init__(self, env):
        import objstate

        index = objstate.build_index(env.scene_manager, 0)
        self.posed = [*index['rigid'], *index['dynamic']]
        self.steps = []
        self.positions = []
        self.orientations = []
        self.velocity = []

    def append(self, env):
        positions, orientations, velocities = [], [], []
        for key, _instance, obj in self.posed:
            if key.startswith('rigid/'):
                state = obj.get_current_dynamic_state()
                p, q = state.position, state.orientation
                velocity = state.linear_velocity
            else:
                p, q = obj.get_world_pose()
                velocity = np.zeros(3)
            positions.append(cpu(p).reshape(3))
            orientations.append(cpu(q).reshape(4))
            velocities.append(cpu(velocity).reshape(3))
        self.steps.append(int(env.take_action_cnt[0]))
        self.positions.append(positions)
        self.orientations.append(orientations)
        self.velocity.append(velocities)

    def save(self, filename):
        dimensions = (len(self.steps), len(self.posed))
        tensors = dict(step_idx=self.steps,
                       positions=np.asarray(self.positions, dtype=np.float32).reshape(*dimensions, 3),
                       orientations=np.asarray(self.orientations, dtype=np.float32).reshape(*dimensions, 4),
                       linear_velocity=np.asarray(self.velocity, dtype=np.float32).reshape(*dimensions, 3))
        if any(not np.isfinite(value).all() for value in tensors.values()):
            raise RuntimeError('Non-finite rigid trajectory detected')
        if np.any(np.diff(self.steps) != 1):
            raise RuntimeError('Rigid trajectory has missing steps')
        np.savez_compressed(filename, names=[key for key, _, _ in self.posed], **tensors)


def cpu(value):
    return np.asarray(value.detach().cpu() if hasattr(value, 'detach') else value, dtype=np.float32)

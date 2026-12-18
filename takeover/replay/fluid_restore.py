"""Bind archived liquid particles to the same model after rebuilding its scene."""

import re

import numpy as np


def stable_fluid_name(name):
    # LayoutManager appends a process-global object counter to the prim leaf.
    return re.sub(r'_[0-9]+(?=#[0-9]+$)', '', name)


def match_fluid_names(recorded, live):
    if len(recorded) != len(set(recorded)) or len(live) != len(set(live)) or len(recorded) != len(live):
        raise ValueError(f'Archived and live fluid objects differ: {recorded!r} vs {live!r}')
    mapping = {name: name for name in live if name in recorded}
    archived_rest = [name for name in recorded if name not in mapping]
    live_rest = [name for name in live if name not in mapping]
    for name in live_rest:
        matches = [source for source in archived_rest if stable_fluid_name(source) == stable_fluid_name(name)]
        if len(matches) != 1:
            raise ValueError(f'Cannot uniquely match live fluid {name} to archived instances {archived_rest!r}')
        mapping[name] = matches[0]
        archived_rest.remove(matches[0])
    return mapping


def prepare_fluid_archive(env, data, step):
    """Put exactly matched archived arrays in live-object order for restore."""
    import objstate

    live = objstate.build_index(env.scene_manager, 0)['fluid']
    names = data['fluid_names']
    mapping = match_fluid_names(names, [name for name, _, _ in live])
    steps = data['fluid_step_idx']
    matches = np.flatnonzero(steps == step)
    if len(matches) != 1:
        raise ValueError(f'Expected one fluid sample at step {step}, found {len(matches)}')
    row = int(matches[0])
    archive = dict(data, fluid_names=[name for name, _, _ in live])
    indices = {name: index for index, name in enumerate(names)}
    targets = {}
    for index, (name, _, obj) in enumerate(live):
        source = mapping[name]
        previous = indices[source]
        samples = data[f'fluid_{previous}_particles']
        if samples.ndim != 3 or samples.shape[0] != len(steps) or samples.shape[2] != 3:
            raise ValueError(f'Malformed particle archive for {source}: {samples.shape}')
        points = np.asarray(samples[row], dtype=np.float32)
        current, _, _ = obj.get_particle_positions()
        if not points.size or points.shape != current.shape or not np.isfinite(points).all():
            raise ValueError(f'Invalid particle positions for {source}: {points.shape} vs {current.shape}')
        archive[f'fluid_{index}_particles'] = samples
        if f'fluid_{previous}_vel' in data:
            archive[f'fluid_{index}_vel'] = data[f'fluid_{previous}_vel']
        else:
            archive.pop(f'fluid_{index}_vel', None)
        targets[name] = (obj, samples, source)
    return archive, (steps, row, targets)


def complete_fluid_restore(env, prepared, *, estimate_velocity=False):
    """Verify material particle positions and record the sampled velocity method."""
    from pxr import Vt

    steps, row, targets = prepared
    velocity_dt = None
    if estimate_velocity and row > 0:
        steps_apart = int(steps[row]) - int(steps[row - 1])
        ticks_per_action = int(env.obs_manager.collect_interval)
        velocity_dt = steps_apart * ticks_per_action * env.sim.sim.get_physics_dt()
        if not np.isfinite(velocity_dt) or velocity_dt <= 0:
            raise ValueError(f'Invalid elapsed time between fluid samples: {velocity_dt}')

    objects = {}
    for name, (obj, samples, source) in targets.items():
        points = np.asarray(samples[row], dtype=np.float32)
        written, _, _ = obj.get_particle_positions()
        if not np.array_equal(written, points):
            raise RuntimeError(f'USD particle position readback differs for {name}')
        velocity_mode = 'retained_no_previous_sample' if estimate_velocity else 'retained'
        if velocity_dt is not None:
            velocities = (points - np.asarray(samples[row - 1], dtype=np.float32)) / velocity_dt
            if not np.isfinite(velocities).all():
                raise ValueError(f'Invalid estimated particle velocities for {name}')
            attr = obj.point_instancer.GetVelocitiesAttr()
            if not attr.Set(Vt.Vec3fArray.FromNumpy(velocities)):
                raise RuntimeError(f'USD particle velocity write failed for {name}')
            if not np.array_equal(np.asarray(attr.Get(), dtype=np.float32), velocities):
                raise RuntimeError(f'USD particle velocity readback differs for {name}')
            velocity_mode = 'backward_difference'
        objects[name] = {'archived_instance': source, 'match': 'exact' if name == source else 'stable_model',
                         'positions': 'usd_readback_equal', 'particles': len(points), 'velocity': velocity_mode}
    return {'sample_step': int(steps[row]), 'velocity_dt_seconds': velocity_dt, 'objects': objects}

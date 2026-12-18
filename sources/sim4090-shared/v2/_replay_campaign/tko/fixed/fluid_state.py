"""Validate archived fluid positions and estimate velocity for offline replay."""

import numpy as np


def prepare_fluid_archive(env, data, step):
    """Put archived arrays in live-object order for the legacy restore routine."""
    import objstate

    live = objstate.build_index(env.scene_manager, 0)["fluid"]
    names = data["fluid_names"]
    if len(names) != len(set(names)) or set(names) != {name for name, _, _ in live}:
        raise ValueError(f"Archived and live fluid objects differ: {names!r} vs {[name for name, _, _ in live]!r}")

    steps = data["fluid_step_idx"]
    matches = np.flatnonzero(steps == step)
    if len(matches) != 1:
        raise ValueError(f"Expected one fluid sample at step {step}, found {len(matches)}")

    row = int(matches[0])
    by_name = {name: index for index, name in enumerate(names)}
    archive = dict(data, fluid_names=[name for name, _, _ in live])
    targets = {}
    for index, (name, _, obj) in enumerate(live):
        samples = data[f"fluid_{by_name[name]}_particles"]
        if samples.ndim != 3 or samples.shape[0] != len(steps) or samples.shape[2] != 3:
            raise ValueError(f"Malformed particle archive for {name}: {samples.shape}")
        points = np.asarray(samples[row], dtype=np.float32)
        current, _, _ = obj.get_particle_positions()
        if not points.size or points.shape != current.shape or not np.isfinite(points).all():
            raise ValueError(f"Invalid particle positions for {name}: {points.shape} vs {current.shape}")
        archive[f"fluid_{index}_particles"] = samples
        targets[name] = (obj, samples)
    return archive, (steps, row, targets)


def complete_fluid_restore(env, prepared, *, estimate_velocity=False):
    """Check position readback and write velocities after the render warmup."""
    from pxr import Vt

    steps, row, targets = prepared
    velocity_dt = None
    if estimate_velocity and row > 0:
        steps_apart = int(steps[row]) - int(steps[row - 1])
        ticks_per_action = int(env.obs_manager.collect_interval)
        velocity_dt = steps_apart * ticks_per_action * env.sim.sim.get_physics_dt()
        if not np.isfinite(velocity_dt) or velocity_dt <= 0:
            raise ValueError(f"Invalid elapsed time between fluid samples: {velocity_dt}")

    objects = {}
    for name, (obj, samples) in targets.items():
        points = np.asarray(samples[row], dtype=np.float32)
        written, _, _ = obj.get_particle_positions()
        if not np.array_equal(written, points):
            raise RuntimeError(f"USD particle position readback differs for {name}")
        velocity_mode = "retained"
        if velocity_dt is not None:
            velocities = (points - np.asarray(samples[row - 1], dtype=np.float32)) / velocity_dt
            if not np.isfinite(velocities).all():
                raise ValueError(f"Invalid estimated particle velocities for {name}")
            attr = obj.point_instancer.GetVelocitiesAttr()
            if not attr.Set(Vt.Vec3fArray.FromNumpy(velocities)):
                raise RuntimeError(f"USD particle velocity write failed for {name}")
            if not np.array_equal(np.asarray(attr.Get(), dtype=np.float32), velocities):
                raise RuntimeError(f"USD particle velocity readback differs for {name}")
            velocity_mode = "backward_difference"
        elif estimate_velocity:
            velocity_mode = "retained_no_previous_sample"
        objects[name] = {"positions": "usd_readback_equal", "particles": len(points),
                         "velocity": velocity_mode}

    return {"sample_step": int(steps[row]), "velocity_dt_seconds": velocity_dt, "objects": objects}

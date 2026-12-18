"""Reconstruction of the recorded fluid velocity from preceding frames."""

import numpy as np


def restore_estimated_velocities(env, data, step):
    import objstate
    from pxr import Vt

    live = {name: obj for name, _, obj in objstate.build_index(env.scene_manager, 0)["fluid"]}
    sample_steps = data["fluid_step_idx"]
    row = objstate.particle_step_index(data, step)
    if row < 1 or sample_steps[row] != step:
        raise ValueError(f"Cannot estimate fluid velocity at frame {step}")
    control_dt = env.obs_manager.collect_interval * env.sim.sim.get_physics_dt()
    dt = (sample_steps[row] - sample_steps[row - 1]) * control_dt
    for i, name in enumerate(data["fluid_names"]):
        obj = live[name]
        points = data[f"fluid_{i}_particles"]
        v = np.asarray((points[row] - points[row - 1]) / dt, dtype=np.float32)
        attr = obj.point_instancer.GetVelocitiesAttr()
        if not attr.Set(Vt.Vec3fArray.FromNumpy(v)):
            raise RuntimeError(f"Could not set velocity for {name}")
        np.testing.assert_array_equal(np.asarray(attr.Get(), dtype=np.float32), v)
    print(f"[particle] restored backward-difference velocities at anchor {step}, dt={dt}", flush=True)

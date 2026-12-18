"""Sample live fluid velocity and the 25 Hz position stream on the same trajectory."""
import json
import os
from pathlib import Path

import numpy as np

import objstate


def run(env, all_robots, data, actions, out_dir, anchor, switch, restore):
    start = int(os.environ.get("ARM4_FIT_START", anchor))
    length = int(os.environ.get("ARM4_FIT_FRAMES", 96))
    row = objstate.step_index(data, start)
    names = data["fluid_names"]
    (name,) = names
    live = {key: obj for key, _, obj in objstate.build_index(env.scene_manager, 0)["fluid"]}
    instancer = live[name].point_instancer
    pos_attr = instancer.GetPositionsAttr()
    vel_attr = instancer.GetVelocitiesAttr()

    env._stream_vision = lambda *_args, **_kwargs: None
    restore(row)
    horizon = min(len(actions), start + length)
    points = []
    velocity = []

    def snapshot():
        xyz = np.asarray(pos_attr.Get(), dtype=np.float32).copy()
        speed = np.asarray(vel_attr.Get(), dtype=np.float32).copy()
        if xyz.shape != speed.shape or xyz.ndim != 2 or xyz.shape[1] != 3:
            raise RuntimeError(f"Unexpected particle arrays {xyz.shape} and {speed.shape}")
        points.append(xyz)
        velocity.append(speed)

    snapshot()
    for index in range(start, horizon):
        env.end_flag[0] = False
        env.take_action(actions[index])
        snapshot()
    actual = int(env.take_action_cnt[0])
    if actual != horizon - start:
        raise RuntimeError(f"Applied {actual} actions, expected {horizon-start}")

    output = Path(out_dir)
    np.savez_compressed(output / "fit_trace.npz",
                        sample_step=np.arange(start, horizon + 1),
                        positions=np.array(points), velocities=np.array(velocity))
    report = {
        "dt_physics_s": float(env.sim.sim.get_physics_dt()),
        "physics_steps_per_action": int(env.obs_manager.collect_interval),
        "first_step": start,
        "last_step": horizon,
        "first_matches_archive": bool(np.array_equal(
            points[0], data["fluid_0_particles"][objstate.particle_step_index(data, start)]
        )),
        "particles": len(points[0]),
    }
    (output / "fit_trace.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[fit-trace]", report, flush=True)
    return report

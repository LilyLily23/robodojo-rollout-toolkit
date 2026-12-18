"""Render archived states, with a PhysX step callback to verify no advancement."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import omni.physx

import objstate


def run(env, all_robots, data, actions, out_dir, anchor, switch, restore):
    steps = [int(item) for item in os.environ["ARM4_SNAPSHOT_STEPS"].split(",")]
    index = objstate.build_index(env.scene_manager)
    if data["fluid_names"]:
        kind, field = "fluid", "fluid_0_particles"
        fluid = index[kind][0][-1]
        attr = fluid.point_instancer.GetPositionsAttr()
    else:
        kind, field = "garment", "garment_0_points"
        attr = index[kind][0][-1]._prim.GetAttribute("points")
    scene = attr.GetPrim().GetStage()
    initial = int(env.sim._sim_step_counter)
    physics_steps = 0

    def on_step(dt):
        nonlocal physics_steps
        physics_steps += 1

    subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)
    records = []
    try:
        for frame, step in enumerate(steps):
            row = objstate.step_index(data, step)
            particle_row = objstate.particle_step_index(data, step) if kind == "fluid" else row
            restore(row)
            env.obs_manager.render_for_capture()
            vision = env.obs_manager.get_obs(env_idx_list=[0])[0]["vision"]
            for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                color = np.asarray(vision[camera]["color"])
                outfile = Path(out_dir) / f"{frame:02d}_step{step}_{camera}.png"
                if not cv2.imwrite(str(outfile), cv2.cvtColor(color, cv2.COLOR_RGB2BGR)):
                    raise RuntimeError(f"Could not save {outfile}")
            current = np.asarray(attr.Get(), dtype=np.float32)
            recorded = data[field][particle_row]
            records.append({
                "step": step, "particles": len(current),
                "recorded_positions_exact": bool(np.array_equal(recorded, current)),
            })
    finally:
        del subscription
    report = {
        "kind": kind, "frames": records, "physics_callbacks": physics_steps,
        "physics_counter_delta": int(env.sim._sim_step_counter) - initial,
        "surface_prims": [str(p.GetPath()) for p in scene.Traverse() if "isosurface" in str(p.GetPath()).lower()],
    }
    (Path(out_dir) / "archived_render.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[archived-render]", report, flush=True)
    if physics_steps or report["physics_counter_delta"]:
        raise RuntimeError("Physics advanced while rendering the archived states")
    return report

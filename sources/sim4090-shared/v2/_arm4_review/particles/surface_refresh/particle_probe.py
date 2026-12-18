"""Check whether one action-free physics step rebuilds the displayed liquid surface."""

import hashlib
import json
import os
from pathlib import Path

import carb.settings
import cv2
import numpy as np
import omni.physx
from pxr import UsdGeom, Vt

import objstate


def run(env, all_robots, data, actions, out_dir, anchor, switch, restore):
    (name,) = data["fluid_names"]
    fluids = {key: obj for key, _, obj in objstate.build_index(env.scene_manager)["fluid"]}
    fluid = fluids[name]
    instancer = fluid.point_instancer
    surface = UsdGeom.Mesh.Get(instancer.GetPrim().GetStage(),
                              fluid.particle_system_path + "/Isosurface")
    settings = carb.settings.get_settings()
    if not surface or settings.get("/rtx/post/aa/op") != 2:
        raise RuntimeError("Expected a PhysX isosurface and the FXAA renderer")

    steps = [int(step) for step in os.environ["ARM4_SNAPSHOT_STEPS"].split(",")]
    out_dir = Path(out_dir)
    initial_actions = int(env.take_action_cnt[0])
    initial_counter = int(env.sim._sim_step_counter)
    callbacks = 0

    def on_physics_step(dt):
        nonlocal callbacks
        callbacks += 1

    def capture(frame, phase):
        for _ in range(3):
            env.obs_manager.render_for_capture()
            vision = env.obs_manager.get_obs(env_idx_list=[0])[0]["vision"]
        for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            pixels = np.asarray(vision[camera]["color"])
            outfile = out_dir / f"{frame:02d}_{phase}_{camera}.png"
            if not cv2.imwrite(str(outfile), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
                raise RuntimeError(f"Could not save {outfile}")
        points = np.asarray(surface.GetPointsAttr().Get() or [], dtype=np.float32)
        faces = np.asarray(surface.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int32)
        return {
            "vertices": len(points),
            "face_indices": len(faces),
            "mesh_digest": hashlib.sha256(points.tobytes() + faces.tobytes()).hexdigest(),
        }

    reports = []
    subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(on_physics_step)
    try:
        for frame, step in enumerate(steps):
            row = objstate.step_index(data, step)
            particle_row = objstate.particle_step_index(data, step)
            if data["fluid_step_idx"][particle_row] != step:
                raise ValueError(f"Expected an exact fluid sample at {step}")
            expected = data["fluid_0_particles"][particle_row]
            before_callbacks = callbacks
            restore(row)
            before = capture(frame, "frozen")
            pos_attr = instancer.GetPositionsAttr()
            np.testing.assert_array_equal(np.asarray(pos_attr.Get(), dtype=np.float32), expected)
            if callbacks != before_callbacks:
                raise RuntimeError("Physics advanced while capturing a frozen state")

            velocities = instancer.GetVelocitiesAttr()
            if not velocities.Set(Vt.Vec3fArray.FromNumpy(np.zeros_like(expected))):
                raise RuntimeError("Could not zero fluid velocities")
            env.sim_step(render=False)
            after = capture(frame, "one_tick")
            if callbacks != before_callbacks + 1:
                raise RuntimeError("Expected exactly one physics step")
            actual = np.asarray(pos_attr.Get(), dtype=np.float32)
            error_mm = np.linalg.norm(actual - expected, axis=1) * 1000
            reports.append({
                "step": step,
                "particles": len(actual),
                "frozen_matches_archive": True,
                "frozen": before,
                "one_tick": after,
                "rms_after_tick_mm": float(np.sqrt(np.mean(error_mm ** 2))),
                "p95_after_tick_mm": float(np.percentile(error_mm, 95)),
                "max_after_tick_mm": float(error_mm.max()),
            })
    finally:
        del subscription

    report = {
        "layout": {"task": "pour_liquid_into_cup", "selector": 1, "layout": 18},
        "dt_s": float(env.sim.sim.get_physics_dt()),
        "physics_callbacks": callbacks,
        "physics_counter_delta": int(env.sim._sim_step_counter) - initial_counter,
        "actions_executed": int(env.take_action_cnt[0]) - initial_actions,
        "frames": reports,
    }
    if report["actions_executed"] or report["physics_counter_delta"] != len(steps):
        raise RuntimeError(f"Unexpected physics or action counts: {report}")
    (out_dir / "surface_refresh.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[surface-refresh]", json.dumps(report), flush=True)
    return report

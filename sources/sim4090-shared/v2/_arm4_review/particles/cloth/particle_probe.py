"""Measure the difference between the authored cloth mesh and the PhysX view."""
import json
import os
from pathlib import Path

import numpy as np

import objstate


def run(env, all_robots, data, actions, out_dir, anchor, switch, restore):
    import omni.physics.tensors
    from pxr import Usd, UsdGeom

    row = objstate.step_index(data, anchor)
    next_row = objstate.step_index(data, anchor + 1)
    target = data["garment_0_points"][row]
    following = data["garment_0_points"][next_row]
    (name,) = data["garment_names"]
    live = {name: obj for name, _, obj in objstate.build_index(env.scene_manager, 0)["garment"]}
    cloth = live[name]
    prim = cloth._prim
    report = {"cloth_prim": str(prim.GetPath()), "configured_device": str(cloth._device),
              "anchor": anchor, "switch": switch}
    out = Path(out_dir)
    arrays = {"ref_0": target, "ref_1": following}
    env._stream_vision = lambda *_args, **_kwargs: None
    view = None

    try:
        sim = omni.physics.tensors.create_simulation_view("torch")
        view = sim.create_particle_cloth_view(str(prim.GetPath()))
        report["tensor_backend"] = {"count": int(view.count), "device": str(sim.device)}
        if view.count != 1:
            view = None
    except Exception as exc:
        report["tensor_error"] = f"{type(exc).__name__}: {exc}"

    def snap(label):
        arrays[label + "_positions"] = np.asarray(
            prim.GetAttribute("points").Get(), dtype=np.float32
        ).reshape(-1, 3).copy()
        arrays[label + "_local_to_world"] = np.array(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        )
        if view is not None:
            for field in ("positions", "velocities"):
                try:
                    buffer = getattr(view, "get_" + field)()
                    arrays[label + "_physics_" + field] = (
                        buffer.detach().cpu().numpy().reshape(-1, 3).copy()
                    )
                except Exception as exc:
                    report[label + "_tensor_" + field + "_error"] = str(exc)

    snap("before")
    report["restore_report"] = restore(row)
    snap("p0")
    original = env.sim_step
    ticks = 0

    def counted_step(render=True):
        nonlocal ticks
        original(render=render)
        ticks += 1
        if ticks == 1:
            snap("tick_1")

    env.sim_step = counted_step
    try:
        env.take_action(actions[anchor])
    finally:
        env.sim_step = original
    snap("p1")
    report["physics_ticks"] = ticks
    report["stage_dt"] = float(env.sim.sim.get_physics_dt())
    (out / "cloth_probe.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(out / "cloth_particles.npz", **arrays)
    print("[cloth-probe]", report["tensor_backend"] if "tensor_backend" in report else report, flush=True)
    return report

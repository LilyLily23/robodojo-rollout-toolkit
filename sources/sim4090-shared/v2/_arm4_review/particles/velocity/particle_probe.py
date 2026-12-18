"""Read rendered and physics-exported particles before and after the next action."""
import json
import os
from pathlib import Path

import numpy as np

import objstate


def vec(value):
    return np.asarray(value, dtype=np.float32).reshape(-1, 3).copy()


def sample(obj):
    prim = obj.point_instancer.GetPrim()
    return {
        "positions": vec(obj.point_instancer.GetPositionsAttr().Get()),
        "simulation_points": vec(prim.GetAttribute("physxParticle:simulationPoints").Get() or []),
        "velocities": vec(obj.point_instancer.GetVelocitiesAttr().Get() or []),
    }


def run(env, all_robots, data, actions, out_dir, anchor, switch, restore):
    label = os.environ.get("ARM4_PARTICLE_TRIAL", "restore")
    k = int(os.environ.get("ARM4_PARTICLE_STEP", anchor))
    start_state = objstate.step_index(data, k)
    reference_steps = data["fluid_step_idx"]
    i = objstate.particle_step_index(data, k)
    j = np.flatnonzero(reference_steps == k + 1)
    (key,) = data["fluid_names"]
    live = {name: e for name, _, e in objstate.build_index(env.scene_manager, 0)["fluid"]}
    obj = live[key]
    out = Path(out_dir)
    log = {}
    arrays = {}
    for name, index in (("ref_previous", i - 1), ("ref_0", i),
                        ("ref_1", int(j[0]) if len(j) else -1)):
        if index >= 0:
            arrays[name] = data["fluid_0_particles"][index]
    print("[particle] start", label, k, "anchor", anchor, "switch", switch,
          "sampled", int(reference_steps[i]), "path", obj.particle_point_instancer_path, flush=True)
    import carb.settings
    settings = carb.settings.get_settings()
    log["settings"] = {key: settings.get(f"/physics/{key}") for key in (
        "updateToUsd", "updateParticlesToUsd", "updateVelocitiesToUsd", "outputVelocitiesLocalSpace",
    )}
    log["fabric"] = bool(env.use_fabric)
    log["particle_settings"] = {str(a.GetName()): str(a.Get())[:160] for a in
                                obj.particle_system.GetPrim().GetAuthoredAttributes()}
    log["physx_gpu_dynamics"] = str(next(
        p.GetAttribute("physxScene:enableGPUDynamics").Get() for p in obj.stage.Traverse()
        if p.GetTypeName() == "PhysicsScene"
    ))
    prim = obj.point_instancer.GetPrim()
    log["instancer_transform"] = {str(a.GetName()): str(a.Get()) for a in prim.GetAuthoredAttributes()
                                  if str(a.GetName()).startswith("xformOp")}
    log["api"] = [a for a in dir(obj) if "particle" in a]
    log["stage_dt"] = float(env.sim.sim.get_physics_dt())
    log["control_interval"] = int(env.obs_manager.collect_interval)

    def snap(prefix):
        for name, points in sample(obj).items():
            arrays[prefix + "_" + name] = points
        log[prefix] = int(env.take_action_cnt[0])

    snap("before")
    env._stream_vision = lambda *_args, **_kwargs: None
    if label in {"prefix", "prefix_marker"}:
        for act in actions[:k]:
            env.take_action(act)
        if env.take_action_cnt[0] != k:
            raise RuntimeError(f"prefix stopped at {env.take_action_cnt[0]}")
    elif label.startswith("restore"):
        log["restore_report"] = restore(start_state)
    else:
        raise ValueError(label)
    snap("p0")

    if label != "restore" and label.startswith("restore"):
        from pxr import Vt

        prev = int(reference_steps[i - 1])
        if label == "restore_backward":
            v = (arrays["ref_0"] - arrays["ref_previous"]) / (
                (k - prev) * log["stage_dt"] * log["control_interval"]
            )
        else:
            v = np.zeros_like(arrays["ref_0"])
            if label == "restore_velocity_marker":
                v[:, 0] = 1.0
        attr = obj.point_instancer.GetVelocitiesAttr()
        if not attr.Set(Vt.Vec3fArray.FromNumpy(v)):
            raise RuntimeError("USD velocity write was rejected")
        snap("authored")
    if label == "prefix_marker":
        authored = arrays["p0_positions"].copy()
        authored[:, 0] += 0.1
        obj.set_particle_positions(authored)
        snap("marker")

    # A saved objstate row follows one 25 Hz control action. Use its exact
    # next logged action and read at both the first 4 ms step and its end.
    original_step = env.sim_step
    ticks = 0

    def counted_step(render=True):
        nonlocal ticks
        original_step(render=render)
        ticks += 1
        if ticks in (1, 2, 5, 10):
            snap(f"tick_{ticks}")

    env.sim_step = counted_step
    try:
        env.take_action(actions[k])
    finally:
        env.sim_step = original_step
    snap("p1")
    log["physics_ticks"] = ticks
    log["trial"] = label
    log["tested_step"] = k
    log["anchor"] = anchor
    log["switch_step"] = switch
    log["fluid_reference_step"] = int(reference_steps[i])
    log["has_ref_k_plus_1"] = bool(len(j))
    log["rigid0"] = data["rigid_pos"][start_state].tolist()

    np.savez_compressed(out / "particles.npz", **arrays)
    (out / "particle_probe.json").write_text(json.dumps(log, indent=2, default=str) + "\n")
    print("[particle] finished", label, k, "ticks", ticks, "arrays",
          {name: value.shape for name, value in arrays.items()}, flush=True)
    return log

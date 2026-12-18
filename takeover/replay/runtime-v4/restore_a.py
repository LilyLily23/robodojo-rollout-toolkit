"""Approach A for objstate-restore takeover: short physical re-warm before handover.

Why
---
A pure teleport restores every recorded *pose* and *velocity* exactly, but a
PhysX contact is not part of that state: which finger touches the block, with
what penetration and what solver warm-start history.  On `build_tower s0 l0`
step 307 the carried block is slipping inside a closed gripper at 0.43 m/s, so
the teleported scene starts one solver iteration away from a completely
different contact outcome and the expert inherits a scene it cannot recover.

The fix is not to replay from step 0 (that is a different, invalid route) but to
restore at an *earlier* step `A = T - k` and let real physics run the recorded
actions for those `k` steps.  The scene then arrives at `T` with genuine
contacts, genuine velocities and a genuine render history, while still taking
over at exactly `T`.

Two ways to choose `A`
----------------------
``fixed``   ``A = T - pre``.  Cheap, but if `A` is itself a violent moment the
            teleport lands in the same trap.
``static``  walk back from ``T - pre`` until the recorded scene is quasi-static
            (all body speeds and robot joint speeds below a threshold).  A
            resting scene is one whose next step is decided by geometry alone,
            so the teleport reproduces it.  This is the default.

The module also carries the measurement that decides whether the approach works
at all: :func:`replay_with_drift` steps the recorded actions from `A` to `T` and
compares the *realized* state against the recorded per-step objstate, so the
drift is a number, not an opinion.
"""

from __future__ import annotations

import json
import os

import numpy as np

#: Default quasi-static thresholds.  Linear and angular are separate because
#: they have different units and, measured on `build_tower`, a *resting* block
#: still carries ~0.074 rad/s of solver jitter while its linear speed is 0.002.
VEL_THR = 0.02
ANG_THR = 0.15
#: How far back `static` may walk from ``T - pre`` before giving up.
MAX_LOOKBACK = 64


# ---------------------------------------------------------------------------
# reading the recorded state
# ---------------------------------------------------------------------------
def _max_speed(data, row):
    """Largest recorded object speed at `row`, as ``(linear, angular)``.

    Only *objects* count.  The arm is position-controlled and its target is
    pinned to the restored pose, so a moving arm is not a hazard; a moving or
    jittering object is, because its next step is decided by a contact that the
    teleport cannot carry over.
    """
    lin = ang = 0.0
    arr = data.get("rigid_linvel")
    if arr is not None and len(arr):
        v = np.asarray(arr[row], dtype=np.float64)
        if np.isfinite(v).any():
            lin = float(np.nanmax(np.linalg.norm(v, axis=-1)))
    arr = data.get("rigid_angvel")
    if arr is not None and len(arr):
        v = np.asarray(arr[row], dtype=np.float64)
        if np.isfinite(v).any():
            ang = float(np.nanmax(np.linalg.norm(v, axis=-1)))
    for key in ("art_joint_vel",):
        arr = data.get(key)
        if arr is not None and len(arr):
            v = np.asarray(arr[row], dtype=np.float64)
            if np.isfinite(v).any():
                lin = max(lin, float(np.nanmax(np.abs(v))))
    return lin, ang


def _robot_speed(data, row):
    sp = 0.0
    for key in ("robot_arm_vel", "robot_grip_vel"):
        arr = data.get(key)
        if arr is not None and len(arr):
            v = np.asarray(arr[row], dtype=np.float64)
            if np.isfinite(v).any():
                sp = max(sp, float(np.nanmax(np.abs(v))))
    return sp


def plan_anchor(data, switch_step, pre=16, mode="static", vel_thr=VEL_THR,
                ang_thr=ANG_THR, max_lookback=MAX_LOOKBACK):
    """Choose the restore step `A` and therefore how many actions to resend.

    Returns ``(anchor_step, info)``.  ``anchor_step`` is always < `switch_step`
    unless `pre` is 0, in which case it equals `switch_step` and nothing is
    replayed (i.e. the old, unfixed behaviour).
    """
    steps = [int(s) for s in np.asarray(data["step_idx"])]
    lo, hi = steps[0], steps[-1]
    switch_step = int(switch_step)
    pre = max(0, int(pre))
    target = max(lo, switch_step - pre)
    info = {"mode": mode, "pre": pre, "switch_step": switch_step,
            "target_step": target, "vel_thr": float(vel_thr),
            "ang_thr": float(ang_thr), "candidates": []}

    if pre == 0:
        info.update(anchor_step=switch_step, replay_steps=0, reason="pre=0 (no re-warm)")
        return switch_step, info

    if mode == "fixed":
        lin, ang = _max_speed(data, steps.index(target))
        info.update(anchor_step=target, replay_steps=switch_step - target,
                    reason=f"fixed (obj lin {lin:.4f} ang {ang:.4f})")
        return target, info

    # -- static: walk back from `target` to the first quasi-static step -------
    rows = {s: i for i, s in enumerate(steps)}
    cand, best = [], None
    s = target
    stop = max(lo, target - int(max_lookback))
    while s >= stop:
        row = rows[s]
        lin, ang = _max_speed(data, row)
        rob_sp = _robot_speed(data, row)
        cand.append({"step": s, "obj_lin": round(lin, 5), "obj_ang": round(ang, 5),
                     "robot": round(rob_sp, 5)})
        if best is None or lin < best[1]:
            best = (s, lin, ang)
        if lin <= vel_thr and ang <= ang_thr:
            info["candidates"] = cand
            info.update(anchor_step=s, replay_steps=switch_step - s,
                        reason=f"quasi-static at {s} "
                               f"(obj lin {lin:.4f} <= {vel_thr}, ang {ang:.4f} <= {ang_thr})")
            return s, info
        s -= 1
    info["candidates"] = cand
    info.update(anchor_step=best[0], replay_steps=switch_step - best[0],
                reason=f"no quasi-static step in [{stop},{target}]; "
                       f"using calmest {best[0]} (obj lin {best[1]:.4f})")
    return best[0], info


# ---------------------------------------------------------------------------
# reading the live scene
# ---------------------------------------------------------------------------
def make_reader(env):
    """Index the posed objects the same way `objstate` records them."""
    import objstate as _objstate

    index = _objstate.build_index(env.scene_manager, 0)
    posed = list(index["rigid"]) + list(index["dynamic"])
    return posed


def read_posed(posed):
    """``(pos, quat, lin, ang)`` of the live poseable bodies, in recorded order."""
    pos, quat, lin, ang = [], [], [], []
    for _key, _i, obj in posed:
        try:
            st = obj.get_current_dynamic_state()
            pos.append(np.asarray(st.position, dtype=np.float64).reshape(3))
            quat.append(np.asarray(st.orientation, dtype=np.float64).reshape(4))
            lv = getattr(st, "linear_velocity", None)
            av = getattr(st, "angular_velocity", None)
            lin.append(np.asarray(lv, dtype=np.float64).reshape(3) if lv is not None
                       else np.zeros(3))
            ang.append(np.asarray(av, dtype=np.float64).reshape(3) if av is not None
                       else np.zeros(3))
        except Exception:  # noqa: BLE001 - kinematic bodies have no dynamic state
            p, q = obj.get_world_pose()
            pos.append(np.asarray(p, dtype=np.float64).reshape(3))
            quat.append(np.asarray(q, dtype=np.float64).reshape(4))
            lin.append(np.zeros(3))
            ang.append(np.zeros(3))
    if not pos:
        # Cloth-only scenes (fold_clothes) have no rigid/dynamic bodies: objstate
        # records rigid_pos as (T, 0, 3); the garment is tracked as particle
        # cloth. Rigid-body drift is then undefined rather than an error, so
        # return empty arrays and let the caller n == 0 paths handle it.
        # Without this, np.stack([]) raised ValueError on every fold cell.
        return (np.zeros((0, 3), dtype=np.float64), np.zeros((0, 4), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64))
    return (np.stack(pos), np.stack(quat), np.stack(lin), np.stack(ang))


def read_robot(robot_manager, robots):
    out = []
    for robot in robots:
        try:
            out.append(np.asarray(robot_manager.get_joint(robot)[0],
                                  dtype=np.float64).reshape(-1))
        except Exception:  # noqa: BLE001
            out.append(np.zeros(0))
    return out


# ---------------------------------------------------------------------------
# the re-warm itself
# ---------------------------------------------------------------------------
def replay_with_drift(env, robots, data, anchor_step, switch_step, prefix_acts,
                      dump_dir=None, tag="", dump_frame=None):
    """Step the recorded actions from `anchor_step` to `switch_step`, measuring drift.

    Returns a dict with the per-step drift of every body against the recorded
    objstate, plus the first/last step and the worst offender.  The drift is the
    quantity that decides whether approach A is sound: it is the error of the
    scene the expert is about to inherit.
    """
    steps = [int(s) for s in np.asarray(data["step_idx"])]
    rows = {s: i for i, s in enumerate(steps)}
    posed = make_reader(env)
    names = [k for k, _i, _o in posed]
    rm = env.robot_manager

    def _rec(step):
        """Compare the live scene with the recorded row of `step`."""
        row = rows.get(int(step))
        if row is None:
            return None
        rp = np.asarray(data["rigid_pos"][row], dtype=np.float64)
        pos, _q, lin, _a = read_posed(posed)
        n = min(len(rp), len(pos))
        err = np.linalg.norm(pos[:n] - rp[:n], axis=1) if n else np.zeros(0)
        rv = np.asarray(data["rigid_linvel"][row], dtype=np.float64)[:n]
        verr = np.linalg.norm(lin[:n] - rv, axis=1) if n else np.zeros(0)
        out = {
            "step": int(step),
            "n": int(n),
            "pos_err_m": err.tolist(),
            "pos_err_max_m": float(err.max()) if n else 0.0,
            "pos_err_mean_m": float(err.mean()) if n else 0.0,
            "vel_err_max": float(verr.max()) if n else 0.0,
        }
        if n:
            j = int(err.argmax())
            out["worst"] = names[j] if j < len(names) else str(j)
            out["worst_err_m"] = float(err[j])
        return out

    drift = {
        "anchor_step": int(anchor_step), "switch_step": int(switch_step),
        "names": names, "at_anchor": _rec(anchor_step), "per_step": [],
        "mode": "restore_a",
    }
    n_steps = int(switch_step) - int(anchor_step)
    for i in range(n_steps):
        act_i = int(anchor_step) + i
        if act_i >= len(prefix_acts):
            drift["truncated_at"] = act_i
            break
        env.take_action(prefix_acts[act_i])
        env.get_obs()          # keeps the zero-delay render-sync camera layer fed
        d = _rec(act_i + 1)
        if d is not None:
            drift["per_step"].append(d)
        if dump_dir and dump_frame and (i == 0 or i == n_steps - 1):
            dump_frame(env, os.path.join(dump_dir, f"{tag}rewarm{i + 1}.png"))

    per = drift["per_step"]
    if per:
        drift["summary"] = {
            "steps": len(per),
            "final_pos_err_max_m": per[-1]["pos_err_max_m"],
            "final_pos_err_mean_m": per[-1]["pos_err_mean_m"],
            "max_pos_err_max_m": max(p["pos_err_max_m"] for p in per),
            "final_worst": per[-1].get("worst"),
            "final_worst_err_m": per[-1].get("worst_err_m"),
            "final_vel_err_max": per[-1]["vel_err_max"],
        }
        # the object that left the recorded track the most, over the window
        finals = np.asarray([p["pos_err_m"] for p in per if p["n"]], dtype=np.float64)
        if finals.size:
            j = int(np.nanargmax(finals.max(axis=0)))
            drift["summary"]["worst_object"] = names[j] if j < len(names) else str(j)
            drift["summary"]["worst_object_err_m"] = float(np.nanmax(finals[:, j]))
    return drift


def write_drift(drift, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(drift, f, indent=1, sort_keys=True)
    return path

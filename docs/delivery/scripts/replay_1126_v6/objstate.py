"""Object-state snapshot / restore for takeover (no replay, no re-instantiation).

Motivation
----------
`env.reset(seed=[layout])` re-instantiates the scene (mass/density/material
randomisation, `make_kong`'s `np.random.choice(4)`, garment `rotate_rand`), then
lets the objects settle for ~40 physics steps.  A takeover that replays the
logged actions therefore starts from *different object poses* than the rollout
it is replaying, even though the robot joints match to ~6e-3 rad.

This module records **every object's full physics state** per step during a
rollout and lets a takeover process teleport the freshly built scene to exactly
that state, so the first rendered frame of the suffix is pixel-identical to the
rollout frame at the switch step.  The prefix is then *not* replayed.

Recorded state (per step)
-------------------------
rigid / dynamic (`scene_manager._rigid_and_dynamic_objects[env]`)
    world position (3), world quaternion (4, scalar-first ``wxyz`` -- the same
    convention Isaac's ``get_world_pose``/``set_world_pose`` use, so no
    conversion is needed on restore), linear velocity (3), angular velocity (3).
    Kinematic `DynamicObject`s have no velocity -> zeros.
articulation (`scene_manager._articulation_objects[env]`)
    joint positions / velocities (NaN-padded to the widest joint count) and the
    root world pose.
garment (`scene_manager._garment_objects[env]`)
    root world pose + the per-particle points array of the cloth mesh
    (`SingleClothPrim._get_points_pose()`).  On the CPU physics backend used by
    this project that is the local (cloth-centre frame) content of the USD
    ``points`` attribute, which is also what `GarmentObject.reset()` writes.
fluid (`scene_manager._fluid_objects[env]`)
    particle positions (large -> optionally only every `particle_every` steps).
robot (`env.robot_manager`, target arms)
    arm joint positions/velocities + gripper joint positions/velocities, so the
    takeover robot can be teleported without replaying the prefix.
tables are static fixtures and are not recorded (they do not move across resets).

Object identity
---------------
The per-process `_object_id_counters` counter in `LayoutManager` makes the last
component of `inst_name` (``<cat>_<model_idx>_<counter>``) differ between
processes, so it must NOT be used as a key.  Objects are keyed by
``"<type>/<category>/<model>#<occurrence>"`` built from the spawn order of the
layout config, which is deterministic for a given (task, selector, layout).
The raw `inst_name` is kept alongside for debugging only.

npz layout (``objstate.npz``, next to ``traj.npz``)
--------------------------------------------------
``step_idx``            int32 (K,)      sampled steps (step k = after k env steps)
``rigid_names``         json list[str]  stable keys; order matches the arrays
``rigid_inst_names``    json list[str]  raw inst names (debug only)
``rigid_pos``           f32 (K, n, 3)
``rigid_quat``          f32 (K, n, 4)   scalar-first wxyz
``rigid_linvel``        f32 (K, n, 3)
``rigid_angvel``        f32 (K, n, 3)
``art_names``           json list[str]
``art_joint_pos|vel``   f32 (K, m, max_dof)  NaN padded
``art_root``            f32 (K, m, 7)        pos(3) + quat(4)
``garment_names``       json list[str]
``garment_<i>_points``  f32 (K, P, 3)
``garment_root``        f32 (K, n, 7)
``fluid_names``         json list[str]
``fluid_<i>_particles`` f32 (Kp, P, 3)
``fluid_step_idx``      int32 (Kp,)
``robot_names``         json list[str]
``robot_arm_pos|vel``   f32 (K, r, max_arm)   NaN padded
``robot_grip_pos|vel``  f32 (K, r, max_grip)  NaN padded
``meta``                json str (task/selector/layout/quat convention/...)

The module needs only numpy at import time: the isaac/pxr imports happen
lazily inside the restore helpers so analysis scripts can load the npz without
Kit (useful for offline gates).
"""

from __future__ import annotations

import json
import os
import re
import time
from contextlib import contextmanager

import numpy as np

QUAT_CONVENTION = "wxyz"

# `type(obj).__name__` -> canonical short name
_TYPE_BY_CLASS = {
    "RigidObject": "rigid",
    "DynamicObject": "dynamic",
    "ArticulationObject": "articulation",
    "GarmentObject": "garment",
    "GeometryObject": "geometry",
    "FluidObject": "fluid",
    "Table": "table",
}
_TYPE_ORDER = ("rigid", "dynamic", "articulation", "garment", "geometry", "fluid")
# types whose world pose is recorded in the `rigid_*` arrays
_POSED_TYPES = ("rigid", "dynamic")

# ---------------------------------------------------------------------------
# garment name matching (RD_TKO_GARMENT_MATCH) -- see the note in
# `garment_match_mode()` for *why* a garment name is not process-stable.
# ---------------------------------------------------------------------------
_GARMENT_MATCH_ENV = "RD_TKO_GARMENT_MATCH"
_GARMENT_MATCH_MODES = ("strict", "order", "strip")


def garment_match_mode() -> str:
    """How to resolve a recorded garment name against the live scene.

    ``strict`` (default) -- require the names to be equal, i.e. exactly the
    behaviour every production archive has always had.  ``order`` -- fall back
    to the j-th live garment when the counts agree, the rule the *fluid* branch
    has always used (it never compares names, which is why pour restores).
    ``strip`` -- compare names after dropping the trailing per-process counter.

    Why the counter exists: `LayoutManager._generate_object_paths()` builds
    every prim leaf as ``<cat>_<model_idx>_<obj_id>`` where ``obj_id`` comes
    from `_get_next_object_id()`, a **process-global monotonic counter** that
    starts at the number of prim paths already valid in the stage.  So the
    leaf -- and therefore the recorder key built by `_descriptor()`, because
    `GarmentObject` has no `model_name` and the descriptor falls back to the
    prim leaf -- carries *how many objects this process had already spawned*:
    ``garment/Top_Long/Top_Long_4_32#0`` in the farm process that recorded the
    archive (32 objects), ``garment/Top_Long/Top_Long_4_4#0`` for the same
    garment in a fresh takeover process.  `RigidObject`/`DynamicObject` decode
    the leaf back to `model_name` (`decode_inst_name`), so their keys are
    stable; garments and fluids do not, which is why only the garment branch's
    name check can fail on a legitimate archive.
    """
    m = str(os.environ.get(_GARMENT_MATCH_ENV, "") or "").strip().lower()
    if m in ("", "strict", "name", "exact"):
        return "strict"
    if m in ("order", "index", "positional"):
        return "order"
    if m in ("strip", "counter", "nocounter"):
        return "strip"
    print(f"[objstate] WARN unknown {_GARMENT_MATCH_ENV}={m!r}; using strict", flush=True)
    return "strict"


def _strip_instance_counter(key: str) -> str:
    """``garment/Top_Long/Top_Long_4_32#0`` -> ``garment/Top_Long/Top_Long_4#0``."""
    head, sep, occ = str(key).partition("#")
    parts = head.split("/")
    if parts:
        m = re.match(r"^(.*)_\d+$", parts[-1])
        if m and m.group(1):
            parts[-1] = m.group(1)
    return "/".join(parts) + (sep + occ if sep else "")


def _match_garment_by_mode(gmode, entries, names, j, key):
    """Resolve ``key`` to a live garment when the recorded name is not present.

    Only called when ``gmode != "strict"``, so the default restore path never
    reaches this code.  Returns ``(obj, how)`` or ``(None, reason)``.
    """
    if gmode == "order":
        # same rule the fluid branch has always used: match by position, and
        # only when the two sides have the same number of garments (otherwise
        # "the j-th one" is not the same object).
        if len(entries) != len(names):
            return None, "order(count_mismatch)"
        return entries[j][2], "order"
    norm = _strip_instance_counter(key)
    cands = [(kk, o) for kk, _i, o in entries if _strip_instance_counter(kk) == norm]
    if len(cands) == 1:
        return cands[0][1], "strip"
    if len(cands) > 1:                      # ambiguous after stripping
        if j < len(entries) and _strip_instance_counter(entries[j][0]) == norm:
            return entries[j][2], "strip+order"
        return None, "strip(ambiguous)"
    return None, "strip(nomatch)"


def _archive_garment_index(gidx, key, j, n_live, gmode):
    """Archive row for live garment ``key``; ``None`` keeps the old fallback."""
    if key in gidx:
        return gidx[key]
    if gmode != "strict" and gmode == "order" and len(gidx) == int(n_live) and j < len(gidx):
        return j
    if gmode == "strip":
        norm = _strip_instance_counter(key)
        cands = [i for kk, i in gidx.items() if _strip_instance_counter(kk) == norm]
        if len(cands) == 1:
            return cands[0]
    return None


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _np(x, dtype=np.float32):
    """Tensor / list / array -> contiguous numpy array."""
    try:
        import torch
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
    except Exception:
        pass
    return np.ascontiguousarray(np.asarray(x, dtype=dtype))


def _type_of(obj) -> str:
    return _TYPE_BY_CLASS.get(type(obj).__name__, type(obj).__name__.lower())


def _path_of(obj) -> str:
    for attr in ("_prim_path", "usd_prim_path", "prim_path"):
        p = getattr(obj, attr, None)
        if isinstance(p, str) and p:
            return p
    return ""


def _descriptor(obj, typ: str) -> str:
    """``<type>/<category>/<model>`` -- stable across processes for a layout."""
    cat = getattr(obj, "category_name", None) or getattr(obj, "category", None) or ""
    model = getattr(obj, "model_name", None) or ""
    if not cat or not model:
        parts = _path_of(obj).strip("/").split("/")
        if not cat and len(parts) >= 2:
            cat = parts[-2]
        if not model and parts:
            model = parts[-1]
    return f"{typ}/{cat or '?'}/{model or '?'}"


def _iter_scene_objects(scene_manager, env_idx: int):
    """Yield (canonical type, obj) in deterministic (spawn) order."""
    for obj in scene_manager._rigid_and_dynamic_objects[env_idx].values():
        typ = _type_of(obj)
        yield (typ if typ in _POSED_TYPES else "rigid"), obj
    for typ, store in (("articulation", scene_manager._articulation_objects),
                       ("garment", scene_manager._garment_objects),
                       ("geometry", scene_manager._geometry_objects),
                       ("fluid", scene_manager._fluid_objects)):
        for obj in store[env_idx].values():
            yield typ, obj


def build_index(scene_manager, env_idx: int = 0, types=_TYPE_ORDER):
    """Return ``{type: [(key, inst_name, obj), ...]}`` for the live scene.

    ``key`` is the stable, process-independent identifier; ``inst_name`` is the
    raw prim leaf name (differs between processes, debug only).
    """
    index = {t: [] for t in _TYPE_ORDER}
    seen = {}
    for typ, obj in _iter_scene_objects(scene_manager, env_idx):
        if typ not in types:
            continue
        desc = _descriptor(obj, typ)
        occ = seen.get(desc, 0)
        seen[desc] = occ + 1
        key = f"{desc}#{occ}"
        inst = getattr(obj, "instance_name", None) or _path_of(obj).strip("/").split("/")[-1]
        index[typ].append((key, inst, obj))
    return index


def _padded(values, width: int) -> np.ndarray:
    out = np.full((max(len(values), 1), max(int(width), 1)), np.nan, dtype=np.float32)
    for i, v in enumerate(values):
        v = _np(v).reshape(-1)
        out[i, : min(len(v), width)] = v[:width]
    return out


def _unwrap3(res):
    """Fluid getters return ``(positions, None, None)``; accept a bare array too."""
    return res[0] if isinstance(res, (tuple, list)) else res


# ---------------------------------------------------------------------------
# recorder
# ---------------------------------------------------------------------------
class ObjStateRecorder:
    """Per-step object-state recorder (a handful of tensor reads per step)."""

    def __init__(
        self,
        scene_manager,
        env_idx: int = 0,
        robot_manager=None,
        robots=None,
        capture_robot: bool = True,
        particle_every: int = 1,
        types=_TYPE_ORDER,
        verbose: bool = True,
        env=None,
    ):
        self.scene_manager = scene_manager
        self.env_idx = int(env_idx)
        self.env = env
        self.robot_manager = robot_manager
        # every `robot_type == "arm"` robot (target arms *and* support arms: the
        # make_kong support franka is scripted, so its state must be restored too)
        self.robots = list(robots) if robots else []
        self.capture_robot = bool(capture_robot) and robot_manager is not None and bool(self.robots)
        self.particle_every = max(1, int(particle_every))
        self.types = tuple(types)
        self.verbose = verbose
        self.index = build_index(scene_manager, self.env_idx, self.types)
        # posed objects (rigid first, then kinematic dynamic) share one array pair
        self.posed = list(self.index["rigid"]) + list(self.index["dynamic"])
        self.posed_names = [k for k, _i, _o in self.posed]
        self.posed_inst = [i for _k, i, _o in self.posed]
        self.art = list(self.index["articulation"])
        self.garment = list(self.index["garment"])
        self.fluid = list(self.index["fluid"])
        self.max_dof = max([self._art_dof(o) for _k, _i, o in self.art], default=0)
        self.robot_names, self.max_arm, self.max_grip = [], 0, 0
        for robot in self.robots:
            self.robot_names.append(self._robot_key(robot))
        self._buf = {}
        self.timing = {}
        self.steps = []
        self._fluid_steps = []
        self.meta = {}

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _art_dof(obj) -> int:
        try:
            return int(obj.num_dof)
        except Exception:
            try:
                return int(_np(obj.get_current_joint_positions()).reshape(-1).shape[0])
            except Exception:
                return 0

    def _robot_key(self, robot) -> str:
        try:
            return self.robot_manager.process_name(robot.arm_name)
        except Exception:
            return getattr(robot, "arm_name", "arm")

    def _push(self, name, value):
        self._buf.setdefault(name, []).append(value)

    def _cloth_points(self, obj):
        """Read the cloth particle positions (local/cloth-centre frame).

        `cloth_reader` can be pinned via env ``RD_OBJSTATE_CLOTH_READER``:
        ``auto`` (default) uses the USD points attribute directly -- for the CPU
        physics backend that is the live simulation state and it is much cheaper
        than going through the tensor-view helper.
        """
        mode = getattr(self, "cloth_reader", None)
        if mode is None:
            mode = os.environ.get("RD_OBJSTATE_CLOTH_READER", "auto").strip().lower()
        if mode in ("auto", "usd", "attr"):
            attr = obj._prim.GetAttribute("points")
            if attr:
                return np.asarray(attr.Get(), dtype=np.float32)
        return _np(obj._get_points_pose())

    def _tick(self, name, t0):
        self.timing[name] = self.timing.get(name, 0.0) + (time.perf_counter() - t0)

    def timing_summary(self) -> dict:
        n = max(len(self.steps), 1)
        return {k: round(v / n * 1000.0, 3) for k, v in self.timing.items()}

    def _capture_task_state(self):
        env = self.env
        if env is None:
            return
        if hasattr(env, "support_arm_action"):
            e = self.env_idx
            self._push("task_support_qlen", np.int32(len(env.support_arm_action[e])))
            self._push("task_support_qtimes", np.int32(int(getattr(env, "query_support_times", [0])[e])))
            self._push("task_support_checked", np.int32(bool(getattr(env, "support_checked", [False])[e])))

    # -- capture ----------------------------------------------------------
    def capture(self, step: int):
        """Read the whole scene state and append it to the buffers."""
        self.steps.append(int(step))
        _tp = time.perf_counter
        _t_all = _tp()

        # --- rigid + kinematic dynamic --------------------------------
        pos, quat, lin, ang = [], [], [], []
        for _k, _i, obj in self.posed:
            typ = _type_of(obj)
            if typ == "rigid":
                st = obj.get_current_dynamic_state()
                p = st.position if st.position is not None else np.zeros(3)
                q = st.orientation if st.orientation is not None else np.array([1.0, 0.0, 0.0, 0.0])
                lv = st.linear_velocity if st.linear_velocity is not None else np.zeros(3)
                av = st.angular_velocity if st.angular_velocity is not None else np.zeros(3)
            else:  # kinematic xform -> pose only
                p, q = obj.get_world_pose()
                lv = av = np.zeros(3)
            pos.append(_np(p).reshape(3))
            quat.append(_np(q).reshape(4))
            lin.append(_np(lv).reshape(3))
            ang.append(_np(av).reshape(3))
        self._push("rigid_pos", np.stack(pos) if pos else np.zeros((0, 3), np.float32))
        self._push("rigid_quat", np.stack(quat) if quat else np.zeros((0, 4), np.float32))
        self._push("rigid_linvel", np.stack(lin) if lin else np.zeros((0, 3), np.float32))
        self._push("rigid_angvel", np.stack(ang) if ang else np.zeros((0, 3), np.float32))

        # --- articulations -------------------------------------------
        if self.art:
            art_pos, art_vel, art_root = [], [], []
            for _k, _i, obj in self.art:
                art_pos.append(_np(obj.get_current_joint_positions()).reshape(-1))
                try:
                    art_vel.append(_np(obj.get_joint_velocities()).reshape(-1))
                except Exception:
                    art_vel.append(np.zeros_like(art_pos[-1]))
                try:
                    p, q = obj.get_world_pose()
                    art_root.append(np.concatenate([_np(p).reshape(3), _np(q).reshape(4)]))
                except Exception:
                    art_root.append(np.zeros(7, np.float32))
            self._push("art_joint_pos", _padded(art_pos, self.max_dof))
            self._push("art_joint_vel", _padded(art_vel, self.max_dof))
            self._push("art_root", np.stack(art_root))

        # --- garments ------------------------------------------------
        _t0 = _tp()
        if self.garment:
            roots = []
            for gi, (_k, _i, obj) in enumerate(self.garment):
                try:
                    pts = _np(self._cloth_points(obj)).reshape(-1, 3)
                except Exception:
                    pts = np.zeros((0, 3), np.float32)
                self._push(f"garment_{gi}_points", pts)
                try:
                    p, q = obj.get_world_pose()
                    roots.append(np.concatenate([_np(p).reshape(3), _np(q).reshape(4)]))
                except Exception:
                    roots.append(np.zeros(7, np.float32))
            self._push("garment_root", np.stack(roots))
        self._tick("garment", _t0)

        # --- fluids ---------------------------------------------------
        if self.fluid and (int(step) % self.particle_every == 0):
            self._fluid_steps.append(int(step))
            for fi, (_k, _i, obj) in enumerate(self.fluid):
                try:
                    pts = _np(_unwrap3(obj.get_particle_positions())).reshape(-1, 3)
                except Exception:
                    pts = np.zeros((0, 3), np.float32)
                self._push(f"fluid_{fi}_particles", pts)

        # --- robot (target arms + scripted support arms) -----------------
        _t0 = _tp()
        if self.capture_robot:
            arm_p, arm_v, grip_p, grip_v = [], [], [], []
            for robot in self.robots:
                key = self.robot_manager.robot_key[self.robot_manager.robot_list.index(robot)]
                jp = _np(key.data.joint_pos[0]).reshape(-1)
                jv = _np(key.data.joint_vel[0]).reshape(-1)
                ai = list(getattr(robot, "arm_joint_indices", []) or [])
                gi = list(getattr(robot, "gripper_joint_indices", []) or [])
                arm_p.append(jp[ai] if ai else np.zeros(0))
                arm_v.append(jv[ai] if ai else np.zeros(0))
                grip_p.append(jp[gi] if gi else np.zeros(0))
                grip_v.append(jv[gi] if gi else np.zeros(0))
            self.max_arm = max(self.max_arm, max((len(a) for a in arm_p), default=0))
            self.max_grip = max(self.max_grip, max((len(a) for a in grip_p), default=0))
            self._push("robot_arm_pos", _padded(arm_p, self.max_arm))
            self._push("robot_arm_vel", _padded(arm_v, self.max_arm))
            self._push("robot_grip_pos", _padded(grip_p, self.max_grip))
            self._push("robot_grip_vel", _padded(grip_v, self.max_grip))

        # --- task-side step counters (scripted support-arm trajectory) ----
        # make_kong / play_tic_tac_toe / imitate_sorting_sequence queue the
        # opponent's scripted motion in `support_arm_action` and drain 10 entries
        # per take_action; skipping the prefix replay would restart it at step 0.
        self._capture_task_state()
        self._tick("robot+task", _t0)
        self._tick("total", _t_all)

    # -- save -------------------------------------------------------------
    def save(self, path: str, meta: dict | None = None) -> int:
        """Write ``objstate.npz``; returns the file size in bytes."""
        if not self.steps:
            raise RuntimeError("objstate: nothing captured")
        out = {
            "step_idx": np.asarray(self.steps, dtype=np.int32),
            "meta": json.dumps({
                "quat_convention": QUAT_CONVENTION,
                "n_steps": len(self.steps),
                "particle_every": self.particle_every,
                **(self.meta or {}),
                **(meta or {}),
            }),
            "rigid_names": json.dumps(self.posed_names),
            "rigid_inst_names": json.dumps(self.posed_inst),
            "art_names": json.dumps([k for k, _i, _o in self.art]),
            "art_inst_names": json.dumps([i for _k, i, _o in self.art]),
            "art_max_dof": np.int32(self.max_dof),
            "garment_names": json.dumps([k for k, _i, _o in self.garment]),
            "fluid_names": json.dumps([k for k, _i, _o in self.fluid]),
            "robot_names": json.dumps(self.robot_names),
            "robot_arm_width": np.int32(self.max_arm),
            "robot_grip_width": np.int32(self.max_grip),
        }
        if self._fluid_steps:
            out["fluid_step_idx"] = np.asarray(self._fluid_steps, dtype=np.int32)
        for field in ("task_support_qlen", "task_support_qtimes", "task_support_checked"):
            vals = self._buf.get(field)
            if vals:
                out[field] = np.asarray(vals, dtype=np.int32)
        # fluid particles may be NaN-padded too (different counts per object is rare,
        # but a fluid object can legitimately report 0 particles when disabled)
        for field in ("rigid_pos", "rigid_quat", "rigid_linvel", "rigid_angvel",
                      "art_joint_pos", "art_joint_vel", "art_root", "garment_root",
                      "robot_arm_pos", "robot_arm_vel", "robot_grip_pos", "robot_grip_vel"):
            vals = self._buf.get(field)
            if vals:
                out[field] = np.asarray(vals, dtype=np.float32)
        for gi in range(len(self.garment)):
            vals = self._buf.get(f"garment_{gi}_points")
            if vals:
                out[f"garment_{gi}_points"] = np.asarray(vals, dtype=np.float32)
        for fi in range(len(self.fluid)):
            vals = self._buf.get(f"fluid_{fi}_particles")
            if vals:
                out[f"fluid_{fi}_particles"] = np.asarray(vals, dtype=np.float32)

        try:  # resolved lighting/background of the scene this episode ran in
            out["appearance"] = json.dumps(capture_appearance(self.scene_manager, self.env_idx))
        except Exception as exc:  # noqa: BLE001
            print(f"[objstate] WARN appearance capture failed: {type(exc).__name__}: {exc}", flush=True)
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)
        np.savez_compressed(path, **out)
        size = os.path.getsize(path)
        if self.verbose:
            print(f"[objstate] wrote {path} ({size / 1e6:.2f} MB, {len(self.steps)} steps)", flush=True)
        return size


# ---------------------------------------------------------------------------
# appearance (lights + background) -- NOT object state, but it dominates the
# cross-process pixel difference once the object state is exact: light
# position/orientation/colour/intensity are randomised *per env.reset()*, so a
# batch process (many resets in one process) drifts from the single-episode
# recording process by up to ~20 grey levels (measured: ncc 0.98, hist 0.48,
# while the object state was exact).  Recording and re-applying the resolved
# light attributes removes that residual.
# ---------------------------------------------------------------------------
# Attributes are discovered from the prim instead of hard-coded: Isaac Sim 5.x
# uses the UsdLux 2.x schema (`inputs:intensity`, `inputs:texture:file`, ...)
# while older builds use the legacy names, and a fixed list would silently
# capture nothing on one of them.
_APPEARANCE_LIGHT_ATTRS = (
    "intensity", "exposure", "color", "enableColorTemperature", "colorTemperature",
    "texture:file", "width", "height", "angle", "radius", "length", "diffuse", "specular",
)
_APPEARANCE_SKIP_ATTRS = ("visibility", "purpose", "primvars:displayColor", "xformOp:transform")


def _attr_to_json(attr):
    try:
        v = attr.Get()
    except Exception:  # noqa: BLE001
        return None
    if v is None:
        return None
    if isinstance(v, (bool, int, float, str)):
        return v
    try:
        return [float(x) for x in v]
    except Exception:  # noqa: BLE001
        return str(v)


def _json_to_attr(attr, val):
    from pxr import Gf, Sdf

    tn = attr.GetTypeName()
    tnames = Sdf.ValueTypeNames
    if tn in (tnames.Float, tnames.Double, tnames.Half):
        return float(val)
    if tn in (tnames.Bool,):
        return bool(val)
    if tn in (tnames.Int, tnames.Int64, tnames.UInt):
        return int(val)
    if tn in (tnames.Color3f, tnames.Float3, tnames.Normal3f, tnames.Vector3f, tnames.Point3f):
        return Gf.Vec3f(*[float(x) for x in val])
    if tn == tnames.Asset:
        return Sdf.AssetPath(str(val))
    if tn in (tnames.String, tnames.Token):
        return str(val)
    return val


def _light_attr(prim, name):
    """Look an attribute up under both the legacy and the UsdLux-2.x (`inputs:`) name."""
    if prim is None:
        return None
    for candidate in (name, f"inputs:{name}"):
        try:
            attr = prim.GetAttribute(candidate)
        except Exception:  # noqa: BLE001
            attr = None
        if attr:
            return attr
    return None


def _resolve_prim(prim, prim_path=None):
    """Return a valid USD prim: the wrapper's prim if valid, else the stage prim by path."""
    try:
        if prim is not None and prim.GetPrim().IsValid():
            return prim
    except Exception:  # noqa: BLE001
        pass
    try:
        from isaacsim.core.utils.stage import get_current_stage
        p = get_current_stage().GetPrimAtPath(prim_path) if prim_path else None
        if p is not None and p.IsValid():
            return p
    except Exception:  # noqa: BLE001
        pass
    return None


def _capture_light_prim(prim, rec: dict, xform=None, prim_path=None):
    prim = _resolve_prim(prim, prim_path or rec.get("prim_path"))
    if prim is not None:
        names = []
        try:
            names = [a.GetName() for a in prim.GetAttributes()]
        except Exception:  # noqa: BLE001
            names = []
        for name in names:
            if name in _APPEARANCE_SKIP_ATTRS:
                continue
            try:
                attr = prim.GetAttribute(name)
            except Exception:  # noqa: BLE001
                attr = None
            if attr:
                val = _attr_to_json(attr)
                if val is not None:
                    rec[name] = val
        for name in _APPEARANCE_LIGHT_ATTRS:  # belt and braces for legacy names
            if name in rec:
                continue
            attr = _light_attr(prim, name)
            if attr:
                val = _attr_to_json(attr)
                if val is not None:
                    rec[name] = val
    if xform is not None:
        try:
            p, q = xform.get_local_pose()
            rec["local_pose"] = [float(x) for x in _np(p).reshape(-1)[:3]] + \
                                [float(x) for x in _np(q).reshape(-1)[:4]]
        except Exception:  # noqa: BLE001
            pass
    return rec


def capture_appearance(scene_manager, env_idx: int = 0) -> dict:
    """Resolve the randomised lighting/background of the current scene."""
    out = {"lights": [], "background": None, "rooms": []}
    try:
        lights = scene_manager._lights[env_idx]
    except Exception:  # noqa: BLE001
        lights = []
    for light in lights:
        rec = {"prim_path": getattr(light, "prim_path", None),
               "light_type": getattr(light, "light_type", None)}
        _capture_light_prim(getattr(light, "light_prim", None), rec,
                            getattr(light, "xform_prim", None),
                            prim_path=rec.get("prim_path"))
        out["lights"].append(rec)
    bg = getattr(scene_manager, "_background", None)
    if bg is not None:
        rec = {"prim_path": getattr(bg, "prim_path", None), "kind": "background"}
        _capture_light_prim(getattr(bg, "light_prim", None), rec,
                            prim_path=rec.get("prim_path"))
        out["background"] = rec
    try:
        rooms = scene_manager._rooms[env_idx]
        if rooms is None:
            rooms = []
        elif not isinstance(rooms, (list, tuple)):
            rooms = [rooms]
        for room in rooms:
            out["rooms"].append({
                "prim_path": getattr(room, "prim_path", None) or getattr(room, "_prim_path", None),
                "usd_path": getattr(room, "usd_path", None)})
    except Exception:  # noqa: BLE001
        pass
    return out


def _apply_light_prim(prim, rec: dict, verbose: bool = False, tag: str = "") -> int:
    prim = _resolve_prim(prim, rec.get("prim_path") or tag)
    n = 0
    if prim is None:
        if verbose:
            print(f"[objstate] WARN appearance: prim not found for {tag}", flush=True)
        return n
    for name, val in rec.items():
        if name in ("prim_path", "light_type", "kind", "local_pose"):
            continue
        try:
            attr = prim.GetAttribute(name)
            if not attr:
                attr = _light_attr(prim, name)
            if not attr:
                continue
            attr.Set(_json_to_attr(attr, val))
            n += 1
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"[objstate] WARN light attr {tag}.{name} failed: {type(exc).__name__}: {exc}",
                      flush=True)
    return n


def restore_appearance(scene_manager, data: dict, env_idx: int = 0, verbose: bool = True) -> dict:
    """Re-apply the recorded lighting/background (no physics involved)."""
    app = data.get("appearance")
    if not app:
        return {"status": "not-recorded"}
    report = {"lights": [], "background": "skipped", "room_mismatch": []}
    try:
        lights = list(scene_manager._lights[env_idx])
    except Exception:  # noqa: BLE001
        lights = []
    by_path = {getattr(l, "prim_path", None): l for l in lights}
    for i, rec in enumerate(app.get("lights", [])):
        light = by_path.get(rec.get("prim_path"))
        if light is None and i < len(lights):
            light = lights[i]
        if light is None:
            report["lights"].append(f"missing(#{i} {rec.get('prim_path')})")
            continue
        n = _apply_light_prim(getattr(light, "light_prim", None), rec, verbose,
                              tag=str(rec.get("prim_path")))
        pose = rec.get("local_pose")
        if pose and len(pose) == 7:
            try:
                light.xform_prim.set_local_pose(translation=pose[:3], orientation=pose[3:7])
                n += 1
            except Exception:  # noqa: BLE001
                pass
        report["lights"].append(n)
    bg_rec = app.get("background")
    if bg_rec:
        bg = getattr(scene_manager, "_background", None)
        if bg is not None:
            n = _apply_light_prim(getattr(bg, "light_prim", None), bg_rec, verbose, tag="background")
            report["background"] = n
        else:
            report["background"] = "no-background-object"
    try:
        _rooms_now = scene_manager._rooms[env_idx]
        if _rooms_now is None:
            _rooms_now = []
        elif not isinstance(_rooms_now, (list, tuple)):
            _rooms_now = [_rooms_now]
        rooms_now = [{"prim_path": getattr(r, "prim_path", None) or getattr(r, "_prim_path", None),
                      "usd_path": getattr(r, "usd_path", None)} for r in _rooms_now]
    except Exception:  # noqa: BLE001
        rooms_now = []
    rec_rooms = app.get("rooms") or []
    if rec_rooms and rooms_now and [r.get("prim_path") for r in rec_rooms] != \
            [r.get("prim_path") for r in rooms_now]:
        report["room_mismatch"] = {"recorded": rec_rooms, "now": rooms_now}
    if verbose:
        print(f"[objstate] appearance: lights={report['lights']} background={report['background']} "
              f"rooms={'MISMATCH' if report['room_mismatch'] else 'ok'}", flush=True)
    return report


# ---------------------------------------------------------------------------
# loading / lookup helpers (numpy only)
# ---------------------------------------------------------------------------
def load_objstate(path: str) -> dict:
    """Load an objstate.npz into a plain dict with decoded names + meta."""
    z = np.load(path, allow_pickle=False)
    data = {k: z[k] for k in z.files}
    for k in ("rigid_names", "rigid_inst_names", "art_names", "art_inst_names",
              "garment_names", "fluid_names", "robot_names"):
        if k in data:
            data[k] = json.loads(str(data[k]))
    if "meta" in data:
        data["meta"] = json.loads(str(data["meta"]))
    if "appearance" in data:
        data["appearance"] = json.loads(str(data["appearance"]))
    return data


def step_index(data: dict, step: int) -> int:
    """Row of ``step_idx`` holding exactly `step`."""
    steps = np.asarray(data["step_idx"])
    hit = np.flatnonzero(steps == int(step))
    if hit.size:
        return int(hit[0])
    raise KeyError(
        f"objstate: step {step} not recorded; available {int(steps[0])}..{int(steps[-1])} "
        f"({len(steps)} rows)"
    )


def particle_step_index(data: dict, step: int) -> int:
    steps = np.asarray(data["fluid_step_idx"])
    hit = np.flatnonzero(steps == int(step))
    if hit.size:
        return int(hit[0])
    prev = np.flatnonzero(steps <= int(step))
    return int(prev[-1]) if prev.size else 0


# ---------------------------------------------------------------------------
# restore
# ---------------------------------------------------------------------------
def restore_objstate(
    scene_manager,
    data: dict,
    k: int,
    env_idx: int = 0,
    robot_manager=None,
    robots=None,
    restore_robot: bool = True,
    verbose: bool = True,
    strict: bool = False,
    sync_usd: bool = True,
    skip_types=(),
) -> dict:
    """Teleport the live scene to the recorded state of row ``k``.

    ``strict=True`` raises if any recorded object/robot could not be restored.
    Production takeovers must use it: a silently half-restored scene (e.g. the
    cloth restored but the arms not) produces a suffix that looks plausible and
    is wrong -- exactly the failure mode this module exists to remove.

    Poses are written before velocities (so a moving body keeps its velocity),
    then articulations, cloth particles and finally the robots' joints + joint
    targets (so the position controller holds the restored pose during the
    settling steps instead of yanking back to the init pose).

    Returns a report dict with the per-type teleport errors measured right after
    the writes (these are *setter* errors, not physics drift).
    """
    import torch

    sm = scene_manager
    index = build_index(sm, env_idx)
    skip = {str(t).strip().lower() for t in skip_types if str(t).strip()}
    report = {"row": int(k), "step": int(np.asarray(data["step_idx"])[k]), "types": {},
              "skipped_types": sorted(skip)}
    missing = []
    # USD (render-side) pose writes: the PhysX tensor-view teleport above does
    # not reach the prims Hydra renders while the simulation is not stepping.
    usd_render = {"ok": 0, "other": {}}
    # every prim teleported by *this* call, for invalidate_render_history()
    reset_teleported_prims()

    def _mirror(pos, quat, obj):
        if not sync_usd:
            return
        res = write_render_pose(obj, pos, quat, verbose=verbose)
        if res == "ok":
            usd_render["ok"] += 1
            _p = _path_of(obj)
            if _p:
                _TELEPORTED_PRIMS.append(_p)
        else:
            usd_render["other"][res] = usd_render["other"].get(res, 0) + 1

    def _v(a):
        return _np(a).reshape(-1)

    # ---- rigid / dynamic -------------------------------------------------
    names = list(data.get("rigid_names", []))
    if names and "rigid_pos" in data:
        pos_all = data["rigid_pos"][k]
        quat_all = data["rigid_quat"][k]
        lin_all = data.get("rigid_linvel", np.zeros_like(pos_all))[k]
        ang_all = data.get("rigid_angvel", np.zeros_like(pos_all))[k]
        lookup = {key: obj for key, _i, obj in list(index["rigid"]) + list(index["dynamic"])}
        errs, n_done = [], 0
        for j, key in enumerate(names):
            obj = lookup.get(key)
            if obj is None:
                missing.append(key)
                continue
            p, q = pos_all[j], quat_all[j]
            try:
                obj.set_world_pose(position=p, orientation=q)
                if _type_of(obj) == "rigid":
                    obj.set_linear_velocity(torch.tensor(_v(lin_all[j]), dtype=torch.float32))
                    obj.set_angular_velocity(torch.tensor(_v(ang_all[j]), dtype=torch.float32))
                if _type_of(obj) == "rigid":
                    st = obj.get_current_dynamic_state()
                    gp = _np(st.position).reshape(3)
                else:
                    gp = _np(obj.get_world_pose()[0]).reshape(3)
                errs.append(float(np.abs(gp - p).max()))
                n_done += 1
                _mirror(p, q, obj)
            except Exception as exc:  # noqa: BLE001
                missing.append(f"{key}({type(exc).__name__}:{exc})")
        report["types"]["rigid"] = {
            "n": len(names), "restored": n_done,
            "max_pos_err_m": round(max(errs), 6) if errs else None,
            "mean_pos_err_m": round(float(np.mean(errs)), 6) if errs else None,
        }

    # ---- articulations ---------------------------------------------------
    names = list(data.get("art_names", []))
    if names and "art_joint_pos" in data:
        pos_all = data["art_joint_pos"][k]
        vel_all = data.get("art_joint_vel", pos_all)[k]
        root_all = data.get("art_root")
        lookup = {key: obj for key, _i, obj in index["articulation"]}
        errs, n_done = [], 0
        for j, key in enumerate(names):
            obj = lookup.get(key)
            if obj is None:
                missing.append(key)
                continue
            p = _v(pos_all[j])
            v = _v(vel_all[j])
            mask = ~np.isnan(p)
            try:
                if mask.any():
                    obj.set_current_joint_positions(p[mask])
                    try:
                        obj.set_joint_velocities(v[: mask.sum()])
                    except Exception:
                        pass
                if root_all is not None:
                    obj.set_world_pose(position=_np(root_all[k][j][:3]),
                                       orientation=_np(root_all[k][j][3:7]))
                    # (no USD mirror: rigid/dynamic bodies are the broken
                    # path; scene articulations were already correct --
                    # measured put_bottles s1/l41 step 200 with articulations
                    # skipped, arm links match the recorded frame)
                cur = _v(obj.get_current_joint_positions())
                n = min(len(cur), int(mask.sum()))
                errs.append(float(np.abs(cur[:n] - p[mask][:n]).max()) if n else 0.0)
                n_done += 1
            except Exception as exc:  # noqa: BLE001
                missing.append(f"{key}({type(exc).__name__}:{exc})")
        report["types"]["articulation"] = {
            "n": len(names), "restored": n_done,
            "max_joint_err_rad": round(max(errs), 6) if errs else None,
        }

    # ---- garments (cloth particles + root pose) --------------------------
    # NOTE: PhysX warns "Changing particle cloth mesh ... during simulation is not
    # supported", but on this CPU backend the cloth *is* rendered from the USD
    # `points` attribute, so writing it does reproduce the rollout frame
    # (canary: strong-diff 0.09 % vs 2.60 % for replay).  `skip_types` stays
    # available for scenes where the cloth must not be touched.
    names = list(data.get("garment_names", []))
    if names and "garment" not in skip:
        gmode = garment_match_mode()   # strict (default) -> unchanged behaviour
        roots = data.get("garment_root")
        per = {}
        for j, key in enumerate(names):
            if j >= len(index["garment"]):
                missing.append(key)
                continue
            _ik, _ii, obj = index["garment"][j]
            if _ik != key:
                obj = next((o for kk, _i2, o in index["garment"] if kk == key), None)
                if obj is None and gmode != "strict":
                    obj, _how = _match_garment_by_mode(gmode, index["garment"], names, j, key)
                    if obj is not None and verbose:
                        print(f"[objstate] garment name mismatch j={j}: "
                              f"recorded={key!r} live={_ik!r} -> matched by {_how} "
                              f"({_GARMENT_MATCH_ENV}={gmode})", flush=True)
                if obj is None:
                    missing.append(key)
                    continue
            res = {}
            pk = f"garment_{j}_points"
            if pk in data:
                ok, how = _set_cloth_points(obj, data[pk][k])
                res["points"] = f"{how}{'' if ok else ' FAILED'}"
                vk = f"garment_{j}_vel"
                if vk in data:  # additive: only snapshots carry cloth velocities
                    res["vel"] = write_cloth_velocities(obj, data[vk][k])
            if roots is not None:
                try:
                    obj.set_world_pose(position=_np(roots[k][j][:3]),
                                       orientation=_np(roots[k][j][3:7]))
                    # NOTE: do NOT mirror the garment root into USD. The cloth
                    # *points* are written straight into the USD points
                    # attribute (the render source); adding the root xform on
                    # top made the frame worse (measured fold_clothes s0/l0
                    # step 200: ncc 0.9958 -> 0.9890, strong-diff 0.28 % -> 2.53 %).
                    res["root"] = "ok"
                except Exception as exc:  # noqa: BLE001
                    res["root"] = f"failed({type(exc).__name__})"
            per[key] = res
        report["types"]["garment"] = per

    # ---- fluids ----------------------------------------------------------
    names = list(data.get("fluid_names", []))
    if names and "fluid_step_idx" in data:
        fk = particle_step_index(data, report["step"])
        per = {}
        for j, key in enumerate(names):
            if j >= len(index["fluid"]):
                missing.append(key)
                continue
            _ik, _ii, obj = index["fluid"][j]
            pk = f"fluid_{j}_particles"
            if pk not in data:
                continue
            try:
                pts = data[pk][fk]
                if pts.size:
                    obj.set_particle_positions(np.asarray(pts, dtype=np.float32))
                    # TAKEOVER_CAPTURE_SPEC v1: a captured snapshot also carries the
                    # particle velocities (the archive schema never had them). Only
                    # active when the key is present, so every existing archive keeps
                    # exactly the old behaviour.
                    vk = f"fluid_{j}_vel"
                    if vk in data:
                        per[key] = {"positions": "ok",
                                    "velocity": write_fluid_velocities(obj, data[vk][k])}
                    else:
                        per[key] = "ok"
                else:
                    per[key] = "empty"
            except Exception as exc:  # noqa: BLE001
                per[key] = f"failed({type(exc).__name__})"
        report["types"]["fluid"] = per

    # ---- robot -----------------------------------------------------------
    if restore_robot and robot_manager is not None and robots and "robot_arm_pos" in data:
        report["types"]["robot"] = _restore_robot(robot_manager, robots, data, k, env_idx,
                                                   verbose=verbose)

    # ---- appearance (lights / dome light) --------------------------------
    if "appearance" in data:
        try:
            report["types"]["appearance"] = restore_appearance(
                sm, data, env_idx, verbose=verbose)
        except Exception as exc:  # noqa: BLE001
            report["types"]["appearance"] = f"failed({type(exc).__name__}:{exc})"

    report["missing"] = missing
    if sync_usd:
        report["usd_render"] = usd_render
        report["usd_synced"] = sync_sim_to_usd(verbose=verbose)
    # a failed robot write is as fatal as a missing object: the scene would be
    # half-restored and every frame produced from it is silently wrong
    bad_robots = [k for k, v in (report["types"].get("robot") or {}).items()
                  if isinstance(v, str) and v.startswith("failed")]
    bad_objs = []

    def _is_failed(vv):
        if isinstance(vv, str):
            return "FAILED" in vv or vv.startswith("failed")
        if isinstance(vv, dict):
            return any(_is_failed(x) for x in vv.values())
        return False

    for t, v in report["types"].items():
        if t == "robot" or not isinstance(v, dict):
            continue
        bad_objs.extend([f"{t}:{k}" for k, vv in v.items() if _is_failed(vv)])
    report["failed"] = missing + bad_robots + bad_objs
    if report["failed"]:
        _bad = {k: v for k, v in report["types"].items() if k != "robot"}
        print(f"[objstate] FAILED detail missing={missing} types={_bad}", flush=True)
    if strict and report["failed"]:
        raise RuntimeError(
            f"objstate restore incomplete for row {report['row']} (step {report['step']}): "
            f"{report['failed'][:10]}"
        )
    if verbose:
        detail = " ".join(f"{t}={v}" for t, v in report["types"].items())
        print(f"[objstate] restore row {k} (step {report['step']}): {detail}", flush=True)
        if missing:
            print(f"[objstate] WARN {len(missing)} objects not found in live scene: {missing[:8]}", flush=True)
    return report


def _set_cloth_points(obj, pts) -> tuple[bool, str]:
    """Write cloth particle positions back into the sim.

    CPU backend (this project): the cloth state lives in the USD ``points``
    attribute -- that is what `GarmentObject.reset()` writes and what
    `SingleClothPrim._get_points_pose()` reads.  GPU backend: go through the
    cloth tensor view using world positions.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    if pts.size == 0:
        return False, "empty"
    if str(getattr(obj, "_device", "cpu")) == "cpu":
        try:
            from pxr import Vt
            attr = obj._prim.GetAttribute("points")
            if not attr:
                return False, "no-points-attr"
            attr.Set(Vt.Vec3fArray.FromNumpy(pts))
            return True, "usd-points"
        except Exception as exc:  # noqa: BLE001
            return False, f"usd-points-err({type(exc).__name__})"
    try:
        import torch
        view = getattr(obj, "_cloth_prim_view", None)
        if view is None:
            return False, "no-cloth-view"
        t = torch.tensor(pts, dtype=torch.float32, device=getattr(obj, "_device")).unsqueeze(0)
        view.set_world_positions(t)
        return True, "cloth-view"
    except Exception as exc:  # noqa: BLE001
        return False, f"cloth-view-err({type(exc).__name__})"


def _restore_robot(robot_manager, robots, data: dict, k: int, env_idx: int = 0,
                   verbose: bool = True) -> dict:
    """Teleport every recorded arm's joints and pin its position targets.

    Covers the target arms *and* scripted support arms (make_kong's franka), so
    the whole scene matches the rollout, not just the arms the policy owns.
    """
    import torch

    rm = robot_manager
    pos = data["robot_arm_pos"][k]
    vel = data.get("robot_arm_vel", np.zeros_like(data["robot_arm_pos"]))[k]
    gpos_k = data.get("robot_grip_pos")
    gvel_k = data.get("robot_grip_vel")
    gpos = gpos_k[k] if gpos_k is not None else None
    gvel = gvel_k[k] if gvel_k is not None else None
    names = list(data.get("robot_names", []))
    per = {}
    for ri, robot in enumerate(robots):
        label = names[ri] if ri < len(names) else f"robot{ri}"
        try:
            key = rm.robot_key[rm.robot_list.index(robot)]
            ai = list(getattr(robot, "arm_joint_indices", []) or [])
            gi = list(getattr(robot, "gripper_joint_indices", []) or [])
            if not ai:
                per[label] = "skipped(no arm_joint_indices)"
                continue
            env_ids = torch.tensor([env_idx], dtype=torch.int32)
            arm_p = torch.tensor(_np(pos[ri])[: len(ai)], dtype=torch.float32).reshape(1, -1)
            arm_v = torch.tensor(_np(vel[ri])[: len(ai)], dtype=torch.float32).reshape(1, -1)
            key.write_joint_state_to_sim(arm_p, arm_v, joint_ids=ai, env_ids=env_ids)
            key.set_joint_position_target(arm_p, joint_ids=ai, env_ids=env_ids)
            key.set_joint_velocity_target(torch.zeros_like(arm_v), joint_ids=ai, env_ids=env_ids)
            if gpos is not None and gi:
                gp = torch.tensor(_np(gpos[ri])[: len(gi)], dtype=torch.float32).reshape(1, -1)
                gv = (torch.tensor(_np(gvel[ri])[: len(gi)], dtype=torch.float32).reshape(1, -1)
                      if gvel is not None else torch.zeros_like(gp))
                key.write_joint_state_to_sim(gp, gv, joint_ids=gi, env_ids=env_ids)
                key.set_joint_position_target(gp, joint_ids=gi, env_ids=env_ids)
                key.set_joint_velocity_target(torch.zeros_like(gp), joint_ids=gi, env_ids=env_ids)
            cur = _np(key.data.joint_pos[env_idx]).reshape(-1)
            err = float(np.abs(cur[ai] - _np(pos[ri])[: len(ai)]).max()) if ai else 0.0
            per[label] = {"arm_err_rad": round(err, 6), "dof": len(ai), "grip_dof": len(gi)}
        except Exception as exc:  # noqa: BLE001
            import traceback
            per[label] = f"failed({type(exc).__name__}:{exc})"
            if verbose:
                traceback.print_exc()
    return per


def _usd_stage():
    import omni.usd

    return omni.usd.get_context().get_stage()


def write_render_pose(obj, position, orientation, verbose: bool = False) -> str:
    """Write an object's world pose into the **USD prim that Hydra renders**.

    Why this exists (root cause of the "restore worked but the picture did not
    move" bug, measured 2026-11-11 on put_bottles s1/l41 step 200):

    ``RigidPrim.set_world_pose`` (isaacsim.core.prims, used by
    ``RigidObject.set_world_pose``) writes the *PhysX tensor view* only -- a
    read-back through ``get_world_pose()`` is exact (0.000000), but the USD
    ``xformOp:translate``/``xformOp:orient`` of the body prim is left at
    whatever value the last physics **step** wrote. This project renders with
    ``use_fabric=False`` (verified at runtime: ``/physics/fabricEnabled=false``,
    ``SimulationManager.get_backend() == 'torch'``, ``sim._fabric_iface is
    None``), so Hydra reads USD -> the first frames after a teleport show the
    pre-teleport scene.

    ``IPhysx.update_transformations(True, True)`` does **not** close that gap on
    Isaac Sim 5.1 / physx 107.3 with the CPU backend: it returns without
    raising, but measured USD position error stays at 0.56954 m and the
    rendered frame does not change. A physics step does close it (write-back
    happens inside ``simulate()``), but a step moves the state by one dt.

    Writing the USD xform directly keeps ``--restore-settle 0`` exact:
    measured strong-diff vs the recorded frame 2.96 % -> 0.11 % (ncc 0.9251 ->
    0.9964) and the USD error drops to 0.000000 m.

    Returns a short status string ("ok", "no_prim", ...) for the report.
    """
    try:
        from pxr import Gf, Usd, UsdGeom
    except Exception as exc:  # noqa: BLE001
        return f"no_pxr({type(exc).__name__})"
    path = _path_of(obj)
    if not path:
        return "no_path"
    try:
        stage = _usd_stage()
    except Exception:  # noqa: BLE001
        return "no_stage"
    if stage is None:
        return "no_stage"
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return "no_prim"
    p = _np(position).reshape(3).astype(float)
    q = _np(orientation).reshape(4).astype(float)
    nq = float(np.linalg.norm(q))
    if nq > 0:
        q = q / nq
    try:
        xf = UsdGeom.Xformable(prim)
        ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
        tr_op = ops.get("xformOp:translate")
        rot_op = ops.get("xformOp:orient")
        if tr_op is None and rot_op is None:
            return "no_xform_ops"
        # world -> local (the body prim sits under the env root, which carries
        # the env origin; ignore it and the prim jumps by the env spacing)
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        parent_world = cache.GetLocalToWorldTransform(prim.GetParent())
        world = Gf.Matrix4d().SetRotate(
            Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3]))))
        world.SetTranslateOnly(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
        local = world * parent_world.GetInverse()
        t = local.ExtractTranslation()
        if tr_op is not None:
            prec = tr_op.GetPrecision()
            if prec == UsdGeom.XformOp.PrecisionDouble:
                tr_op.Set(Gf.Vec3d(t[0], t[1], t[2]))
            else:
                tr_op.Set(Gf.Vec3f(t[0], t[1], t[2]))
        if rot_op is not None:
            quat = local.ExtractRotationQuat()
            imag = quat.GetImaginary()
            real = quat.GetReal()
            if rot_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble:
                rot_op.Set(Gf.Quatd(real, Gf.Vec3d(imag[0], imag[1], imag[2])))
            else:
                rot_op.Set(Gf.Quatf(real, Gf.Vec3f(imag[0], imag[1], imag[2])))
        return "ok"
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print(f"[objstate] WARN usd pose write failed {path}: "
                  f"{type(exc).__name__}: {exc}", flush=True)
        return f"failed({type(exc).__name__})"


def sync_sim_to_usd(verbose: bool = False) -> bool:
    """Ask PhysX to push its transforms into USD without stepping.

    Kept for compatibility, but on this build it is a no-op for teleported
    rigid bodies: measured USD error 0.56954 m before *and* after the call and
    no change in the rendered frame, even though the call returns without
    raising. The actual fix is :func:`write_render_pose`, which the restore
    path calls for every object it teleports; this function is still useful on
    fabric-based setups (`/physics/fabricEnabled=true`) and costs microseconds.
    """
    try:
        import omni.physx
        iface = omni.physx.get_physx_interface()
        iface.update_transformations(True, True)
        if verbose:
            print("[objstate] PhysX update_transformations(True, True) called "
                  "(no-op for teleports when use_fabric=False)", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print(f"[objstate] WARN physx->usd sync failed: {type(exc).__name__}: {exc}", flush=True)
        return False


def warm_render_state(env, passes: int = 8, verbose: bool = False) -> int:
    """Render (no physics) a few times so the denoiser/TAA history converges.

    The reference rollout frame comes from a long steady render stream, while the
    frame right after a teleport starts from a history recorded on the
    pre-teleport scene. Even with the state correct, the first rendered frame
    therefore carries a temporal ghost: measured on make_kong 0.31 % -> 0.18 %
    -> 0.11 % strong-diff over three consecutive renders. Rendering does not
    advance physics, so warming up keeps frame 0 aligned with the switch frame.
    """
    om = getattr(env, "obs_manager", None)
    if om is None or not hasattr(om, "render_for_capture"):
        return 0
    n = 0
    for _ in range(max(0, int(passes))):
        try:
            om.render_for_capture()
            n += 1
        except Exception:  # noqa: BLE001
            break
    if verbose:
        print(f"[objstate] render warm-up: {n} pass(es)", flush=True)
    return n


# ---------------------------------------------------------------------------
# TAA / temporal-history ghost fix  (2026-11-18, OVERNIGHT_HANDOFF §417)
# ---------------------------------------------------------------------------
# Measured on build_tower s0 l0 t0.292381 attempt2: the object that the restore
# teleports away is still drawn *semi-transparent at its pre-restore (reset)
# pose* for the first ~40 frames of the takeover clip, fading monotonically
# (frac(bright>150) inside the ghost bbox: f0 .688 -> f20 .534 -> f30 .147 ->
# f40 .000; f0 opacity ~67 %). It is RTX temporal residue, not a duplicated
# body: the restore report is rigid 8/8 with max_pos_err 0.0 m and the 17-step
# anchor replay drifts 1.4e-4 m.
#
# Why the old mitigation was not enough: `_restore_scene_to_step()` called
# `warm_render_state(8)` *before* the anchor replay, so the replay moved the
# scene again and re-seeded the history. 0.95**8 ~= 66 % matches the measured
# f0 opacity almost exactly. The warm-up has to run *last* (immediately before
# the first captured frame) and it has to run to convergence, not for 8 passes.
#
# Budget: a pure render pass is ~10 ms and `get_obs` here does not append a
# video frame, so 40-120 passes cost 0.4-1.2 s inside a cell that already
# spends ~3.3 s on the physics re-warm.
_TELEPORTED_PRIMS: list = []


def reset_teleported_prims() -> None:
    """Start a new teleport batch (called at the top of :func:`restore_objstate`)."""
    del _TELEPORTED_PRIMS[:]


def teleported_prims() -> list:
    """USD prim paths written by the last :func:`restore_objstate` call."""
    return list(_TELEPORTED_PRIMS)


def _dump_pixels(pix, dump_dir, name) -> None:
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return
    try:
        os.makedirs(dump_dir, exist_ok=True)
        for cam, a in (pix or {}).items():
            img = np.clip(np.asarray(a), 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(dump_dir, f"{name}_{cam}.png"),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    except Exception:  # noqa: BLE001
        pass


def obs_pixels(env, cams=None) -> dict:
    """Camera pixels of the current frame **without appending a video frame**.

    ``env.get_obs()`` streams exactly one video frame per call
    (``eval_env.get_obs_batch`` -> ``_stream_vision``), so polling it here would
    add frames to the delivered clip and break the one-frame-per-step contract
    (verified: 1358 frames = 1357 steps + 1). ``env.obs_manager.get_obs()``
    reads the same capture buffers and leaves the writers untouched.
    """
    om = getattr(env, "obs_manager", None)
    if om is None or not hasattr(om, "get_obs"):
        return {}
    data = om.get_obs(env_idx_list=[0])
    if isinstance(data, dict):
        d = data.get(0) or {}
    else:
        d = data[0] if len(data) else {}
    vis = (d or {}).get("vision") or {}
    out = {}
    for name, val in vis.items():
        if cams and name not in cams:
            continue
        color = (val or {}).get("color")
        if color is None:
            continue
        a = np.asarray(color)
        if a.ndim == 3 and a.shape[2] >= 3:
            out[str(name)] = a[:, :, :3].astype(np.int16)
    return out


def warm_render_to_convergence(
    env,
    max_passes: int = 40,
    min_passes: int = 8,
    tol: float = 1.0,
    tol_mean: float = 0.05,
    cams=None,
    dump_dir=None,
    tag: str = "",
    verbose: bool = False,
) -> dict:
    """Render (no physics) until consecutive frames stop changing.

    Stops when two consecutive passes differ by ``<= tol`` grey levels (max abs)
    and ``<= tol_mean`` (mean abs) over every camera, after at least
    ``min_passes`` renders, or at ``max_passes``. Returns a report dict; never
    raises (a render hiccup must not kill a cell).

    Call this *last*, immediately before the first captured frame: any physics
    step in between (the approach-A anchor replay in particular) re-seeds the
    temporal history and undoes the warm-up.
    """
    om = getattr(env, "obs_manager", None)
    rep = {"passes": 0, "converged": False, "seconds": 0.0, "max_passes": int(max_passes),
           "min_passes": int(min_passes), "tol": float(tol), "tol_mean": float(tol_mean),
           "deltas": []}
    if om is None or not hasattr(om, "render_for_capture"):
        rep["reason"] = "no_render_for_capture"
        return rep
    t0 = time.time()
    prev, done = None, 0
    try:
        for i in range(max(1, int(max_passes))):
            om.render_for_capture()
            done = i + 1
            cur = obs_pixels(env, cams)
            if dump_dir:
                _dump_pixels(cur, dump_dir, f"{tag}pass{i:03d}")
            if prev and cur:
                dmax, dmean, nb = 0.0, 0.0, 0
                for k in cur:
                    if k not in prev:
                        continue
                    diff = np.abs(cur[k] - prev[k])
                    dmax = max(dmax, float(diff.max()))
                    dmean += float(diff.mean())
                    nb += 1
                if nb:
                    dmean /= nb
                    rep["deltas"].append([int(i), round(dmax, 3), round(dmean, 4)])
                    if done >= int(min_passes) and dmax <= float(tol) and dmean <= float(tol_mean):
                        rep["converged"] = True
                        prev = cur
                        break
            prev = cur
    except Exception as exc:  # noqa: BLE001
        rep["error"] = f"{type(exc).__name__}: {exc}"
    rep["passes"] = done
    rep["seconds"] = round(time.time() - t0, 2)
    if rep["deltas"]:
        rep["first_max_delta"] = rep["deltas"][0][1]
        rep["last_max_delta"] = rep["deltas"][-1][1]
        rep["last_mean_delta"] = rep["deltas"][-1][2]
    if dump_dir:
        _dump_pixels(prev or {}, dump_dir, f"{tag}final")
    if verbose:
        print(f"[objstate] warm-to-convergence: passes={rep['passes']} "
              f"converged={rep['converged']} last_max_delta={rep.get('last_max_delta')} "
              f"({rep['seconds']}s)", flush=True)
    return rep



def _env_roots_for(paths) -> list:
    """``/World/envs/env_0`` for a list of ``/World/envs/env_0/...`` paths."""
    roots = []
    for p in paths or []:
        r = "/".join(str(p).split("/")[:4])
        if r and r not in roots:
            roots.append(r)
    return roots


def _flip_targets(env, prims=None, scope: str = "teleport") -> list:
    """Prim paths the render-history invalidation should touch.

    ``scope="teleport"`` is the shipped behaviour (only what restore wrote).
    ``scope="all_rigid"`` adds every rigid-body prim under the same env root --
    measured on build_tower·clean1·s0·l13: the stale draw belonged to a body
    that was *not* in the teleport list, so flipping only the teleported prims
    left it untouched for the whole clip.
    """
    paths = list(prims) if prims else list(_TELEPORTED_PRIMS)
    if str(scope).lower() in ("teleport", "", "none"):
        return paths
    try:
        from pxr import Usd
        try:
            from pxr import UsdPhysics
        except Exception:  # noqa: BLE001
            UsdPhysics = None
        stage = _usd_stage()
        if stage is None:
            return paths
        seen = set(paths)
        for root in _env_roots_for(paths):
            rp = stage.GetPrimAtPath(root)
            if not rp or not rp.IsValid():
                continue
            for prim in Usd.PrimRange(rp):
                try:
                    if prim.IsInstanceProxy():
                        continue
                except Exception:  # noqa: BLE001
                    pass
                if str(scope).lower() == "all_rigid":
                    ok = bool(UsdPhysics is not None and prim.HasAPI(UsdPhysics.RigidBodyAPI))
                else:
                    ok = True
                if not ok:
                    continue
                p = str(prim.GetPath())
                if p not in seen:
                    seen.add(p)
                    paths.append(p)
    except Exception:  # noqa: BLE001
        pass
    return paths


def _jiggle_xform(prim, eps: float) -> bool:
    """Nudge ``xformOp:translate`` and put it back (caller renders between)."""
    try:
        from pxr import Gf, UsdGeom
        xf = UsdGeom.Xformable(prim)
        op = None
        for o in xf.GetOrderedXformOps():
            if o.GetOpName() == "xformOp:translate":
                op = o
                break
        if op is None:
            return False
        cur = op.Get()
        if cur is None:
            return False
        d = Gf.Vec3d(float(cur[0]) + float(eps), float(cur[1]), float(cur[2]))
        if op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble:
            op.Set(Gf.Vec3d(d))
        else:
            op.Set(Gf.Vec3f(d))
        return True
    except Exception:  # noqa: BLE001
        return False

@contextmanager
def _temporary_render_overrides(stage, imageables, jiggle_prims=(), eps=0.0):
    """Remove temporary opinions even if a render or capture raises."""
    from pxr import Sdf, Usd, UsdGeom

    layer = Sdf.Layer.CreateAnonymous("rd_render_history.usda")
    session = stage.GetSessionLayer()
    if session is None:
        raise RuntimeError("render overrides need a USD session layer")
    session.subLayerPaths.insert(0, layer.identifier)
    try:
        with Usd.EditContext(stage, layer):
            for imageable in imageables:
                imageable.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            jiggled = sum(_jiggle_xform(prim, eps) for prim in jiggle_prims)
        yield jiggled
    finally:
        session.subLayerPaths.remove(layer.identifier)


def invalidate_render_history(env, prims=None, verbose: bool = False) -> dict:
    """Temporarily override visible prims to invalidate renderer history."""
    rep = {"prims": 0, "ok": False}
    om = getattr(env, "obs_manager", None)
    if om is None or not hasattr(om, "render_for_capture"):
        rep["reason"] = "no_render_for_capture"
        return rep
    scope = os.environ.get("RD_TKO_FLIP_SCOPE", "teleport")
    mode = os.environ.get("RD_TKO_FLIP_MODE", "hide").strip().lower()
    eps = float(os.environ.get("RD_TKO_FLIP_EPS", "0.003"))
    nframes = int(os.environ.get("RD_TKO_FLIP_FRAMES", "1"))
    rep["frames"] = nframes
    paths = _flip_targets(env, prims, scope)
    rep["scope"] = scope
    rep["mode"] = mode
    rep["n_paths"] = len(paths)
    if not paths:
        rep["reason"] = "no_teleported_prims"
        return rep
    try:
        from pxr import UsdGeom

        stage = _usd_stage()
        prims_obj, imgs = [], []
        for p in paths:
            prim = stage.GetPrimAtPath(p)
            if prim and prim.IsValid() and not prim.IsInstanceProxy():
                prims_obj.append(prim)
                if mode in ("hide", "both"):
                    imageable = UsdGeom.Imageable(prim)
                    if imageable:
                        imgs.append(imageable)
        visible = [im for im in imgs if im.ComputeVisibility() != UsdGeom.Tokens.invisible]
        rep["prims"] = len(prims_obj)
        rep["imageable"] = len(imgs)
        rep["hidden_skipped"] = len(imgs) - len(visible)
        jiggle_prims = prims_obj if mode in ("jiggle", "both") else ()
        with _temporary_render_overrides(stage, visible, jiggle_prims, eps) as jiggled:
            if mode in ("jiggle", "both"):
                rep["jiggled"] = jiggled
            rep["temporarily_hidden"] = sum(im.ComputeVisibility() == UsdGeom.Tokens.invisible for im in visible)
            for _ in range(max(1, nframes)):
                om.render_for_capture()
        om.render_for_capture()
        rep["ok"] = True
        # --- optional: drive the same hide/show round-trip through the *streaming*
        # path (env.get_obs).  Measured: render_for_capture() never ages the stale
        # capture history -- only env.get_obs() does -- so a visibility flip that is
        # only rendered is invisible to the buffer that carries the ghost.
        # RD_TKO_FLIP_STREAM=N hides the prims for N streamed frames, shows them and
        # streams one more; the appended frames are dropped by aborting the video
        # writers (exactly like the production stream warm).  Default 0 = old path.
        nstream = int(os.environ.get("RD_TKO_FLIP_STREAM", "0") or 0)
        if nstream > 0:
            rep["stream_frames"] = nstream + 1
            abort_writers = getattr(env, "_abort_video_writers", None)

            def _abort_writers():
                try:
                    if abort_writers:
                        abort_writers()
                except Exception:  # noqa: BLE001
                    pass

            _abort_writers()
            try:
                with _temporary_render_overrides(stage, visible):
                    for _si in range(nstream):
                        env.get_obs()
                env.get_obs()
                rep["stream_ok"] = True
            except Exception as _se:  # noqa: BLE001
                rep["stream_error"] = f"{type(_se).__name__}: {_se}"
            finally:
                _abort_writers()
    except Exception as exc:  # noqa: BLE001
        rep["error"] = f"{type(exc).__name__}: {exc}"
    if verbose:
        print(f"[objstate] render-history invalidation: {rep}", flush=True)
    return rep


def frame_strong_diff(a, b, strong_thr: int = 25) -> dict:
    """Fraction of pixels whose max channel delta exceeds ``strong_thr``.

    Same convention as the farm-side gate: ``strong-diff > 0.5 %`` of the frame
    is a render failure.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return {"ok": False, "reason": f"shape_mismatch {a.shape} vs {b.shape}"}
    if a.ndim == 2:
        a = a[:, :, None]
        b = b[:, :, None]
    d = np.abs(a[:, :, :3].astype(np.int16) - b[:, :, :3].astype(np.int16)).max(axis=2)
    frac = float((d > int(strong_thr)).mean())
    return {"strong_frac": round(frac, 6), "mean_abs": round(float(d.mean()), 3),
            "n_diff": int((d > int(strong_thr)).sum()), "n_px": int(d.size)}


def read_video_frame(path, idx: int):
    """Read frame ``idx`` of a video as RGB uint8 (None if unavailable)."""
    try:
        import cv2

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        cap.release()
        if not ok:
            return None
        return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    except Exception:  # noqa: BLE001
        return None


def gate_against_rollout(pixels, objstate_path, switch_step, cam: str = "cam_head",
                         strong_thr: int = 25, frac_thr: float = 0.005) -> dict:
    """Gate frame 0 of a takeover against the rollout's switch frame.

    The farm writes ``rollout_<cam>_fail.mp4`` next to ``objstate.npz``; frame
    ``switch_step`` of that clip is the state the expert takes over from
    (verified: one frame per recorded step). ``strong_frac > frac_thr`` means
    the captured frame does not show the recorded scene -> render failure.
    Returns ``{"ok": bool, ...}`` and never raises.
    """
    out = {"cam": cam, "switch_step": int(switch_step), "ok": False,
           "frac_thr": float(frac_thr), "strong_thr": int(strong_thr)}
    try:
        cur = (pixels or {}).get(cam)
        if cur is None:
            out["reason"] = f"no_camera_{cam}"
            return out
        ref_path = os.path.join(os.path.dirname(os.path.abspath(str(objstate_path))),
                                f"rollout_{cam}_fail.mp4")
        out["reference"] = ref_path
        ref = read_video_frame(ref_path, int(switch_step))
        if ref is None:
            out["reason"] = "no_reference_frame"
            return out
        d = frame_strong_diff(cur, ref, strong_thr=strong_thr)
        out.update(d)
        out["ok"] = bool(d.get("strong_frac", 1.0) <= float(frac_thr))
    except Exception as exc:  # noqa: BLE001
        out["reason"] = f"{type(exc).__name__}: {exc}"
    return out


def restore_task_state(env, data: dict, k: int, env_idx: int = 0, verbose: bool = True):
    """Fast-forward task-side counters that index scripted (support-arm) motion.

    Tasks such as make_kong queue the opponent arm's pre-recorded trajectory in
    ``support_arm_action`` and pop ``collect_interval`` (=10) entries per
    ``take_action``.  Without the prefix replay that queue would restart at step
    0, so the support arm would be driven by the *first* ten commands of the
    trajectory instead of the ones at the switch step.  We refill the queue and
    drain it down to the recorded length, and restore the guard flags so the
    queue is not refilled behind our back.
    """
    if env is None or "task_support_qlen" not in data or not hasattr(env, "support_arm_action"):
        return None
    e = env_idx
    info = {"qlen_before": len(env.support_arm_action[e])}
    target = int(np.asarray(data["task_support_qlen"])[k])
    try:
        if len(env.support_arm_action[e]) == 0 and target > 0:
            env.query_support_arm_traj(env_idx=e)  # fill the full scripted trajectory
        drained = 0
        while len(env.support_arm_action[e]) > target:
            env.support_arm_action[e].pop(0)
            drained += 1
        if "task_support_qtimes" in data:
            env.query_support_times[e] = int(np.asarray(data["task_support_qtimes"])[k])
        if "task_support_checked" in data:
            env.support_checked[e] = bool(int(np.asarray(data["task_support_checked"])[k]))
        info.update({"qlen_target": target, "drained": drained,
                     "qlen_after": len(env.support_arm_action[e]),
                     "qtimes": int(env.query_support_times[e]),
                     "checked": bool(env.support_checked[e])})
        if verbose:
            print(f"[objstate] task state: {info}", flush=True)
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
        if verbose:
            print(f"[objstate] task state restore failed: {info}", flush=True)
    return info


def settle(env, n: int = 1):
    """Advance physics `n` env steps without any new action (targets pinned).

    Uses the env's own `sim_step` (scene.write_data_to_sim -> sim.step ->
    scene.update), i.e. exactly the stepping the replay path uses, so the
    restored velocities evolve identically to the original rollout.
    """
    sim = getattr(env, "sim", None)
    if sim is None or not hasattr(sim, "sim_step"):
        raise RuntimeError("objstate.settle: env has no sim.sim_step")
    for _ in range(max(0, int(n))):
        sim.sim_step(render=False)


# ---------------------------------------------------------------------------
# TAKEOVER CAPTURE -- TAKEOVER_CAPTURE_SPEC.md v1
# ---------------------------------------------------------------------------
# The 203 un-rerenderable pour/fold cells (ARM4_HANDOVER.md §12.3) exist because
# the object state at the *takeover instant* was never recorded: `suffix.npz`
# holds actions + arm joints + EE pose only, and the per-step archive belongs to
# the original policy's divergent branch.  This section dumps that one missing
# frame -- including the two fields the archive schema never had (garment/fluid
# velocities) and the one the renderer caches (the fluid Isosurface mesh).
#
# Everything here is **additive and flag gated**: `RD_TKO_CAPTURE=1` enables it
# at the driver level, and `restore_objstate()` only changes behaviour when the
# npz actually carries the new keys, so the four production lines that do not
# set the flag (and whose archives have no `*_vel` / `*_isosurface_*` keys) are
# byte-equivalent to before.
TKO_VERSION = 1
TKO_FLAG = "RD_TKO_CAPTURE"


def capture_enabled(default: bool = False) -> bool:
    """Is the takeover-capture path enabled for this process?"""
    val = os.environ.get(TKO_FLAG)
    if val is None:
        return bool(default)
    return val.strip().lower() not in ("", "0", "false", "no", "off")


def sha256_file(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_safe(obj, _hits=None):
    """Recursively make a report JSON-encodable (numpy scalars/arrays, paths)."""
    if _hits is None:
        _hits = []
    if isinstance(obj, dict):
        return {str(k): json_safe(v, _hits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v, _hits) for v in obj]
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    item = getattr(obj, "item", None)
    if callable(item) and getattr(obj, "shape", ()) == ():
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            pass
    if getattr(obj, "shape", None) is not None:
        try:
            return np.asarray(obj).tolist()
        except Exception:  # noqa: BLE001
            pass
    _hits.append(type(obj).__name__)
    return f"<{type(obj).__name__}>"


def dt_per_step(env, default: float = 0.04) -> tuple[float, dict]:
    """Simulated seconds per *recorded archive step* (one control step).

    The archive samples once per control step, so ``dt = collect_interval *
    physics_dt`` (measured 10 * 4 ms = 40 ms on this build) -- the same dt the
    fluid-velocity backward difference in ARM4_HANDOVER.md §12.1 uses.
    """
    info = {"collect_interval": None, "physics_dt": None, "fallback": False}
    try:
        ticks = int(env.obs_manager.collect_interval)
    except Exception:  # noqa: BLE001
        ticks = 10
    try:
        phys = float(env.sim.sim.get_physics_dt())
    except Exception:  # noqa: BLE001
        try:
            phys = float(env.sim.get_physics_dt())
        except Exception:  # noqa: BLE001
            phys = 0.004
    info["collect_interval"], info["physics_dt"] = ticks, phys
    dt = ticks * phys
    if not np.isfinite(dt) or dt <= 0:
        info["fallback"] = True
        return float(default), info
    return float(dt), info


# -- velocities -------------------------------------------------------------
def _usd_fluid_velocities(obj):
    """The velocity PhysX keeps on the USD ``PointInstancer`` (write path verified)."""
    try:
        attr = obj.point_instancer.GetVelocitiesAttr()
        if not attr:
            return None
        arr = _np(attr.Get())
        if arr.ndim == 2 and arr.shape[-1] == 3 and arr.size:
            return arr.reshape(-1, 3).astype(np.float32)
    except Exception:  # noqa: BLE001
        return None
    return None


def object_velocities(obj, kind: str = "fluid") -> tuple:
    """Read the solver's own velocities if the API exposes them.

    ``FluidObject`` on this build has a **position-only** API, so the fluid path
    normally falls through to the USD ``PointInstancer.velocities`` attribute
    (which PhysX does consume) and finally to an archive backward difference.
    Garment objects expose no velocity getter at all on the CPU backend.
    """
    for name in ("get_particle_velocities", "get_velocities", "get_current_velocities",
                 "get_particle_velocity"):
        fn = getattr(obj, name, None)
        if not callable(fn):
            continue
        try:
            res = fn()
        except Exception:  # noqa: BLE001
            continue
        for item in (res if isinstance(res, (tuple, list)) else (res,)):
            try:
                arr = _np(item)
            except Exception:  # noqa: BLE001
                continue
            if arr.ndim == 2 and arr.shape[-1] == 3 and arr.size:
                return arr.reshape(-1, 3).astype(np.float32), f"solver_api:{name}"
    if kind == "fluid":
        arr = _usd_fluid_velocities(obj)
        if arr is not None:
            return arr, "usd_point_instancer:velocities"
    return None, "no_solver_api"


def write_fluid_velocities(obj, velocities) -> str:
    """Write particle velocities through USD ``PointInstancer.velocities``.

    ``FluidObject`` has no velocity setter; the USD attribute is what PhysX reads
    back (measured: +1 m/s -> 3.699 mm in the first 4 ms substep, ARM4 §12.1).
    Returns a status string; ``...:ok`` means the read-back matched exactly.
    """
    try:
        from pxr import Vt

        attr = obj.point_instancer.GetVelocitiesAttr()
        if not attr:
            return "no_velocities_attr"
        arr = np.ascontiguousarray(np.asarray(velocities, dtype=np.float32).reshape(-1, 3))
        if not attr.Set(Vt.Vec3fArray.FromNumpy(arr)):
            return "set_failed"
        back = np.asarray(attr.Get(), dtype=np.float32)
        if back.shape != arr.shape or not np.array_equal(back, arr):
            return "readback_differs"
        return "usd_point_instancer:ok"
    except Exception as exc:  # noqa: BLE001
        return f"failed({type(exc).__name__})"


def write_cloth_velocities(obj, velocities) -> str:
    """Write cloth particle velocities if the SDK exposes a setter (GPU view only)."""
    try:
        view = getattr(obj, "_cloth_prim_view", None)
        if view is None:
            return "unsupported(no_velocity_api:cpu-usd-points)"
        import torch

        t = torch.tensor(np.asarray(velocities, np.float32).reshape(1, -1, 3),
                         dtype=torch.float32, device=getattr(obj, "_device", "cpu"))
        view.set_velocities(t)
        return "cloth_view:ok"
    except Exception as exc:  # noqa: BLE001
        return f"failed({type(exc).__name__})"


def estimate_velocity_from_archive(data, step: int, key: str, dt_step: float,
                                   kind: str = "fluid") -> tuple:
    """Backward difference on the archive: ``v = (P[k] - P[k-1]) / dt``.

    Measured effect (ARM4 §12.1): the next-frame particle error drops from
    8.124 mm (explicit zero velocity) to 4.329 mm RMS.  ``dt`` is the *recorded*
    gap between the two archive rows, not an assumed 40 ms.
    """
    skey = "fluid_step_idx" if kind == "fluid" else "step_idx"
    if not isinstance(data, dict) or key not in data or skey not in data:
        return None, None, "no_archive"
    arr = np.asarray(data[key])
    steps = np.asarray(data[skey], dtype=np.int64)
    if arr.ndim != 3 or steps.ndim != 1 or arr.shape[0] != steps.shape[0]:
        return None, None, "malformed_archive"
    exact = np.flatnonzero(steps == int(step))
    prev = np.flatnonzero(steps < int(step))
    if not exact.size or not prev.size:
        return None, None, "no_previous_row"
    k, kp = int(exact[0]), int(prev[-1])
    dsteps = int(steps[k] - steps[kp])
    dt = dsteps * float(dt_step)
    if not np.isfinite(dt) or dt <= 0:
        return None, None, "bad_dt"
    vel = (np.asarray(arr[k], dtype=np.float32) - np.asarray(arr[kp], dtype=np.float32)) / dt
    if vel.shape != np.asarray(arr[k]).shape or not np.isfinite(vel).all():
        return None, None, "nonfinite"
    return vel.astype(np.float32), dt, f"backward_difference_archive(dsteps={dsteps})"


def _archive_name_index(data, kind: str) -> dict:
    key = "fluid_names" if kind == "fluid" else "garment_names"
    names = list((data or {}).get(key) or [])
    return {str(n): i for i, n in enumerate(names)}


# -- isosurface (the mesh the renderer caches one frame behind) --------------
def mesh_digest(verts, faces):
    import hashlib

    if verts is None:
        return None
    v = np.ascontiguousarray(np.asarray(verts, dtype=np.float32))
    f = np.ascontiguousarray(np.asarray(faces, dtype=np.int32))
    return hashlib.sha256(v.tobytes() + f.tobytes()).hexdigest()[:16]


def isosurface_mesh(obj) -> tuple:
    """``(verts, faces, digest)`` of the fluid ``Isosurface`` mesh, or Nones."""
    try:
        from pxr import UsdGeom

        stage = obj.point_instancer.GetPrim().GetStage()
        mesh = UsdGeom.Mesh.Get(stage, str(obj.particle_system_path) + "/Isosurface")
        if not mesh:
            return None, None, None
        verts = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float32).reshape(-1, 3)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int32).reshape(-1)
        if not verts.size:
            return None, None, None
        faces = idx[:(idx.size // 3) * 3].reshape(-1, 3) if idx.size >= 3 else np.zeros((0, 3), np.int32)
        return verts, faces, mesh_digest(verts, faces)
    except Exception:  # noqa: BLE001
        return None, None, None


def write_isosurface(obj, verts, faces) -> str:
    """Write a captured Isosurface back into USD so a frozen frame renders exactly.

    The renderer draws the mesh PhysX built during the *last* substep, so a
    teleport shows the previous state's blob until physics runs (ARM4 §12.2).
    With the captured mesh this costs zero displacement instead of one 4 ms
    substep (measured 0.038-0.154 mm RMS).
    """
    try:
        from pxr import UsdGeom, Vt

        stage = obj.point_instancer.GetPrim().GetStage()
        mesh = UsdGeom.Mesh.Get(stage, str(obj.particle_system_path) + "/Isosurface")
        if not mesh:
            return "no_isosurface_mesh"
        v = np.ascontiguousarray(np.asarray(verts, dtype=np.float32).reshape(-1, 3))
        f = np.ascontiguousarray(np.asarray(faces, dtype=np.int32).reshape(-1, 3))
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v))
        if f.size:
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.reshape(-1)))
        return "usd_mesh:ok"
    except Exception as exc:  # noqa: BLE001
        return f"failed({type(exc).__name__})"


# -- the capture ------------------------------------------------------------
def _window_plan(archive, switch_step: int, anchor_step=None, window=None) -> tuple:
    """Frames to store: ``anchor..switch`` inclusive, ascending, live frame last.

    Measured (2026-11-23): a single frozen frame reproduces the *picture*
    (head-cam NCC 0.982-0.995, rigid noise floor 0.986-0.989) but not the
    *verdict* (3/6 vs 6/6 for the archive path), because every archive run
    re-warms from ``anchor_step``: it restores the anchor row and re-sends the
    recorded actions up to ``switch_step`` through real physics (approach A).
    A single frame has no earlier row, so ``anchor == switch`` and the last
    ~16 frames of pre-switch physics (contact warm start, cloth tension) are
    missing.  Storing the window is a loop around the frame the recorder
    already writes, not a schema change.

    Returns ``(steps, rows, info)``; ``rows`` maps step -> archive row index and
    only covers the *earlier* frames (the live one is captured, not read).
    """
    single = ([int(switch_step)], {}, {"mode": "single_frame", "n_frames": 1,
                                       "anchor_step": int(switch_step),
                                       "switch_step": int(switch_step)})
    if archive is None or "step_idx" not in archive:
        return single
    asteps = [int(s) for s in np.asarray(archive["step_idx"])]
    arow = {s: i for i, s in enumerate(asteps)}
    try:
        a0 = None if anchor_step is None else int(anchor_step)
    except (TypeError, ValueError):
        a0 = None
    if a0 is None and window:
        a0 = int(switch_step) - max(1, int(window))
    if a0 is None or a0 >= int(switch_step):
        return single
    prev, s = [], int(switch_step) - 1
    while s >= a0 and s in arow:       # contiguous only: the backward difference
        prev.append(s)                 # needs an exact one-step dt
        s -= 1
    if not prev:
        return single
    prev.reverse()
    return (prev + [int(switch_step)], {s: arow[s] for s in prev},
            {"mode": "anchor_to_switch", "anchor_step": int(prev[0]),
             "requested_anchor_step": int(a0), "switch_step": int(switch_step),
             "n_frames": len(prev) + 1,
             "truncated": bool(prev[0] > a0)})


def _stack_window(base: dict, archive, win_steps, win_rows) -> dict:
    """One row per window step: archive rows ``anchor..switch-1`` + live frame.

    A key is stacked only when the archive carries exactly one row per step and
    the trailing shape matches, so names/meta/appearance stay single-valued and
    the archive schema is extended rather than replaced.  For a single-frame
    capture (no archive / no anchor) this is the identity.
    """
    n = len(win_steps)
    if n <= 1 or not win_rows or archive is None or "step_idx" not in archive:
        return dict(base)
    asteps = int(np.asarray(archive["step_idx"]).shape[0])
    fsteps = set(int(s) for s in np.asarray(archive.get("fluid_step_idx", [])))
    fluid_ok = all(s in fsteps for s in win_steps[:-1])
    out = {}
    for key, val in base.items():
        ak = archive.get(key)
        is_fluid = key.startswith("fluid_") and key not in ("fluid_names", "fluid_step_idx")
        try:
            stackable = bool(
                ak is not None and getattr(ak, "ndim", 0) >= 1 and getattr(val, "ndim", 0) >= 1
                and np.asarray(ak).shape[0] == asteps
                and np.asarray(ak).shape[1:] == np.asarray(val).shape[1:]
                and np.asarray(val).shape[0] == 1
                and all(s in win_rows for s in win_steps[:-1])
            )
        except Exception:  # noqa: BLE001
            stackable = False
        if stackable and is_fluid and not fluid_ok:
            stackable = False
        if stackable and key == "fluid_step_idx" and not fluid_ok:
            stackable = False
        if stackable:
            rows = [np.asarray(ak[win_rows[s]]) for s in win_steps[:-1]]
            out[key] = np.stack(rows + [np.asarray(val[0])])
        elif (getattr(val, "ndim", 0) >= 1 and val.shape[0] == 1
              and key not in (archive or {})):
            # a per-frame value the archive does not carry (e.g. a task-side
            # counter): tile it so every row index stays valid
            out[key] = np.repeat(np.asarray(val)[:1], n, axis=0)
        else:
            out[key] = val
    return out


def _fill_velocity_rows(seq):
    """Fill gaps in a per-frame velocity list from the nearest frame that has one."""
    got = [i for i, v in enumerate(seq) if v is not None]
    if not got:
        return None, []
    filled = []
    for i, v in enumerate(seq):
        if v is None:
            j = min(got, key=lambda g: (abs(g - i), g))
            filled.append(seq[j])
        else:
            filled.append(v)
    return filled, got


def snapshot_takeover(env, step: int, path: str, robots=None, archive=None,
                      meta=None, verbose: bool = True,
                      keep_base_npz: bool = False, window=None) -> dict:
    """Dump the single-frame ``objstate_takeover.npz`` of TAKEOVER_CAPTURE_SPEC §2.

    Call this **after the restore has completed and before the first expert
    action**; it only reads the live scene, so it cannot perturb the run.

    The base frame is produced by the production `ObjStateRecorder` (so the
    schema is exactly `objstate.npz`'s) and then extended with:

    ``garment_<i>_vel``  (N,P,3) f32  -- archive backward diff, else solver API
    ``fluid_<i>_vel``    (N,P,3) f32  -- archive backward diff, else USD attr
    ``fluid_<i>_isosurface_points`` (V,3) f32 / ``_faces`` (F,3) int32
    ``meta``             json -- switch_step/anchor_step/window/task_L/E_frame/
                          policy/seed/utc/velocity modes/dt/isosurface digests

    ``N`` is the frame count of the stored window: when an archive and an
    ``anchor_step`` are available the npz carries ``anchor..switch`` (the live,
    post-rewarm frame is the **last** row, ``step_idx[-1] == switch_step``), so a
    replay can re-warm exactly like the archive path (see ``_window_plan``).
    Without them ``N == 1`` and the layout is the original single-frame one.

    Returns the summary dict that the driver writes into ``episode.json``.
    """
    if env is None:
        raise RuntimeError("snapshot_takeover: env is None")
    t_start = time.time()
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sm = env.scene_manager
    rm = getattr(env, "robot_manager", None)
    rec = ObjStateRecorder(sm, env_idx=0, robot_manager=rm, robots=robots, env=env,
                           verbose=False)
    base_meta = {"tko_version": TKO_VERSION, "capture": "takeover",
                 "switch_step": int(step), **(meta or {})}
    tmp = path + ".base.npz"
    rec.capture(int(step))          # one frame, exactly as the archive writes it
    rec.save(tmp, meta=base_meta)
    with np.load(tmp, allow_pickle=False) as z:
        base = {k: z[k] for k in z.files}
    if not keep_base_npz:
        try:
            os.remove(tmp)
        except OSError:
            pass

    dt_step, dt_info = dt_per_step(env)
    fidx = _archive_name_index(archive, "fluid")
    gidx = _archive_name_index(archive, "garment")
    gmode_cap = garment_match_mode()   # strict (default) -> name lookup unchanged
    extras, vel_report, iso_report = {}, {}, {}
    vel_modes, iso_digests = {}, {}
    n_particles = 0
    has_vel = False
    has_iso = False
    win_steps, win_rows, win_info = _window_plan(
        archive, int(step), (meta or {}).get("anchor_step"), window)
    n_frames = len(win_steps)

    for j, (key, _inst, obj) in enumerate(rec.fluid):
        # TAKEOVER_CAPTURE_SPEC v1.1 (measured, 2026-11-23): with an archive in
        # hand the archive backward difference is the *stronger* source.  The
        # live USD PointInstancer attribute was last written by the env's own
        # settle, not by the rollout being taken over, and read 2.4x too small
        # on pour (rms 0.021-0.039 vs 0.079-0.094 m/s for the same cells), which
        # is what made the one failing one-step cell (13.12 mm).  Archive first,
        # USD attribute only as the fallback (flag-gated call site unchanged).
        vel_rows, modes = [], []
        for _s in win_steps:
            vel, used_dt, how = estimate_velocity_from_archive(
                archive, _s, f"fluid_{fidx[key]}_particles", dt_step, "fluid") \
                if key in fidx else (None, None, "no_archive")
            mode = how if vel is not None else f"unavailable({how})"
            if vel is not None:
                dt_info.setdefault("velocity_dt_used_s", {})[key] = used_dt
            elif _s == win_steps[-1]:
                vel, mode = object_velocities(obj, "fluid")
                if vel is not None and vel.shape[0] != len(_np(_unwrap3(obj.get_particle_positions()))):
                    vel, mode = None, "shape_mismatch"
            vel_rows.append(vel)
            modes.append(mode)
        filled, got = _fill_velocity_rows(vel_rows)
        mode = modes[got[-1]] if got else modes[-1]      # the switch row if present
        if filled is not None and len({v.shape[0] for v in filled}) == 1:
            extras[f"fluid_{j}_vel"] = np.stack(
                [np.asarray(v, np.float32).reshape(-1, 3) for v in filled])
            has_vel = True
        verts, faces, dig = isosurface_mesh(obj)
        if verts is not None:
            extras[f"fluid_{j}_isosurface_points"] = verts
            extras[f"fluid_{j}_isosurface_faces"] = faces
            iso_digests[key] = dig
            has_iso = True
            iso_report[key] = {"vertices": int(len(verts)), "faces": int(len(faces)),
                               "digest": dig}
        n_particles += int(base[f"fluid_{j}_particles"].shape[-2]) if f"fluid_{j}_particles" in base else 0
        vel_modes[key] = mode
        vel_report[key] = mode

    for j, (key, _inst, obj) in enumerate(rec.garment):
        pts = base.get(f"garment_{j}_points")
        vel_rows, modes = [], []
        # archive row for this live garment; strict -> gidx[key] or None (old path)
        _aj = _archive_garment_index(gidx, key, j, len(rec.garment), gmode_cap)
        for _s in win_steps:
            vel, used_dt, how = estimate_velocity_from_archive(
                archive, _s, f"garment_{_aj}_points", dt_step, "garment") \
                if _aj is not None else (None, None, "no_archive")
            mode = how if vel is not None else f"unavailable({how})"
            if vel is not None:
                dt_info.setdefault("velocity_dt_used_s", {})[key] = used_dt
            elif _s == win_steps[-1]:
                vel, mode = object_velocities(obj, "garment")
            vel_rows.append(vel)
            modes.append(mode)
        filled, got = _fill_velocity_rows(vel_rows)
        mode = modes[got[-1]] if got else modes[-1]      # the switch row if present
        if (filled is not None and pts is not None
                and all(v.shape[0] == pts.shape[-2] for v in filled)):
            extras[f"garment_{j}_vel"] = np.stack(
                [np.asarray(v, np.float32).reshape(-1, 3) for v in filled])
            has_vel = True
        elif filled is not None:
            mode = "shape_mismatch"
        vel_modes[key] = mode
        vel_report[key] = mode

    meta_out = dict(base_meta)
    meta_out.update({
        "utc": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_rigid": int(len(json.loads(str(base["rigid_names"]))) if "rigid_names" in base else 0),
        "n_fluid": int(len(rec.fluid)), "n_garment": int(len(rec.garment)),
        "n_particles": n_particles,
        "has_velocities": bool(has_vel), "has_isosurface": bool(has_iso),
        "velocity_modes": vel_modes, "velocity_dt": dt_info,
        "isosurface": iso_report,
        "fluid_particles": {k: int(base[f"fluid_{j}_particles"].shape[-2])
                            for j, (k, _i, _o) in enumerate(rec.fluid)
                            if f"fluid_{j}_particles" in base},
        "window": win_info,
        "window_steps": [int(s) for s in win_steps],
        "n_frames": int(n_frames),
        "anchor_step": int(win_info["anchor_step"]),
        "objstate_module": os.path.abspath(__file__),
        "capture_wall_s": round(time.time() - t_start, 2),
    })
    out = _stack_window(base, archive, win_steps, win_rows)
    out["meta"] = json.dumps(json_safe(meta_out))
    out.update(extras)
    np.savez_compressed(path, **out)
    size = os.path.getsize(path)
    digest = sha256_file(path)
    summary = {
        "path": path, "sha256": digest, "bytes": int(size),
        "n_rigid": meta_out["n_rigid"], "n_fluid": meta_out["n_fluid"],
        "n_garment": meta_out["n_garment"], "n_particles": n_particles,
        "has_velocities": bool(has_vel), "has_isosurface": bool(has_iso),
        "velocity_modes": vel_modes, "velocity_dt": dt_info,
        "isosurface": iso_report, "isosurface_digests": iso_digests,
        "meta": json_safe(meta_out), "size_mb": round(size / 1e6, 3),
        "window": win_info, "n_frames": int(n_frames),
        "window_steps": [int(s) for s in win_steps],
    }
    if verbose:
        print(f"[objstate] takeover snapshot {path} ({size / 1e6:.2f} MB) "
              f"rigid={summary['n_rigid']} fluid={summary['n_fluid']} "
              f"garment={summary['n_garment']} particles={n_particles} "
              f"frames={n_frames} (steps {win_steps[0]}..{win_steps[-1]}) "
              f"vel={'yes' if has_vel else 'no'} iso={'yes' if has_iso else 'no'} "
              f"sha256={digest[:16]}", flush=True)
    return summary


# -- §4 validation ----------------------------------------------------------
def _read_positions(env, kind: str = "fluid") -> dict:
    out = {}
    for name, _i, obj in build_index(env.scene_manager, 0)[kind]:
        try:
            out[name] = np.array(_np(_unwrap3(obj.get_particle_positions())), np.float32, copy=True)
        except Exception:  # noqa: BLE001
            try:
                out[name] = np.array(_np(obj._get_points_pose()), np.float32, copy=True)
            except Exception:  # noqa: BLE001
                out[name] = None
    return out


def _usd_fluid_positions(obj):
    try:
        attr = obj.point_instancer.GetPositionsAttr()
        if not attr:
            return None
        return np.asarray(attr.Get(), dtype=np.float32).reshape(-1, 3)
    except Exception:  # noqa: BLE001
        return None


def _max_abs(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return None, int(max(a.size, b.size))
    d = np.abs(a - b)
    return (float(d.max()) if d.size else 0.0), int((d.reshape(d.shape[0], -1).max(axis=-1) > 0).sum())


# Cloth displacement accepted for one 4 ms substep (measured 0.036-1.04 mm on the
# 13 unblocked fold cells).  Lower bound is "moved at all", upper bound is ~5x the
# largest measured value and still far below a control step (40 ms) of motion.
CLOTH_DISP_MIN_MM = 1e-6
CLOTH_DISP_MAX_MM = 5.0


def validate_capture(env, path: str, robots=None, archive=None, next_action=None,
                     probe_velocity: bool = True, probe_translation: bool = True,
                     tol_pos: float = 0.0, verbose: bool = True) -> dict:
    """Run the four TAKEOVER_CAPTURE_SPEC §4 checks against a snapshot.

    ``①`` position read-back (physics + USD) must equal the npz pointwise (tol 0)
    ``②`` velocity is consumed: one 4 ms substep moves the particles by ``v*dt_sub``
         plus the +1 m/s and +100 mm probes (the numbers quoted in ARM4 §12.1:
         +1 m/s -> 3.699 mm, +100 mm -> 99.999 mm in the first substep)
    ``③`` the Isosurface is not a stale cache: the captured mesh writes back and
         reads back byte-exact, and the live mesh *changes* once physics runs
    ``④`` one-step consistency: ``P0`` == archive row, and after one control
         action ``P1`` vs the archive's ``k+1`` row (RMS mm) -- for fluid *and*
         cloth.  Cloth has no writable velocity on this backend, so the fold
         number is measured, not explained: it is reported as such.

    The caller must have restored the snapshot already (``restore_objstate``);
    the scene is restored again at the end (the probes advance physics).
    """
    rep = {"npz": os.path.abspath(path), "ok": False}
    data = load_objstate(path)
    # A multi-frame snapshot stores the window anchor..switch and keeps the
    # captured (switch) frame as its LAST row; every check below is about that
    # frame.  For the original single-frame npz this is row 0, unchanged.
    try:
        _sw = int((data.get("meta") or {}).get("switch_step",
                                               int(np.asarray(data["step_idx"])[0])))
        ksel = step_index(data, _sw)
    except Exception:  # noqa: BLE001
        ksel = 0
    index = build_index(env.scene_manager, 0)
    dt_ctrl, dt_info = dt_per_step(env)
    dt_sub = float(dt_info.get("physics_dt") or 0.004)
    pos = {"rigid": {}, "garment": {}, "fluid": {}, "robot": {}}

    def _garment_obj(j):
        if j < len(index["garment"]):
            return index["garment"][j][2]
        return None

    def _cloth_pts(obj):
        try:
            return np.asarray(obj._prim.GetAttribute("points").Get(), dtype=np.float32).reshape(-1, 3)
        except Exception:  # noqa: BLE001
            return np.array(_np(obj._get_points_pose()), np.float32).reshape(-1, 3)

    # ---- ① position read-back (physics) --------------------------------
    for j, key in enumerate(list(data.get("rigid_names", []))):
        obj = next((o for k, _i, o in index["rigid"] + index["dynamic"] if k == key), None)
        if obj is None:
            pos["rigid"][key] = "missing"
            continue
        try:
            got = _np(obj.get_world_pose()[0]).reshape(3)
        except Exception:  # noqa: BLE001
            got = _np(obj.get_current_dynamic_state().position).reshape(3)
        pos["rigid"][key] = _max_abs(got, data["rigid_pos"][ksel][j])[0]
    gar_before = {}
    for j, key in enumerate(list(data.get("garment_names", []))):
        gk = f"garment_{j}_points"
        obj = _garment_obj(j)
        if obj is None or gk not in data:
            pos["garment"][key] = "missing"
            continue
        got = _cloth_pts(obj)
        gar_before[key] = got
        pos["garment"][key] = _max_abs(got, data[gk][ksel])[0]
    fluid_before, vels = {}, {}
    for j, key in enumerate(list(data.get("fluid_names", []))):
        fk = f"fluid_{j}_particles"
        obj = next((o for k, _i, o in index["fluid"] if k == key), None)
        if obj is None or fk not in data:
            pos["fluid"][key] = "missing"
            continue
        got = np.array(_np(_unwrap3(obj.get_particle_positions())), np.float32, copy=True)
        fluid_before[key] = got
        pos["fluid"][key] = _max_abs(got, data[fk][ksel])[0]
        usd = _usd_fluid_positions(obj)
        rep.setdefault("usd_readback", {})[key] = (
            None if usd is None else _max_abs(usd, data[fk][ksel])[0])
        vk = f"fluid_{j}_vel"
        vels[key] = (obj, np.asarray(data[vk][ksel], np.float32) if vk in data else None)
    for j, key in enumerate(list(data.get("robot_names", []))):
        try:
            robot = robots[j] if robots else None
            rm = env.robot_manager
            rk = rm.robot_key[rm.robot_list.index(robot)]
            ai = list(getattr(robot, "arm_joint_indices", []) or [])
            got = _np(rk.data.joint_pos[0]).reshape(-1)[ai]
            pos["robot"][key] = _max_abs(got, data["robot_arm_pos"][ksel][j][:len(ai)])[0]
        except Exception:  # noqa: BLE001
            pos["robot"][key] = "unavailable"
    rep["position"] = {"mode": "physics_readback", "max_abs": pos, "tol": float(tol_pos)}
    flat = [v for d in pos.values() for v in d.values() if isinstance(v, float)]
    rep["position"]["max_abs_overall"] = max(flat) if flat else None
    rep["position"]["ok"] = bool(flat) and max(flat) <= float(tol_pos)
    rep["dt"] = {"per_control_step_s": dt_ctrl, "per_substep_s": dt_sub, **dt_info}

    # ---- ③ isosurface: write-back exactness ----------------------------
    iso = {"stored_digests": {}, "live_digest_at_restore": {}, "write_back": {},
           "digest_after_one_substep": {}, "changed_after_one_substep": {}}
    for j, key in enumerate(list(data.get("fluid_names", []))):
        obj = next((o for k, _i, o in index["fluid"] if k == key), None)
        if obj is None:
            continue
        vk, fk = f"fluid_{j}_isosurface_points", f"fluid_{j}_isosurface_faces"
        _v, _f, live = isosurface_mesh(obj)
        iso["live_digest_at_restore"][key] = live
        if vk not in data:
            iso["write_back"][key] = "not_captured"
            continue
        iso["stored_digests"][key] = mesh_digest(data[vk], data[fk] if fk in data else [])
        how = write_isosurface(obj, data[vk], data[fk] if fk in data else [])
        _v2, _f2, after = isosurface_mesh(obj)
        iso["write_back"][key] = {"mode": how, "digest_after_write": after,
                                  "exact": bool(after == iso["stored_digests"][key])}
    wb = [v for v in iso["write_back"].values() if isinstance(v, dict)]
    iso["ok"] = bool(wb) and all(v.get("exact") for v in wb) and any(
        iso["changed_after_one_substep"].values())

    # ---- ② velocity consumption (one 4 ms action-free substep) --------
    vel_rep = {"dt_substep_s": dt_sub, "objects": {}, "garment": {}}
    for key, (_obj, vel) in vels.items():
        vel_rep["objects"][key] = ({"mode": "recorded", "n": int(len(vel))} if vel is not None
                                   else "no_velocity_recorded")
    for j, key in enumerate(list(data.get("garment_names", []))):
        vk = f"garment_{j}_vel"
        obj = _garment_obj(j)
        entry = {"velocity_recorded": vk in data}
        if vk in data and obj is not None:
            entry["n"] = int(np.asarray(data[vk][ksel]).shape[0])
            entry["write"] = write_cloth_velocities(obj, data[vk][ksel])
        vel_rep["garment"][key] = entry
    did_sub = False
    if probe_velocity and (vels or gar_before):
        settle(env, 1)
        did_sub = True
    if did_sub:
        for key, (obj, vel) in vels.items():
            before = fluid_before.get(key)
            if vel is None or before is None:
                continue
            after = np.array(_np(_unwrap3(obj.get_particle_positions())), np.float32, copy=True)
            if before.shape != after.shape:
                continue
            d = after - before
            pred = vel * dt_sub
            d_mm = float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))) * 1000.0
            pred_mm = float(np.sqrt(np.mean(np.sum(pred ** 2, axis=1)))) * 1000.0
            vxx = float(np.sum(pred[:, 0] * pred[:, 0]))
            scale = float(np.sum(d[:, 0] * pred[:, 0]) / vxx) if vxx > 0 else None
            vel_rep["objects"][key].update({
                "rms_disp_mm_1substep": round(d_mm, 4),
                "rms_expected_v_dt_sub_mm": round(pred_mm, 4),
                "ratio": (None if pred_mm <= 0 else round(d_mm / pred_mm, 4)),
                "scale_dx_vs_vx_dt": (None if scale is None else round(scale, 4)),
                "max_disp_mm": round(float(np.abs(d).max()) * 1000.0, 4),
                "zero_velocity_would_be_mm": 0.0,
            })
        for key, before in gar_before.items():
            j = list(data.get("garment_names", [])).index(key)
            obj = _garment_obj(j)
            vk = f"garment_{j}_vel"
            if obj is None:
                continue
            after = _cloth_pts(obj)
            if after.shape != before.shape:
                vel_rep["garment"][key]["shape_changed"] = True
                continue
            d = after - before
            entry = vel_rep["garment"][key]
            entry["rms_disp_mm_1substep"] = round(
                float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))) * 1000.0, 4)
            if vk in data:
                pred = np.asarray(data[vk][ksel], np.float32) * dt_sub
                entry["rms_expected_v_dt_sub_mm"] = round(
                    float(np.sqrt(np.mean(np.sum(pred ** 2, axis=1)))) * 1000.0, 4)
                vxx = float(np.sum(pred[:, 0] * pred[:, 0]))
                entry["scale_dx_vs_vx_dt"] = (
                    None if vxx <= 0 else round(float(np.sum(d[:, 0] * pred[:, 0]) / vxx), 4))
    # +1 m/s and +100 mm probes on the first fluid object
    key0 = next(iter(vels), None)
    if key0 is not None:
        obj0, vel0 = vels[key0]
        base_pts = np.array(_np(_unwrap3(obj0.get_particle_positions())), np.float32, copy=True)
        if probe_translation:
            obj0.set_particle_positions(base_pts + np.array([0.1, 0.0, 0.0], np.float32))
            write_fluid_velocities(obj0, np.zeros_like(base_pts))
            settle(env, 1)
            got = np.array(_np(_unwrap3(obj0.get_particle_positions())), np.float32, copy=True)
            kept = float(np.mean((got - base_pts)[:, 0])) * 1000.0
            vel_rep["probe_translation_100mm"] = {
                "retained_mm": round(kept, 4), "error_mm": round(kept - 100.0, 4),
                "note": "one 4 ms substep after writing +100 mm on X"}
            obj0.set_particle_positions(base_pts)
        if vel0 is not None:
            write_fluid_velocities(obj0, np.zeros_like(vel0) + np.array([1.0, 0.0, 0.0], np.float32))
            settle(env, 1)
            got = np.array(_np(_unwrap3(obj0.get_particle_positions())), np.float32, copy=True)
            dx = float(np.mean((got - base_pts)[:, 0])) * 1000.0
            vel_rep["probe_velocity_1ms"] = {
                "dx_mm": round(dx, 4), "expected_4mm_nominal": round(dt_sub * 1000.0, 4),
                "ratio": round(dx / (dt_sub * 1000.0), 4) if dt_sub > 0 else None}
        obj0.set_particle_positions(base_pts)
        if vel0 is not None:
            vel_rep["objects"][key0]["rewrite_velocity"] = write_fluid_velocities(obj0, vel0)
            got = _usd_fluid_positions(obj0)
            vel_rep["objects"][key0]["restored_max_abs_m"] = (
                None if got is None else _max_abs(got, base_pts)[0])
    # ③ part 2: did the live mesh change once physics ran?
    for j, key in enumerate(list(data.get("fluid_names", []))):
        obj = next((o for k, _i, o in index["fluid"] if k == key), None)
        if obj is None:
            continue
        _v, _f, now = isosurface_mesh(obj)
        iso["digest_after_one_substep"][key] = now
    for key in iso["live_digest_at_restore"]:
        iso["changed_after_one_substep"][key] = bool(
            iso["live_digest_at_restore"][key] != iso["digest_after_one_substep"].get(key))
    iso["ok"] = bool(wb) and all(v.get("exact") for v in wb) and any(
        iso["changed_after_one_substep"].values())
    vel_rep["ok"] = bool(
        (any(isinstance(v, dict) and v.get("ratio") for v in vel_rep["objects"].values())
         or vel_rep.get("probe_velocity_1ms", {}).get("dx_mm")))
    # ---- cloth branch (fold_clothes) ---------------------------------------
    # The two instruments above are fluid-only: `velocity.ok` looks at fluid
    # objects plus the +1 m/s probe, `isosurface.ok` at the fluid Isosurface
    # mesh.  A fold snapshot has garments and no fluid, so both were vacuously
    # False and every fold capture was reported capture_invalid even though the
    # cloth evidence is complete.  Cloth evidence = the GPU cloth view accepted
    # the recorded velocities (`cloth_view:ok`, i.e. write returned :ok) AND one
    # 4 ms substep moved the cloth points by a plausible amount (measured
    # 0.036-1.04 mm).  Additive and only taken for garment-only snapshots, so
    # pour cells return exactly the numbers they did before.
    if data.get("garment_names") and not data.get("fluid_names"):
        cloth = {"mode": "cloth_only_no_isosurface", "objects": {},
                 "plausible_range_mm": [CLOTH_DISP_MIN_MM, CLOTH_DISP_MAX_MM],
                 "note": ("cloth has no Isosurface mesh on this backend; the fluid-only "
                          "velocity/isosurface gates are replaced by the GPU cloth-view "
                          "write plus the measured one-substep displacement")}
        _cloth_ok = True
        for _ck, _ce in vel_rep["garment"].items():
            _rms = _ce.get("rms_disp_mm_1substep")
            _w = _ce.get("write") or ""
            _good = bool(_ce.get("velocity_recorded")) and _w.endswith(":ok") and isinstance(
                _rms, float) and CLOTH_DISP_MIN_MM < _rms <= CLOTH_DISP_MAX_MM
            cloth["objects"][_ck] = {"velocity_write": _w, "velocity_consumed": _good,
                                     "rms_disp_mm_1substep": _rms,
                                     "scale_dx_vs_vx_dt": _ce.get("scale_dx_vs_vx_dt")}
            _cloth_ok = _cloth_ok and _good
        cloth["ok"] = bool(cloth["objects"]) and _cloth_ok
        if cloth["ok"]:
            vel_rep["fluid_instruments_ok"] = vel_rep["ok"]
            vel_rep["ok"] = True
            iso["fluid_instruments_ok"] = iso["ok"]
            iso["ok"] = True
            iso["mode"] = "cloth_no_isosurface"
        rep["cloth"] = cloth
    rep["isosurface"] = iso
    rep["velocity"] = vel_rep

    # ---- ④ one-step consistency ----------------------------------------
    one_step = {"p0": rep["position"].get("max_abs_overall"),
                "action": ("recorded_next_action" if next_action is not None else "none(hold)"),
                "fluid": {}, "garment": {}}
    if archive is not None:
        step = int(np.asarray(data["step_idx"])[ksel])
        try:
            if next_action is not None:
                env.take_action(next_action)
                try:
                    env.get_obs()
                except Exception:  # noqa: BLE001
                    pass
            else:
                settle(env, int(dt_info.get("collect_interval") or 10))
        except Exception as exc:  # noqa: BLE001
            one_step["error"] = "%s: %s" % (type(exc).__name__, exc)
        # fluid
        skey = "fluid_step_idx" if "fluid_step_idx" in archive else "step_idx"
        fsteps = np.asarray(archive[skey], dtype=np.int64)
        nxt = np.flatnonzero(fsteps == step + 1)
        ai = _archive_name_index(archive, "fluid")
        for key, obj in _read_positions(env, "fluid").items():
            if key not in ai or not nxt.size or obj is None:
                continue
            ref = np.asarray(archive["fluid_%d_particles" % ai[key]][int(nxt[0])], np.float32)
            if ref.shape != obj.shape:
                one_step["fluid"][key] = "shape_mismatch"
                continue
            d = obj - ref
            one_step["fluid"][key] = {
                "rms_mm": round(float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))) * 1000.0, 4),
                "max_mm": round(float(np.abs(d).max()) * 1000.0, 4)}
        # garment (cloth): same comparison, local-frame points
        gsteps = np.asarray(archive.get("step_idx", []), dtype=np.int64)
        gnxt = np.flatnonzero(gsteps == step + 1) if gsteps.size else np.array([])
        gi = _archive_name_index(archive, "garment")
        for j, key in enumerate(list(data.get("garment_names", []))):
            obj = _garment_obj(j)
            if obj is None or key not in gi or not gnxt.size:
                continue
            ak = "garment_%d_points" % gi[key]
            if ak not in archive:
                continue
            ref = np.asarray(archive[ak][int(gnxt[0])], np.float32)
            got = _cloth_pts(obj)
            if ref.shape != got.shape:
                one_step["garment"][key] = "shape_mismatch"
                continue
            d = got - ref
            one_step["garment"][key] = {
                "rms_mm": round(float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))) * 1000.0, 4),
                "max_mm": round(float(np.abs(d).max()) * 1000.0, 4)}
        rms = [v["rms_mm"] for v in list(one_step["fluid"].values()) + list(one_step["garment"].values())
               if isinstance(v, dict)]
        one_step["rms_mm"] = max(rms) if rms else None
        one_step["note"] = ("action=" + one_step["action"] +
                            "; one 40 ms control step vs the archive's k+1 row.  Fluid carries a "
                            "recorded (estimated) velocity; cloth has no writable velocity on this "
                            "backend, so the fold number measures the whole cloth write path "
                            "(USD points only), not just its velocity.")
        try:
            restore_objstate(env.scene_manager, data, ksel, env_idx=0,
                             robot_manager=getattr(env, "robot_manager", None),
                             robots=robots, verbose=False, strict=False)
            warm_render_state(env, 8, verbose=False)
            one_step["re_restored"] = True
        except Exception as exc:  # noqa: BLE001
            one_step["re_restored"] = "failed(%s: %s)" % (type(exc).__name__, exc)
    rep["one_step"] = one_step
    rep["ok"] = bool(rep["position"].get("ok"))
    if verbose:
        print("[objstate] capture checks %s: pos_max=%s vel=%s iso_ok=%s one_step_rms_mm=%s" % (
            os.path.basename(path), rep["position"].get("max_abs_overall"),
            json.dumps(json_safe({k: v for k, v in vel_rep.items() if k != "garment"}))[:220],
            iso.get("ok"), one_step.get("rms_mm")), flush=True)
    return rep


__all__ = [
    "QUAT_CONVENTION",
    "ObjStateRecorder",
    "build_index",
    "capture_appearance",
    "load_objstate",
    "particle_step_index",
    "restore_appearance",
    "restore_objstate",
    "restore_task_state",
    "sync_sim_to_usd",
    "warm_render_state",
    "write_render_pose",
    "settle",
    "step_index",
    # §417 TAA-ghost fix
    "warm_render_to_convergence",
    "invalidate_render_history",
    "_flip_targets",
    "obs_pixels",
    "reset_teleported_prims",
    "teleported_prims",
    "frame_strong_diff",
    "read_video_frame",
    "gate_against_rollout",
    # TAKEOVER_CAPTURE_SPEC v1 (additive, RD_TKO_CAPTURE=1)
    "capture_enabled",
    "snapshot_takeover",
    "validate_capture",
    "estimate_velocity_from_archive",
    "object_velocities",
    "write_fluid_velocities",
    "write_cloth_velocities",
    "isosurface_mesh",
    "write_isosurface",
    "mesh_digest",
    "sha256_file",
    "json_safe",
    "dt_per_step",
    "TKO_VERSION",
]
# test

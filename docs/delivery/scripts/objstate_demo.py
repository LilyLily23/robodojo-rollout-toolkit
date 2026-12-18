#!/usr/bin/env python3
"""objstate_demo.py -- load one cell's objstate.npz and print what is in it.

Needs only numpy. No Isaac, no pxr, no Kit: this is the same loader the
takeover driver uses (`objstate.load_objstate`), minus the sim imports.

Usage
-----
  python3 objstate_demo.py <objstate.npz> [step]

  # step defaults to the middle of the episode
  python3 objstate_demo.py \
      data/farm_clean_r1/build_tower/selector0/layout0/objstate.npz 307
"""
from __future__ import annotations

import json
import sys

import numpy as np

NAME_KEYS = ("rigid_names", "rigid_inst_names", "art_names", "art_inst_names",
             "garment_names", "fluid_names", "robot_names")


def load(path: str) -> dict:
    """npz -> plain dict, JSON-encoded name lists and meta decoded."""
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    for k in NAME_KEYS:
        if k in d:
            d[k] = json.loads(str(d[k]))
    for k in ("meta", "appearance"):
        if k in d:
            d[k] = json.loads(str(d[k]))
    return d


def row_of(d: dict, step: int) -> int:
    """Array row holding exactly `step` (step_idx runs 1..L, so never do step-1)."""
    hit = np.flatnonzero(np.asarray(d["step_idx"]) == int(step))
    if not hit.size:
        raise SystemExit(f"step {step} not recorded; available "
                         f"{int(d['step_idx'][0])}..{int(d['step_idx'][-1])}")
    return int(hit[0])


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = sys.argv[1]
    d = load(path)

    meta = d.get("meta", {})
    n = len(d["step_idx"])
    step = int(sys.argv[2]) if len(sys.argv) > 2 else int(d["step_idx"][n // 2])
    k = row_of(d, step)

    print(f"{path}")
    print(f"  task={meta.get('task')} selector={meta.get('selector')} "
          f"layout={meta.get('layout')} steps={n} quat={meta.get('quat_convention')}")
    print(f"  step {step} -> row {k}   (step_idx runs {int(d['step_idx'][0])}"
          f"..{int(d['step_idx'][-1])}, 0 does not exist)")
    arrays = sorted(k for k in d
                    if k.endswith(("_pos", "_vel", "_quat", "_angvel",
                                   "_linvel", "_points", "_particles")))
    print(f"  arrays: {arrays}")

    names = d.get("rigid_names") or []
    if names:
        print(f"\n  rigid/dynamic objects ({len(names)}):")
        for i, name in enumerate(names):
            p = d["rigid_pos"][k, i]
            v = d["rigid_linvel"][k, i]
            w = d["rigid_angvel"][k, i]
            print(f"    [{i:2d}] {name:34} pos=({p[0]:+.4f},{p[1]:+.4f},{p[2]:+.4f}) "
                  f"|v|={np.linalg.norm(v):.4f} m/s  |w|={np.linalg.norm(w):.4f} rad/s")

    art = d.get("art_names") or []
    if art:
        print(f"\n  articulations ({len(art)}):")
        for i, name in enumerate(art):
            q = d["art_joint_pos"][k, i]
            q = q[~np.isnan(q)]
            print(f"    [{i:2d}] {name:34} dof={q.size} q={np.round(q, 4)}")

    rob = d.get("robot_names") or []
    if rob:
        print(f"\n  robots ({len(rob)}):")
        for i, name in enumerate(rob):
            q = d["robot_arm_pos"][k, i]
            dq = d["robot_arm_vel"][k, i]
            g = d["robot_grip_pos"][k, i]
            print(f"    [{i:2d}] {name:34}")
            print(f"         arm  pos={np.round(q, 4)}  vel={np.round(dq, 4)}")
            print(f"         grip pos={np.round(g, 4)}")

    if "garment_0_points" in d:
        pts = d["garment_0_points"][k]
        print(f"\n  garment_0_points: {pts.shape}  "
              f"bbox={np.round(pts.min(0), 4)} .. {np.round(pts.max(0), 4)}")
    if "fluid_0_particles" in d:
        kp = d.get("fluid_step_idx")
        j = int(np.flatnonzero(np.asarray(kp) == step)[0]) if kp is not None and \
            np.any(np.asarray(kp) == step) else 0
        pts = d["fluid_0_particles"][j]
        print(f"\n  fluid_0_particles: {pts.shape} (fluid step {int(kp[j]) if kp is not None else '?'})  "
              f"bbox={np.round(pts.min(0), 4)} .. {np.round(pts.max(0), 4)}")


if __name__ == "__main__":
    main()

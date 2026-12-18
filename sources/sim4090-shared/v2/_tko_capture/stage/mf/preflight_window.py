#!/usr/bin/env python3
"""Offline pre-flight for the multi-frame takeover snapshot (no Isaac, no GPU).

Builds the window npz exactly the way ``snapshot_takeover`` does
(``_window_plan`` + ``_stack_window``) but takes the *last* row from the
existing single-frame capture instead of the live scene, so the cost (bytes)
and the row layout can be checked before any GPU run.

usage: preflight_window.py <new_objstate.py> <out_dir>
"""
import json
import os
import sys

import numpy as np

NEW = sys.argv[1]
OUT = sys.argv[2]
sys.path.insert(0, os.path.dirname(os.path.abspath(NEW)))
import objstate as O  # noqa: E402  (imported from NEW's directory)

STAGE = "/mnt/public/hhx/Sim/v2"
CAP = os.path.join(STAGE, "_tko_capture/out/cap")
CELLS = [
    ("pour_liquid_into_cup", 0, 12, 0.055, "clean1", 6),
    ("pour_liquid_into_cup", 2, 0, 0.37, "clean1", 127),
    ("pour_liquid_into_cup", 0, 39, 0.68, "clean2", 209),
    ("fold_clothes", 0, 15, 0.144, "clean1", 56),
    ("fold_clothes", 0, 28, 0.37, "clean1", 169),
    ("fold_clothes", 0, 38, 0.818, "clean1", 393),
]
META = json.load(open(os.path.join(STAGE, "_verdict_eval/cells_meta.json")))
os.makedirs(OUT, exist_ok=True)
rows = []
for task, sel, lay, t, pas, anchor in CELLS:
    sw = int([v["switch_step"] for v in META.values()
              if (v["task"], v["selector"], v["layout"]) == (task, sel, lay)
              and abs(float(v["t"]) - t) < 1e-9][0])
    farm = os.path.join(STAGE, {"clean1": "farm_clean_r1", "clean2": "farm_clean_r2"}[pas],
                        task, "selector%d" % sel, "layout%d" % lay)
    snap = os.path.join(CAP, task, "selector%d" % sel, "layout%d" % lay,
                        "t%g" % t, "attempt1_objstate_takeover.npz")
    arch = O.load_objstate(os.path.join(farm, "objstate.npz"))
    with np.load(snap, allow_pickle=False) as _z:
        old = {k: _z[k] for k in _z.files}
    # the live row would be the post-rewarm frame; the frozen capture is the best
    # offline stand-in (same schema, same shapes)
    base = {}
    for k, v in old.items():
        if k in ("meta", "appearance"):
            continue
        base[k] = v[:1] if getattr(v, "ndim", 0) >= 1 else v
    base["step_idx"] = np.asarray([sw], np.int32)
    if "fluid_step_idx" in base:
        base["fluid_step_idx"] = np.asarray([sw], np.int32)
    missing = sorted(k for k in base if k not in arch and k not in ("meta", "appearance"))
    win_steps, win_rows, win_info = O._window_plan(arch, sw, anchor)
    stacked = O._stack_window(base, arch, win_steps, win_rows)
    # per-frame velocities exactly as snapshot_takeover derives them
    dt_step, _ = 0.04, None
    for j in range(len(arch["fluid_names"])):
        key = arch["fluid_names"][j]
        fidx = O._archive_name_index(arch, "fluid")
        vels = [O.estimate_velocity_from_archive(
            arch, s, "fluid_%d_particles" % fidx[key], dt_step, "fluid")[0]
            for s in win_steps]
        if all(v is not None for v in vels):
            stacked["fluid_%d_vel" % j] = np.stack(vels)
    for j in range(len(arch["garment_names"])):
        key = arch["garment_names"][j]
        gidx = O._archive_name_index(arch, "garment")
        vels = [O.estimate_velocity_from_archive(
            arch, s, "garment_%d_points" % gidx[key], dt_step, "garment")[0]
            for s in win_steps]
        if all(v is not None for v in vels):
            stacked["garment_%d_vel" % j] = np.stack(vels)
    stacked["meta"] = json.dumps({"switch_step": sw, "anchor_step": win_info["anchor_step"],
                                  "window": win_info, "n_frames": len(win_steps)})
    p = os.path.join(OUT, "%s_s%d_l%d_t%g.npz" % (task, sel, lay, t))
    np.savez_compressed(p, **stacked)
    # --- verify the layout the replay depends on ---------------------------
    z = O.load_objstate(p)
    st = np.asarray(z["step_idx"])
    assert int(st[-1]) == sw, (st, sw)
    assert int(O.step_index(z, anchor)) == 0
    assert int(O.step_index(z, sw)) == len(st) - 1
    assert int(st[0]) == win_info["anchor_step"]
    for k in ("rigid_pos", "robot_arm_pos"):
        if k in z:
            assert np.asarray(z[k]).shape[0] == len(st), (k, np.asarray(z[k]).shape)
    if "fluid_0_particles" in z:
        assert np.asarray(z["fluid_0_particles"]).shape[0] == len(np.asarray(z["fluid_step_idx"]))
        assert np.array_equal(np.asarray(z["fluid_0_particles"])[-1],
                              np.asarray(old["fluid_0_particles"])[0])
        fv = np.asarray(z["fluid_0_vel"])
        v_rms = [round(float(np.sqrt((fv[i] ** 2).sum(axis=1).mean())), 4) for i in range(len(fv))]
    else:
        fv, v_rms = None, []
    img = {i: int(np.asarray(z["garment_%d_points" % i]).shape[0]) for i in
           range(len(z["garment_names"]))}
    rows.append({"cell": "%s_s%d_l%d_t%g" % (task, sel, lay, t),
                 "switch": sw, "anchor_from_plan": anchor,
                 "anchor_used": win_info["anchor_step"], "frames": len(win_steps),
                 "bytes": os.path.getsize(p),
                 "old_bytes": os.path.getsize(snap),
                 "vel_rms_per_row_m_s": v_rms, "garment_rows": img, "keys_not_in_archive": missing})
    print(json.dumps(rows[-1]), flush=True)
tot = sum(r["bytes"] for r in rows)
old_tot = sum(r["old_bytes"] for r in rows)
print("\n=== SUMMARY ===")
print("frames:", [r["frames"] for r in rows])
print("MB:", [round(r["bytes"] / 1e6, 3) for r in rows])
print("mean MB %.3f (was %.3f)  total %.2f MB (was %.2f)" %
      (tot / 6 / 1e6, old_tot / 6 / 1e6, tot / 1e6, old_tot / 1e6))
json.dump(rows, open(os.path.join(OUT, "preflight.json"), "w"), indent=1)

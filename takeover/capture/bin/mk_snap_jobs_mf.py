#!/usr/bin/env python3
"""Build the per-cell cells-file + rerender manifest for the MULTI-FRAME
snapshot-only re-render.

The only difference to mk_snap_jobs.py: ``anchor_step`` is read from the
snapshot's own ``meta`` (the frames the capture stored, ``anchor..switch``)
instead of being forced to ``switch_step``.  With a 16-frame window the replay
can restore at the anchor and re-send the recorded actions up to the switch --
the approach-A re-warm that the archive path does, and that a single frozen
frame could not do.
"""
import glob
import json
import os
import sys

import numpy as np

STAGE = "/mnt/public/hhx/Sim/v2"
META = json.load(open(os.path.join(STAGE, "_verdict_eval/cells_meta.json")))
DELIV = "/mnt/public/hhx/Sim/delivery_20261118/data/arm4/wallx"
CAP = os.path.join(STAGE, "_tko_capture/out/cap_mf")
SNAP = os.path.join(STAGE, "_tko_capture/out/snap_mf")

CELLS = [
    ("pour_liquid_into_cup", 0, 12, 0.055),
    ("pour_liquid_into_cup", 2, 0, 0.37),
    ("pour_liquid_into_cup", 0, 39, 0.68),
    ("fold_clothes", 0, 15, 0.144),
    ("fold_clothes", 0, 28, 0.37),
    ("fold_clothes", 0, 38, 0.818),
]

os.makedirs(SNAP, exist_ok=True)
jobs = []
for task, sel, lay, t in CELLS:
    key = None
    for k, v in META.items():
        if (v["task"], v["selector"], v["layout"]) == (task, sel, lay) and abs(float(v["t"]) - t) < 1e-9:
            key, m = k, v
            break
    if key is None:
        raise SystemExit(f"no meta for {task} s{sel} l{lay} t{t}")
    tag = m["pass"]
    tstr = "%g" % t
    ddir = os.path.join(DELIV, tag, task, f"selector{sel}", f"layout{lay}", f"t{tstr}")
    suf = sorted(glob.glob(os.path.join(ddir, "attempt*_suffix.npz")))
    if not suf:
        raise SystemExit(f"no delivered suffix under {ddir}")
    suf = suf[-1]
    attempt = int(os.path.basename(suf).split("_")[0].replace("attempt", ""))
    snap = os.path.join(CAP, task, f"selector{sel}", f"layout{lay}", f"t{tstr}",
                        "attempt1_objstate_takeover.npz")
    if not os.path.exists(snap):
        print(f"SKIP {task} s{sel} l{lay} t{tstr}: no multi-frame snapshot yet")
        continue
    try:                      # a capture may still be writing this file
        with np.load(snap, allow_pickle=False) as z:
            smeta = json.loads(str(z["meta"]))
            steps = [int(s) for s in np.asarray(z["step_idx"])]
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP {task} s{sel} l{lay} t{tstr}: unreadable snapshot ({exc})")
        continue
    anchor = int(smeta.get("anchor_step", steps[0]))
    n_frames = int(smeta.get("n_frames", len(steps)))
    if anchor < 0 or anchor not in steps:
        raise SystemExit(f"{snap}: anchor {anchor} not in step_idx {steps[:3]}..{steps[-1]}")
    farm = os.path.join(STAGE, {"clean1": "farm_clean_r1", "clean2": "farm_clean_r2"}[tag],
                        task, f"selector{sel}", f"layout{lay}")
    stem = f"{task}_s{sel}_l{lay}_t{tstr}"
    cells = os.path.join(SNAP, stem + ".cells")
    with open(cells, "w") as f:
        f.write("\t".join([str(sel), str(lay), tstr,
                           os.path.join(farm, "traj.npz"), snap,
                           str(m["switch_step"]), ""]) + "\n")
    man = os.path.join(SNAP, stem + ".manifest.json")
    entry = {"policy": m["policy"], "pass": tag, "task": task, "selector": sel,
             "layout": lay, "t": t, "attempt": attempt, "npz": suf, "objstate": snap,
             "switch_step": int(m["switch_step"]),
             # the window the capture actually stored -> approach-A re-warm
             "anchor_step": anchor,
             "suffix_steps": int(m["suffix_steps"]),
             "L": int(m["task_L"]),
             "rel": f"{m['policy']}/{tag}/{task}/selector{sel}/layout{lay}/t{tstr}"}
    json.dump([entry], open(man, "w"), indent=1)
    jobs.append({"stem": stem, "task": task, "L": int(m["task_L"]), "cells": cells,
                 "manifest": man, "snap": snap, "suffix": suf, "attempt": attempt,
                 "deliv_dir": ddir, "switch_step": int(m["switch_step"]),
                 "anchor_step": anchor, "n_frames": n_frames,
                 "suffix_steps": int(m["suffix_steps"]), "snap_exists": os.path.exists(snap)})
json.dump(jobs, open(os.path.join(SNAP, "jobs.json"), "w"), indent=1)
for j in jobs:
    print(f"{j['stem']:<34} L={j['L']:<4} sw={j['switch_step']:<4} anchor={j['anchor_step']:<4} "
          f"frames={j['n_frames']:<3} suf_steps={j['suffix_steps']:<4} "
          f"attempt={j['attempt']} deliv={os.path.basename(j['deliv_dir'])}")

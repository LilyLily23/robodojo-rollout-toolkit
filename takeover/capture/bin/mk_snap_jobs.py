#!/usr/bin/env python3
"""Build per-cell cells-file + rerender manifest for the snapshot-only re-render."""
import glob, json, os

STAGE = "/mnt/public/hhx/Sim/v2"
META = json.load(open(os.path.join(STAGE, "_verdict_eval/cells_meta.json")))
DELIV = "/mnt/public/hhx/Sim/delivery_20261118/data/arm4/wallx"
CAP = os.path.join(STAGE, "_tko_capture/out/cap")
SNAP = os.path.join(STAGE, "_tko_capture/out/snap")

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
    farm = os.path.join(STAGE, f"farm_{tag}", task, f"selector{sel}", f"layout{lay}")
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
             # a frozen single-frame snapshot can only be restored at the switch
             # row (there is no per-step archive to re-warm from) -> anchor == switch
             "anchor_step": int(m["switch_step"]),
             "suffix_steps": int(m["suffix_steps"]),
             "L": int(m["task_L"]),
             "rel": f"{m['policy']}/{tag}/{task}/selector{sel}/layout{lay}/t{tstr}"}
    json.dump([entry], open(man, "w"), indent=1)
    jobs.append({"stem": stem, "task": task, "L": int(m["task_L"]), "cells": cells,
                 "manifest": man, "snap": snap, "suffix": suf, "attempt": attempt,
                 "deliv_dir": ddir, "switch_step": int(m["switch_step"]),
                 "suffix_steps": int(m["suffix_steps"]), "snap_exists": os.path.exists(snap)})
json.dump(jobs, open(os.path.join(SNAP, "jobs.json"), "w"), indent=1)
for j in jobs:
    print(f"{j['stem']:<34} L={j['L']:<4} sw={j['switch_step']:<4} suf_steps={j['suffix_steps']:<4} "
          f"attempt={j['attempt']} snap={'YES' if j['snap_exists'] else 'MISSING'} deliv={os.path.basename(j['deliv_dir'])}")

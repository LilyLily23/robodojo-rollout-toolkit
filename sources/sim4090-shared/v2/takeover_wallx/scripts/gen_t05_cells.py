#!/usr/bin/env python3
"""Build t=0.5 cells files from farm_sync pi0.5 failure trajs, paired with t=0 successes.

- scans /mnt/public/hhx/Sim/v2/farm_sync for <task>/selector*/layout*/traj.npz
- reads our t=0 products to know which (selector, layout) already succeeded at t=0
- emits cells file rows: selector<TAB>layout<TAB>0.5<TAB>traj_path
"""
import glob, json, os, re, sys

M = "/mnt/public/hhx/Sim/v2/takeover_wallx"
SYNC = "/mnt/public/hhx/Sim/v2/farm_sync"
tasks = sys.argv[1:] or ["fold_clothes", "pour_liquid_into_cup"]

for task in tasks:
    t0_ok = set()
    for b in glob.glob(os.path.join(M, task, "selector*", "layout*", "t0", "best_of_3.json")):
        try:
            d = json.load(open(b))
        except Exception:
            continue
        if d.get("success"):
            t0_ok.add((int(d["selector"]), int(d["layout"])))
    trajs = []
    for p in glob.glob(os.path.join(SYNC, "**", "traj.npz"), recursive=True):
        if f"/{task}/" not in p:
            continue
        m = re.search(r"selector(\d+)/layout(\d+)/", p)
        if not m:
            m2 = re.search(r"s(\d+).*?l(\d+)", p)
            if not m2:
                continue
            sel, lay = int(m2.group(1)), int(m2.group(2))
        else:
            sel, lay = int(m.group(1)), int(m.group(2))
        trajs.append((sel, lay, p))
    trajs.sort()
    paired = [x for x in trajs if (x[0], x[1]) in t0_ok]
    # Production mode: run ALL farm failure layouts (pairing reconciled later when
    # the t=0 pass covers those layouts; layout is deterministic so same seed).
    chosen = trajs
    out = os.path.join(M, f"cells_{task}_t05.txt")
    with open(out, "w") as f:
        for sel, lay, p in chosen:
            f.write(f"{sel}\t{lay}\t0.5\t{p}\n")
    print(f"[{task}] farm_trajs={len(trajs)} t0_success={len(t0_ok)} paired={len(paired)} "
          f"chosen={len(chosen)} -> {out}")

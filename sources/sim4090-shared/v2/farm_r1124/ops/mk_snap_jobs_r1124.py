#!/usr/bin/env python3
"""Snapshot-only re-render jobs for the r1124 takeover cells.

For each requested cell (pass/task/selector/layout) find the newest takeover attempt
that produced BOTH `attempt<N>_objstate_takeover.npz` and `attempt<N>_suffix.npz`,
and emit the two files `rerender_arm4.py` needs:
  <stem>.cells     selector layout t traj objstate_npz switch_step tag
  <stem>.manifest  npz = the recorded suffix (replayed from the snapshot)
Usage: mk_snap_jobs_r1124.py <farm_root> <tko_root> <out_dir> cell [cell ...]
       cell = pass:task:selector:layout
"""
import glob, json, os, sys
import numpy as np

L_TASK = {"pour_liquid_into_cup": 400, "fold_clothes": 500}


def main():
    farm, tko, out = sys.argv[1], sys.argv[2], sys.argv[3]
    specs = sys.argv[4:]
    os.makedirs(out, exist_ok=True)
    jobs = []
    for spec in specs:
        pas, task, sel, lay = spec.split(":")
        sel, lay = int(sel), int(lay)
        pat = os.path.join(tko, pas, task, f"selector{sel}", f"layout{lay}", "t*")
        cands = sorted(glob.glob(pat), key=lambda p: float(os.path.basename(p)[1:]))
        if not cands:
            print("SKIP no tko dir", spec); continue
        d = cands[-1]
        t = float(os.path.basename(d)[1:])
        atts = []
        for f in glob.glob(os.path.join(d, "attempt*_objstate_takeover.npz")):
            n = int(os.path.basename(f).split("_")[0].replace("attempt", ""))
            suf = os.path.join(d, f"attempt{n}_suffix.npz")
            if os.path.exists(suf) and os.path.getsize(f) > 0:
                atts.append((n, f, suf))
        if not atts:
            print("SKIP no npz+suffix", spec); continue
        n, snap, suf = sorted(atts)[-1]
        with np.load(snap, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            steps = [int(s) for s in np.asarray(z["step_idx"])]
        anchor = int(meta.get("anchor_step", steps[0]))
        with np.load(suf, allow_pickle=False) as z2:
            n_suf = int(list(z2.values())[0].shape[0]) if z2.files else 0
        farm_ep = os.path.join(farm, pas, task, f"selector{sel}", f"layout{lay}")
        stem = f"{pas}_{task}_s{sel}_l{lay}_t{'%g' % t}"
        cells = os.path.join(out, stem + ".cells")
        with open(cells, "w") as f:
            f.write("\t".join([str(sel), str(lay), "%g" % t,
                               os.path.join(farm_ep, "traj.npz"), snap,
                               str(int(meta["switch_step"])), pas]) + "\n")
        man = os.path.join(out, stem + ".manifest.json")
        json.dump([{"policy": "wallx", "pass": pas, "task": task, "selector": sel,
                    "layout": lay, "t": t, "attempt": n, "npz": suf, "objstate": snap,
                    "switch_step": int(meta["switch_step"]), "anchor_step": anchor,
                    "suffix_steps": n_suf, "L": L_TASK[task],
                    "rel": os.path.relpath(d, tko)}], open(man, "w"), indent=1)
        jobs.append({"stem": stem, "task": task, "L": L_TASK[task], "cells": cells,
                     "manifest": man, "snap": snap, "suffix": suf, "attempt": n,
                     "switch_step": int(meta["switch_step"]), "anchor_step": anchor,
                     "n_frames": int(meta.get("n_frames", len(steps))),
                     "suffix_steps": n_suf, "tko_dir": d})
        print(f"{stem:<44} att={n} sw={meta['switch_step']} anchor={anchor} "
              f"frames={meta.get('n_frames')} suf={n_suf}")
    json.dump(jobs, open(os.path.join(out, "jobs.json"), "w"), indent=1)
    print("jobs:", len(jobs))


if __name__ == "__main__":
    main()

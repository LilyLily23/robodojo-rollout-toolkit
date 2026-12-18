#!/usr/bin/env python3
"""Snapshot-only re-render jobs for r1124 (dirs carry no pass level: the pass comes
from the cells file that produced the cell).
Usage: mk_snap_jobs2.py <farm_root> <tko_root> <out_dir> <cells_file> [<cells_file> ...]
"""
import glob, json, os, sys
import numpy as np
L_TASK = {"pour_liquid_into_cup": 400, "fold_clothes": 500}


def _suffix_steps(cell_dir, attempt):
    """Authoritative suffix length: attempt<N>_episode.json["suffix_steps"],
    else max rows over suffix_action_* arrays (never a prefix_state_* array)."""
    ep = os.path.join(cell_dir, f"attempt{attempt}_episode.json")
    try:
        import json as _j
        n = int(_j.load(open(ep)).get("suffix_steps") or 0)
        if n > 0:
            return n
    except Exception:
        pass
    f = os.path.join(cell_dir, f"attempt{attempt}_suffix.npz")
    try:
        with np.load(f, allow_pickle=False) as z:
            return int(max([z[k].shape[0] for k in z.files
                            if k.startswith("suffix_action_") and z[k].ndim == 2] or [0]))
    except Exception:
        return 0


def main():
    farm, tko, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    jobs = []
    for cf in sys.argv[4:]:
        _b = os.path.basename(cf)
        task = next((k for k in L_TASK if k in _b), None)
        assert task, _b
        for line in open(cf):
            p = [x for x in line.rstrip("\n").split("\t") if x != ""]
            if len(p) < 7:
                continue
            sel, lay, t, traj, obj, step, pas = int(p[0]), int(p[1]), float(p[2]), p[3], p[4], int(p[5]), p[6]
            d = os.path.join(tko, task, f"selector{sel}", f"layout{lay}", "t%g" % t)
            atts = []
            for f in glob.glob(os.path.join(d, "attempt*_objstate_takeover.npz")):
                n = int(os.path.basename(f).split("_")[0].replace("attempt", ""))
                suf = os.path.join(d, f"attempt{n}_suffix.npz")
                if os.path.exists(suf) and os.path.getsize(suf) > 0 and os.path.getsize(f) > 0:
                    atts.append((n, f, suf))
            if not atts:
                print("SKIP (no npz+suffix)", task, sel, lay, t)
                continue
            # the scene's fluid/garment instance counter increments per scene build in a
            # process, so attempt<K> names differ from a fresh re-render process; attempt 1
            # is the one a single-build re-render reproduces -> always prefer the lowest K.
            n, snap, suf = sorted(atts)[0]
            with np.load(snap, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
            anchor = int(meta.get("anchor_step", 0))
            farm_ep = os.path.join(farm, pas, task, f"selector{sel}", f"layout{lay}")
            stem = f"{pas}_{task}_s{sel}_l{lay}_t{'%g' % t}_a{n}"
            cells = os.path.join(out, stem + ".cells")
            open(cells, "w").write("\t".join([str(sel), str(lay), "%g" % t,
                                              os.path.join(farm_ep, "traj.npz"), snap,
                                              str(int(meta["switch_step"])), pas]) + "\n")
            man = os.path.join(out, stem + ".manifest.json")
            json.dump([{"policy": "wallx", "pass": pas, "task": task, "selector": sel,
                        "layout": lay, "t": t, "attempt": n, "npz": suf, "objstate": snap,
                        "switch_step": int(meta["switch_step"]), "anchor_step": anchor,
                        "suffix_steps": _suffix_steps(d, n),
                        "L": L_TASK[task], "rel": os.path.relpath(d, tko)}],
                      open(man, "w"), indent=1)
            jobs.append({"stem": stem, "task": task, "L": L_TASK[task], "cells": cells,
                         "manifest": man, "snap": snap, "suffix": suf, "attempt": n,
                         "switch_step": int(meta["switch_step"]), "anchor_step": anchor,
                         "n_frames": int(meta.get("n_frames", 0)), "tko_dir": d,
                         "recorded_mp4": d})
            print(f"{stem:<46} att={n} sw={meta['switch_step']} anchor={anchor} frames={meta.get('n_frames')}")
    json.dump(jobs, open(os.path.join(out, "jobs.json"), "w"), indent=1)
    print("jobs:", len(jobs))


if __name__ == "__main__":
    main()

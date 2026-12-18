#!/usr/bin/env python3
"""Rebuild fold takeover lanes: full best-of-3 for the still-unverdicted blocked
cells, restore-only (capture + valid status) for the new/present cells.

A cell that already has a completed attempt with a real verdict is skipped: its
capture is on disk and its verdict is known.
"""
import glob
import json
import os
import sys

FIX = "/mnt/public/hhx/Sim/v2/_r1124_fix"
TKO = "/mnt/public/hhx/Sim/v2/farm_r1124/tko/fold_clothes"
NLANES = 4


def verdict_done(d):
    for f in sorted(glob.glob(os.path.join(d, "attempt*_episode.json"))):
        try:
            e = json.load(open(f))
        except Exception:
            continue
        v = (e.get("real_verdict") or {}).get("verdict")
        if v is not None:
            return v
    return None


rows = []
for line in open(os.path.join(FIX, "foldplan", "fold_all7.cells")):
    p = [x for x in line.rstrip("\n").split("\t") if x != ""]
    if len(p) < 7:
        continue
    sel, lay, t = int(p[0]), int(p[1]), float(p[2])
    d = os.path.join(TKO, "selector%d" % sel, "layout%d" % lay, "t%g" % t)
    npz = bool(glob.glob(os.path.join(d, "attempt*_objstate_takeover.npz")))
    v = verdict_done(d)
    if v is not None:
        rows.append({"sel": sel, "lay": lay, "t": t, "traj": p[3], "obj": p[4],
                     "step": int(p[5]), "mode": "skip", "why": "verdict=%s" % v})
    elif not npz and os.path.exists(os.path.join(d, "best_of_3.json")):
        rows.append({"sel": sel, "lay": lay, "t": t, "traj": p[3], "obj": p[4],
                     "step": int(p[5]), "mode": "full", "why": "blocked (was restore_failed)"})
    elif not npz:
        # never attempted: capture + instrument validation only (restore-only scan,
        # no expert rollout) -- a full best-of-3 for all 20 needs ~4 GPU-h
        rows.append({"sel": sel, "lay": lay, "t": t, "traj": p[3], "obj": p[4],
                     "step": int(p[5]), "mode": "ro", "why": "never attempted"})
    else:
        rows.append({"sel": sel, "lay": lay, "t": t, "traj": p[3], "obj": p[4],
                     "step": int(p[5]), "mode": "ro", "why": "capture present, needs verdict"})

full = [r for r in rows if r["mode"] == "full"]
ro = [r for r in rows if r["mode"] == "ro"]
skip = [r for r in rows if r["mode"] == "skip"]
print("full(best-of-3):", len(full), " restore-only:", len(ro), " skipped:", len(skip))
for r in skip:
    print("  skip s%d l%d t%g %s" % (r["sel"], r["lay"], r["t"], r["why"]))
lanes = [[] for _ in range(NLANES)]
for i, r in enumerate(full):          # full cells spread over all lanes first
    lanes[i % NLANES].append(r)
for i, r in enumerate(ro):            # then restore-only cells, same rotation
    lanes[(i + len(full)) % NLANES].append(r)
out = os.path.join(FIX, "foldplan2")
os.makedirs(out, exist_ok=True)
for i, L in enumerate(lanes):
    fn = os.path.join(out, "t%d.cells" % i)
    with open(fn, "w") as f:
        for r in L:
            f.write("\t".join([str(r["sel"]), str(r["lay"]), "%.6f" % r["t"], r["traj"],
                               r["obj"], str(r["step"]), r["mode"]]) + "\n")
    nf = sum(1 for r in L if r["mode"] == "full")
    print("lane%d: %d cells (%d full, %d ro) -> %s" % (i, len(L), nf, len(L) - nf, fn))

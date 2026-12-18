#!/usr/bin/env python3
"""Build fork-matrix cells for existing pi0.5 failure seeds: several T per seed.

Usage: gen_fork_cells.py <task> [n_seeds] [T list comma]
Selects the first n_seeds farm_sync failure trajs (sorted by selector/layout) and
emits rows: selector<TAB>layout<TAB>T<TAB>traj for every T (default excludes 0.5).
"""
import glob, json, os, re, sys

M = "/mnt/public/hhx/Sim/v2/takeover_wallx"
SYNC = "/mnt/public/hhx/Sim/v2/farm_sync"
task = sys.argv[1]
n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 8
Ts = [float(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["0.2", "0.35", "0.65", "0.8"])]

trajs = []
for p in glob.glob(os.path.join(SYNC, "**", "traj.npz"), recursive=True):
    if f"/{task}/" not in p:
        continue
    m = re.search(r"selector(\d+)/layout(\d+)/", p)
    if not m:
        continue
    ep = os.path.join(os.path.dirname(p), "episode.json")
    fail = True
    if os.path.exists(ep):
        try:
            fail = not bool(json.load(open(ep)).get("success"))
        except Exception:
            pass
    if fail:
        trajs.append((int(m.group(1)), int(m.group(2)), p))
trajs.sort()
sel = trajs[:n_seeds]
out = os.path.join(M, f"cells_{task}_fork.txt")
with open(out, "w") as f:
    for s, l, p in sel:
        for T in Ts:
            f.write(f"{s}\t{l}\t{T:g}\t{p}\n")
print(f"[fork] task={task} failure_trajs={len(trajs)} seeds_used={len(sel)} Ts={Ts} cells={len(sel)*len(Ts)} -> {out}")

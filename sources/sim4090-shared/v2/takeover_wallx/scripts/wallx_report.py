#!/usr/bin/env python3
"""WallX expert-line status: t0/t0.5/fork counts, S(T) table, pairing coverage."""
import glob, json, os, re
M = "/mnt/public/hhx/Sim/v2/takeover_wallx"
SYNC = "/mnt/public/hhx/Sim/v2/farm_sync"
tasks = ["fold_clothes", "pour_liquid_into_cup"]

def cells(d):
    out = {}
    for b in glob.glob(os.path.join(d, "selector*", "layout*", "t*", "best_of_3.json")):
        try: x = json.load(open(b))
        except Exception: continue
        out[(int(x["selector"]), int(x["layout"]), str(x["t"]))] = x
    return out

def farm_fail(task):
    fails = set()
    for ep in glob.glob(os.path.join(SYNC, "**", "episode.json"), recursive=True):
        if f"/{task}/" not in ep: continue
        m = re.search(r"selector(\d+)/layout(\d+)/", ep)
        if not m: continue
        try:
            if not json.load(open(ep)).get("success", False):
                fails.add((int(m.group(1)), int(m.group(2))))
        except Exception: pass
    return fails

for task in tasks:
    c = cells(os.path.join(M, task))
    ff = farm_fail(task)
    byT = {}
    for (s, l, t), x in c.items():
        byT.setdefault(t, [0, 0])
        ok = bool(x.get("success"))
        byT[t][0 if ok else 1] += 1
    t0_ok = {k[:2] for k, x in c.items() if k[2] in ("0", "0.0") and x.get("success")}
    t05_ok = {k[:2] for k, x in c.items() if k[2] in ("0.5",) and x.get("success")}
    paired = len(ff & t0_ok & t05_ok)
    print(f"\n== {task}: cells={len(c)} farm_fail_seeds={len(ff)} "
          f"t0_success={len(t0_ok)} t0.5_success={len(t05_ok)} "
          f"paired(t0&t0.5&failseed)={paired}")
    print("   S(T) table:", {t: f"{a}/{a+b}" for t, (a, b) in sorted(byT.items(), key=lambda kv: float(kv[0]))})
    if ff:
        print("   fail seeds:", sorted(ff))
        print("   t0 covers:", sorted({f"s{s}l{l}" for s, l in (ff & t0_ok)}),
              "| t0.5 covers:", sorted({f"s{s}l{l}" for s, l in (ff & t05_ok)}))

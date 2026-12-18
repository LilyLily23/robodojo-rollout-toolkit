#!/usr/bin/env python3
"""Summarize WallX t=0/t=0.5 production progress from cell artifacts."""
import glob, json, os, sys
M = "/mnt/public/hhx/Sim/v2/takeover_wallx"
tasks = sys.argv[1:] or ["fold_clothes", "pour_liquid_into_cup"]
for task in tasks:
    cells = glob.glob(os.path.join(M, task, "selector*", "layout*", "t*", "best_of_3.json"))
    succ = fail = 0; acts = []; walls = []; infers = []; nsuc_by_t = {}
    for c in cells:
        try: d = json.load(open(c))
        except Exception: continue
        t = str(d.get("t")); nsuc_by_t.setdefault(t, [0, 0])
        if d.get("success"): succ += 1; nsuc_by_t[t][0] += 1
        else: fail += 1; nsuc_by_t[t][1] += 1
        ep = os.path.join(os.path.dirname(c), "attempt1_episode.json")
        if os.path.exists(ep):
            try:
                e = json.load(open(ep))
                if e.get("wall_s"): walls.append(e["wall_s"])
                if e.get("infer_ms_mean"): infers.append(e["infer_ms_mean"])
                if e.get("suffix_steps"): acts.append(e["suffix_steps"])
            except Exception: pass
    def avg(x): return round(sum(x)/len(x), 1) if x else None
    print(f"[{task}] cells={len(cells)} success={succ} fail={fail} "
          f"avg_wall_s={avg(walls)} avg_infer_ms={avg(infers)} avg_steps={avg(acts)} "
          f"by_t={ {k: tuple(v) for k, v in sorted(nsuc_by_t.items())} }")

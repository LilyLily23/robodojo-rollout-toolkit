#!/usr/bin/env python3
"""Per-task table: T -> cells, b3 success, attempt1 success, avg wall; T* estimate."""
import glob, json, os
M = "/mnt/public/hhx/Sim/v2/takeover_wallx"
for task in ["fold_clothes", "pour_liquid_into_cup"]:
    byT = {}
    for b in sorted(glob.glob(os.path.join(M, task, "selector*", "layout*", "t*", "best_of_3.json"))):
        try: d = json.load(open(b))
        except Exception: continue
        t = float(d.get("t", 0.0))
        ep = os.path.join(os.path.dirname(b), "attempt1_episode.json")
        a1 = wall = None
        if os.path.exists(ep):
            try:
                e = json.load(open(ep)); a1 = e.get("success"); wall = e.get("wall_s")
            except Exception: pass
        if a1 is None:
            for o in d.get("attempt_outcomes", []):
                if o.get("attempt") == 1: a1 = o.get("success")
        byT.setdefault(t, []).append((bool(d.get("success")), bool(a1), wall))
    print("== %s" % task)
    tstar = None
    for t in sorted(byT):
        v = byT[t]; n = len(v)
        ok = sum(1 for x in v if x[0]); a1 = sum(1 for x in v if x[1])
        walls = [x[2] for x in v if x[2]]
        aw = round(sum(walls)/len(walls)) if walls else None
        print("  T=%-5g cells=%-3d b3=%d/%d (%.0f%%) attempt1=%d/%d (%.0f%%) avg_wall=%ss" %
              (t, n, ok, n, 100.0*ok/n, a1, n, 100.0*a1/n, aw))
        if n >= 2 and ok*1.0/n >= 0.8: tstar = t
    print("  T* (latest T with b3>=80%%, n>=2) = %s" % (tstar if tstar is not None else "n/a"))
    print()

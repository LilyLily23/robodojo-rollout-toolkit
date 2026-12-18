#!/usr/bin/env python3
"""Aggregate the r1124 two-round pipeline: farm, takeovers, captures, costs."""
import glob, json, os, statistics as st, collections, sys
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/mnt/public/hhx/Sim/v2/farm_r1124"
out = {}

# ---------------- farm ----------------
farm = []
for f in glob.glob(os.path.join(ROOT, "*", "*", "selector*", "layout*", "episode.json")):
    p = f.split("/")
    try:
        e = json.load(open(f))
    except Exception:
        continue
    rv = (e.get("real_verdict") or {}).get("verdict")
    farm.append({"pass": p[-5], "task": p[-4], "sel": int(p[-3].replace("selector", "")),
                 "lay": int(p[-2].replace("layout", "")), "verdict": rv,
                 "fake": e.get("success"), "steps": e.get("steps"), "wall": e.get("wall_s")})
by = collections.Counter((x["pass"], x["task"], x["verdict"]) for x in farm)
walls = [x["wall"] for x in farm if x["wall"]]
out["farm"] = {"n": len(farm), "by_pass_task": {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in sorted(by.items())},
               "wall_mean_s": round(st.mean(walls), 1) if walls else None,
               "wall_median_s": round(st.median(walls), 1) if walls else None,
               "npz_mean_mb": None}

sizes = [os.path.getsize(f) / 1e6 for f in glob.glob(os.path.join(ROOT, "*", "*", "selector*", "layout*", "objstate.npz"))]
if sizes:
    out["farm"]["npz_mean_mb"] = round(st.mean(sizes), 2)
    out["farm"]["npz_n"] = len(sizes)

# ---------------- takeovers ----------------
cells = []
for d in glob.glob(os.path.join(ROOT, "tko", "*", "selector*", "layout*", "t*")):
    caps = sorted(glob.glob(os.path.join(d, "attempt*_objstate_takeover.npz")))
    best = os.path.join(d, "best_of_3.json")
    b = json.load(open(best)) if os.path.exists(best) else {}
    eps = sorted(glob.glob(os.path.join(d, "attempt*_episode.json")))
    ep = json.load(open(eps[-1])) if eps else {}
    checks = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "attempt*_capture_checks.json")))]
    chk = checks[-1] if checks else {}
    chk = chk.get("summary") or chk
    cells.append({"dir": os.path.relpath(d, ROOT), "n_cap": len(caps),
                  "cap_bytes": [os.path.getsize(c) for c in caps],
                  "best_attempts": b.get("attempts"), "fake_success": b.get("success"),
                  "real": (b.get("real_verdict") or {}).get("verdict"),
                  "real_success": b.get("real_success"),
                  "suffix_steps": ep.get("suffix_steps"), "wall": ep.get("wall_s"),
                  "sw": ep.get("switch_step"), "L": ep.get("L"),
                  "has_velocities": chk.get("has_velocities"),
                  "has_isosurface": chk.get("has_isosurface"),
                  "n_particles": chk.get("n_particles"), "n_fluid": chk.get("n_fluid"),
                  "n_rigid": chk.get("n_rigid")})
out["tko"] = {
    "cells": len(cells),
    "capture_state_present": sum(1 for c in cells if c["n_cap"] > 0),
    "capture_state_absent": sum(1 for c in cells if c["n_cap"] == 0),
    "captures_total": sum(c["n_cap"] for c in cells),
    "npz_mean_mb": round(st.mean([b / 1e6 for c in cells for b in c["cap_bytes"]]), 2) if any(c["cap_bytes"] for c in cells) else None,
    "npz_max_mb": round(max([b for c in cells for b in c["cap_bytes"]]) / 1e6, 2) if any(c["cap_bytes"] for c in cells) else None,
    "has_velocities_true": sum(1 for c in cells if c["has_velocities"]),
    "has_isosurface_true": sum(1 for c in cells if c["has_isosurface"]),
    "real_verdicts": dict(collections.Counter(str(c["real"]) for c in cells)),
    "fake_success_true": sum(1 for c in cells if c["fake_success"]),
    "attempts_hist": dict(collections.Counter(str(c["best_attempts"]) for c in cells)),
    "wall_mean_s": round(st.mean([c["wall"] for c in cells if c["wall"]]), 1) if any(c["wall"] for c in cells) else None,
    "wall_median_s": round(st.median([c["wall"] for c in cells if c["wall"]]), 1) if any(c["wall"] for c in cells) else None,
    "suffix_steps_mean": round(st.mean([c["suffix_steps"] for c in cells if c["suffix_steps"]]), 0) if any(c["suffix_steps"] for c in cells) else None,
    "cells_detail": cells,
}
json.dump(out, open(os.path.join(ROOT, "aggregate.json"), "w"), indent=1)
print(json.dumps({k: (v if k != "tko" else {kk: vv for kk, vv in v.items() if kk != "cells_detail"}) for k, v in out.items()}, indent=1))

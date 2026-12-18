#!/usr/bin/env python3
"""Detailed post-export status of the 38 wallx_fix seeds.

For each seed we know the raw fix outcome (from wallx_fix_report categories) and we
check the dataset row group (task, traj_md5, arm, T=0.5):
  * does an arm4 row exist with video_ok=true & n_frames==suffix_steps?
  * which row is preferred, and is that preferred row video_ok?
  * for seeds that failed again, does a usable d2neg row exist (media ok)?
"""
import glob
import json
import os

D = "/mnt/public/hhx/Sim/v2/dagger_v1"
FIX = D + "/wallx_fix/fold_clothes"
IDX = D + "/dataset_v1/index.jsonl"

rows = []
for line in open(IDX):
    try:
        rows.append(json.loads(line))
    except Exception:
        pass


def good(r):
    return bool(r.get("video_ok")) and r.get("n_frames") == r.get("suffix_steps")


out = {}
for b in sorted(glob.glob(FIX + "/selector*/layout*/t0.5/best_of_3.json")):
    cell = os.path.dirname(b)
    sel = int(cell.split("/selector")[-1].split("/")[0])
    lay = int(cell.split("/layout")[-1].split("/")[0])
    m = json.load(open(b))
    md5 = m.get("traj_md5")
    succ = bool(m.get("success"))
    cand = [r for r in rows if r.get("traj_md5") == md5 and abs(float(r.get("T_over_L") or 0) - 0.5) < 1e-6]
    arm4 = [r for r in cand if r.get("arm") == "arm4"]
    d2 = [r for r in cand if r.get("arm") != "arm4" and (r.get("tier") == "neg" or r.get("arm") == "D2-NEG")]
    pref = next((r for r in arm4 if r.get("preferred")), None)
    out[(sel, lay)] = {
        "raw_success": succ,
        "arm4_rows": len(arm4),
        "arm4_good": len([r for r in arm4 if good(r)]),
        "pref_path": (pref or {}).get("path"),
        "pref_good": good(pref) if pref else None,
        "pref_is_new": "_w_fx" in ((pref or {}).get("path") or ""),
        "d2_rows": len(d2),
        "d2_good": len([r for r in d2 if good(r)]),
        "d2_pref_path": (next((r for r in d2 if r.get("preferred")), {}) or {}).get("path"),
    }

c = {"recovered_ok": 0, "recovered_bad": 0, "new_ok": 0, "new_bad": 0,
     "d2_ok": 0, "d2_bad": 0, "pref_new": 0, "pref_old_good": 0, "pref_bad": 0}
for k, v in sorted(out.items()):
    if v["raw_success"]:
        if v["arm4_good"] and (v["pref_good"] or v["pref_path"] is None):
            ok = True
        else:
            ok = False
        if v["pref_is_new"]:
            c["pref_new"] += 1
        elif v["pref_good"]:
            c["pref_old_good"] += 1
        else:
            c["pref_bad"] += 1
        if ok:
            c["recovered_ok"] += 1 if v["pref_path"] else 0
    else:
        if v["d2_good"]:
            c["d2_ok"] += 1
        else:
            c["d2_bad"] += 1

print("== per seed ==")
for (sel, lay), v in sorted(out.items()):
    print("s%-2d_l%-3d succ=%-5s arm4rows=%d arm4good=%d pref=%-28s pref_good=%-5s d2rows=%d d2good=%d"
          % (sel, lay, v["raw_success"], v["arm4_rows"], v["arm4_good"],
             (v["pref_path"] or "-")[-28:], str(v["pref_good"]), v["d2_rows"], v["d2_good"]))
print("\n== summary ==")
print("pref on NEW _w_fx :", c["pref_new"])
print("pref on OLD but video_ok :", c["pref_old_good"])
print("pref NOT video_ok :", c["pref_bad"])
print("failed seeds with usable d2neg:", c["d2_ok"], " bad:", c["d2_bad"])
arm4_rows_total = sum(v["arm4_rows"] for v in out.values())
arm4_good_total = sum(1 for v in out.values() if v["arm4_good"])
print("seeds with >=1 good arm4 row:", arm4_good_total, "/", len(out))

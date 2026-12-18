#!/usr/bin/env python3
"""Verify wallx_fix samples after export: does `preferred` land on the NEW video_ok sample?

Classification per fix seed (dataset row group = task, traj_md5, arm4, T=0.5):
  A  preferred = new (_w_fx) sample with video_ok=true      -> recovery VALID
  B  preferred = old/broken row while a good new sample exists -> recovery INVALID (tiebreak failed)
  C  group has only one row (no competition), video_ok      -> neutral / no-op
  D  no dataset row yet (not exported / export pending)
  E  group exists but no video_ok row                       -> still broken
Also reports wallx_fix completion (cells done / pending) so final numbers are never
reported from a partial run.
"""
import glob
import json
import os

D = "/mnt/public/hhx/Sim/v2/dagger_v1"
FIX = D + "/wallx_fix/fold_clothes"
CELLS = D + "/wallx/cells_fold_t05_fix40.txt"
IDX = D + "/dataset_v1/index.jsonl"
NEW_MARK = "_w_fx"

rows = {}
if os.path.exists(IDX):
    for line in open(IDX):
        try:
            r = json.loads(line)
        except Exception:
            continue
        md5 = r.get("traj_md5")
        if not md5:
            continue
        rows.setdefault(md5, []).append(r)

seeds = {}
for b in sorted(glob.glob(FIX + "/selector*/layout*/t0.5/best_of_3.json")):
    cell = os.path.dirname(b)
    sel = int(cell.split("/selector")[-1].split("/")[0])
    lay = int(cell.split("/layout")[-1].split("/")[0])
    try:
        m = json.load(open(b))
    except Exception:
        continue
    seeds[(sel, lay)] = {"md5": m.get("traj_md5"), "raw_ok": bool(m.get("success")),
                         "video_ok": m.get("video_ok")}

total_seeds = sum(1 for line in open(CELLS) if line.strip())
done = len(seeds)
pending = total_seeds - done
print("wallx_fix completion: %d/%d (pending %d)" % (done, total_seeds, pending))

cls = {"A": [], "B": [], "C": [], "D": [], "E": []}
for (sel, lay), s in sorted(seeds.items()):
    md5 = s["md5"]
    cand = [r for r in rows.get(md5, [])
            if r.get("arm") == "arm4" and abs(float(r.get("T_over_L") or 0) - 0.5) < 1e-6]
    if not cand:
        cls["D"].append((sel, lay, "no_row"))
        continue
    good = [r for r in cand if r.get("video_ok") and r.get("n_frames") == r.get("suffix_steps")]
    pref = [r for r in cand if r.get("preferred")]
    pref = pref[0] if pref else None
    pref_path = (pref or {}).get("path", "")
    pref_is_new = NEW_MARK in pref_path
    if pref is not None and pref_is_new and pref.get("video_ok"):
        cls["A"].append((sel, lay, pref_path))
    elif good and not pref_is_new:
        # a good new sample exists but preferred went elsewhere
        cls["B"].append((sel, lay, pref_path))
    elif len(cand) == 1:
        cls["C"].append((sel, lay, pref_path))
    elif not good:
        cls["E"].append((sel, lay, pref_path))
    else:
        cls["B"].append((sel, lay, pref_path))

print("\nA preferred=new+video_ok : %d" % len(cls["A"]))
print("B preferred=elsewhere    : %d  <-- MUST be 0, otherwise tiebreak failed" % len(cls["B"]))
print("C single row (no contest): %d" % len(cls["C"]))
print("D not exported yet       : %d" % len(cls["D"]))
print("E no video_ok row        : %d" % len(cls["E"]))
for k in ("B", "D", "E"):
    for item in cls[k][:8]:
        print("  %s: s%d_l%d %s" % (k, item[0], item[1], item[2]))
print("\nVERDICT:", "PASS" if (pending == 0 and not cls["B"] and not cls["D"] and not cls["E"]) else "CHECK")

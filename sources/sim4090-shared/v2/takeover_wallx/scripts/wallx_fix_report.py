#!/usr/bin/env python3
"""wallx_fix recovery report (v4): media lives under rd_media_dagger/wallx_fix, not the cell dir."""
import glob
import json
import os
import subprocess

D = "/mnt/public/hhx/Sim/v2/dagger_v1"
FIX = D + "/wallx_fix/fold_clothes"
MED = "/mnt/public/hhx/Sim/rd_media_dagger/wallx_fix/fold_clothes"
CELLS = D + "/wallx/cells_fold_t05_fix40.txt"
DETAIL = D + "/wallx/MEDIA_AUDIT_detail.json"

seeds = {}
for line in open(CELLS):
    p = line.rstrip("\n").split("\t")
    if len(p) >= 3:
        seeds[(int(p[0]), int(p[1]))] = True

orig_ok = set()
for key in ("missing", "partial"):
    for e in json.load(open(DETAIL))[key]:
        if e["t"] != "t0.5":
            continue
        parts = e["rel"].split("/")
        if e.get("arm4_ok"):
            orig_ok.add((int(parts[1].replace("selector", "")), int(parts[2].replace("layout", ""))))

CAMS = ("head", "left_wrist", "right_wrist")


def nframes(path):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=120,
        ).stdout.strip()
        return int(out) if out.isdigit() else None
    except Exception:
        return None


def check_videos(rel, attempt):
    cell_dir = os.path.join(MED, rel)
    ep = os.path.join(FIX, rel, "attempt%d_episode.json" % attempt)
    steps = None
    if os.path.exists(ep):
        try:
            steps = json.load(open(ep)).get("steps")
        except Exception:
            pass
    want = (steps + 1) if steps else None
    got = {}
    for cam in CAMS:
        fs = glob.glob(os.path.join(cell_dir, "attempt%d_cam_%s_*.mp4" % (attempt, cam)))
        got[cam] = nframes(fs[0]) if fs else None
    ok = want is not None and all(got.get(c) == want for c in CAMS)
    return ok, {"want": want, "got": got, "steps": steps}


def main():
    stats = {"seeds": len(seeds), "orig_arm4_broken": 0, "orig_fail": 0,
             "arm4_recovered": 0, "arm4_NEW": 0, "d2neg_new": 0,
             "video_frame_bad": 0, "still_no_media": 0, "not_run": 0}
    rows = []
    for (sel, lay) in sorted(seeds):
        was_broken = (sel, lay) in orig_ok
        stats["orig_arm4_broken" if was_broken else "orig_fail"] += 1
        rel = "selector%d/layout%d/t0.5" % (sel, lay)
        b = os.path.join(FIX, rel, "best_of_3.json")
        if not os.path.exists(b):
            stats["not_run"] += 1
            rows.append((sel, lay, "not_run", "-", "-"))
            continue
        d = json.load(open(b))
        succ = bool(d.get("success"))
        outcomes = d.get("attempt_outcomes") or []
        attempt = 1
        for o in outcomes:
            if o.get("success"):
                attempt = int(o.get("attempt", 1))
                break
        ok, det = check_videos(rel, attempt)
        kind = "was_broken" if was_broken else "was_fail"
        if ok and succ:
            if was_broken:
                stats["arm4_recovered"] += 1
                rows.append((sel, lay, "arm4_recovered", "video_ok", kind))
            else:
                stats["arm4_NEW"] += 1
                rows.append((sel, lay, "arm4_NEW", "video_ok", kind))
        elif succ and not ok:
            stats["video_frame_bad"] += 1
            rows.append((sel, lay, "arm4_video_bad", "want=%s got=%s" % (det["want"], det["got"]), kind))
        else:
            if ok:
                stats["d2neg_new"] += 1
                rows.append((sel, lay, "d2neg_new", "video_ok", kind))
            else:
                stats["still_no_media"] += 1
                rows.append((sel, lay, "fail_media_bad", "want=%s got=%s" % (det["want"], det["got"]), kind))
    print("=== wallx_fix recovery (raw invariant: frames == steps+1) ===")
    for k, v in stats.items():
        print("  %-18s %s" % (k, v))
    print("  -> fold arm4 delta = %d (recovered %d + NEW %d); new usable D2-NEG = %d"
          % (stats["arm4_recovered"] + stats["arm4_NEW"], stats["arm4_recovered"],
             stats["arm4_NEW"], stats["d2neg_new"]))
    print("  frame-check pass rate = %d/%d" % (stats["arm4_recovered"] + stats["arm4_NEW"] + stats["d2neg_new"],
                                               stats["seeds"]))
    print("--- per seed ---")
    for r in rows:
        print("  s%d_l%d %-18s %-26s %s" % r)


if __name__ == "__main__":
    main()

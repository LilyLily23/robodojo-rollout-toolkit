import glob
import json
import os

TASK_TXT = "Build a tower using the wooden blocks and wooden boards."
BASE = "/mnt/public/_flora_scratch/farm_media/r10_bt"
IDS = [l.strip() for l in open("/root/flora_work/bt_r10_fail_ids.txt") if l.strip()]

rows = []
missing = []
for tid in IDS:
    m = tid.split("_s")[-1]
    sel, lay = int(m.split("_l")[0]), int(m.split("_l")[-1])
    cams = {}
    for cam in ("left_wrist", "head", "right_wrist"):
        g = sorted(glob.glob(os.path.join(BASE, "selector%d/layout%d/rollout_cam_%s_*.mp4" % (sel, lay, cam))))
        if g:
            cams[cam] = g[0]
    if len(cams) == 3:
        rows.append({"id": tid, "task": TASK_TXT,
                     "videos": [cams["left_wrist"], cams["head"], cams["right_wrist"]]})
    else:
        missing.append(tid)
print("ids:", len(IDS), "with videos:", len(rows), "missing:", len(missing), missing[:6])
for i in range(0, len(rows), 40):
    b = rows[i:i + 40]
    out = "/root/flora_work/jobs_bt_r10_b%d.jsonl" % (i // 40 + 1)
    with open(out, "w") as f:
        for r in b:
            f.write(json.dumps(r) + "\n")
    print("batch", i // 40 + 1, len(b), out)

#!/usr/bin/env python3
"""r2 bt 视频 -> FLORA jobs。"""
import glob, json, os
ROOT = "/root/flora_work"
MEDIA = "/mnt/public/_flora_scratch/farm_media/r2_bt"
TASK = "Build a tower using the wooden blocks and wooden boards."
ORDER = ("head", "left_wrist", "right_wrist")
jobs = []
cells = 0
for sel_dir in sorted(glob.glob(os.path.join(MEDIA, "selector*"))):
    sel = os.path.basename(sel_dir).replace("selector", "")
    for lay_dir in sorted(glob.glob(os.path.join(sel_dir, "layout*"))):
        lay = os.path.basename(lay_dir).replace("layout", "")
        cells += 1
        videos = []
        for cam in ORDER:
            hits = sorted(glob.glob(os.path.join(lay_dir, f"*cam_{cam}*.mp4")))
            if hits:
                videos.append(hits[0])
        if len(videos) == 3:
            jobs.append({"id": f"build_tower_r2_s{sel}_l{lay}", "task": TASK, "videos": videos})
print("cells:", cells, "jobs:", len(jobs))
jp = os.path.join(ROOT, "jobs_r2_bt.jsonl")
with open(jp, "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print("wrote", jp)

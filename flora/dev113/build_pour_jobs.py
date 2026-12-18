#!/usr/bin/env python3
"""build_pour_jobs.py — 从 r11/r12 pour 解包数据生成 FLORA jobs（只 fail 集，3 路相机）。"""
import glob
import json
import os

TASK = "Pour the liquid from the bottle into the cup."
ORDER = ("head", "left_wrist", "right_wrist")  # 与 putb jobs 采用的排序一致（left/head/right 亦可）
ROOT = "/root/flora_work"


def build(batch):
    media_root = f"{ROOT}/{batch}/{batch}_media"
    meta_root = f"{ROOT}/{batch}/{batch}_meta"
    jobs = []
    skipped = 0
    for meta in glob.glob(f"{meta_root}/**/episode.json", recursive=True):
        try:
            d = json.load(open(meta))
        except Exception:
            skipped += 1
            continue
        if d.get("success") is not False:
            continue
        # meta 路径: .../pour_liquid_into_cup_r11/selector0/layout5/episode.json
        rel = os.path.relpath(os.path.dirname(meta), meta_root)
        media_dir = os.path.join(media_root, rel)
        videos = []
        for cam in ORDER:
            cand = os.path.join(media_dir, f"rollout_cam_{cam}_fail.mp4")
            if os.path.exists(cand):
                videos.append(cand)
        if len(videos) != 3:
            skipped += 1
            continue
        task_dir = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(meta))))  # pour_liquid_into_cup_r11
        sel = os.path.basename(os.path.dirname(os.path.dirname(meta)))  # selector0
        lay = os.path.basename(os.path.dirname(meta))  # layout5
        jobs.append({"id": f"{task_dir}_{sel}_{lay}", "task": TASK, "videos": videos})
    out = f"{ROOT}/jobs_{batch}_fail.jsonl"
    with open(out, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{batch}: jobs={len(jobs)} skipped={skipped} -> {out}")
    return len(jobs)


for b in ("r11_pour", "r12_pour"):
    build(b)

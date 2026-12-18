import glob
import json
import os

TASK_TXT = "Pour the liquid from the bottle into the cup."
BASE = "/root/flora_work/r12_pour"
rows = []
missing = []
for p in glob.glob(os.path.join(BASE, "r12_pour_meta", "pour_liquid_into_cup_r12", "selector*", "layout*", "episode.json")):
    d = json.load(open(p))
    if d.get("success"):
        continue
    parts = p.split("/")
    sel = int(parts[-3].replace("selector", ""))
    lay = int(parts[-2].replace("layout", ""))
    dmp4 = os.path.join(BASE, "r12_pour_media", "pour_liquid_into_cup_r12", "selector%d/layout%d" % (sel, lay))
    cams = {}
    for cam in ("left_wrist", "head", "right_wrist"):
        g = sorted(glob.glob(os.path.join(dmp4, "rollout_cam_%s_*.mp4" % cam)))
        if g:
            cams[cam] = g[0]
    if len(cams) == 3:
        rows.append({"id": "pour_liquid_into_cup_r12_s%d_l%d" % (sel, lay), "task": TASK_TXT,
                     "videos": [cams["left_wrist"], cams["head"], cams["right_wrist"]]})
    else:
        missing.append((sel, lay))
print("candidates:", len(rows), "missing:", len(missing), missing[:6])
for i in range(0, len(rows), 40):
    b = rows[i:i + 40]
    out = "/root/flora_work/jobs_pour_r12_b%d.jsonl" % (i // 40 + 1)
    with open(out, "w") as f:
        for r in b:
            f.write(json.dumps(r) + "\n")
    print("batch", i // 40 + 1, len(b), out)

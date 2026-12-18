import glob
import json
import os

TASK_TXT = "Pour the liquid from the bottle into the cup."
BASE = "/mnt/public/_flora_scratch/farm_media/r11_pour"

eps = {}
for p in glob.glob("/mnt/public/hhx/Sim/v2/farm_sync/local_r11/pour_liquid_into_cup_r11/selector*/layout*/episode.json"):
    d = json.load(open(p))
    parts = p.split("/")
    sel = int(parts[-3].replace("selector", ""))
    lay = int(parts[-2].replace("layout", ""))
    if not d.get("success"):
        eps[(sel, lay)] = True

rows = []
missing = []
for (sel, lay) in sorted(eps):
    cams = {}
    for cam in ("left_wrist", "head", "right_wrist"):
        g = sorted(glob.glob(os.path.join(BASE, "selector%d/layout%d/rollout_cam_%s_*.mp4" % (sel, lay, cam))))
        if g:
            cams[cam] = g[0]
    if len(cams) == 3:
        rows.append({"id": "pour_liquid_into_cup_r11_s%d_l%d" % (sel, lay), "task": TASK_TXT,
                     "videos": [cams["left_wrist"], cams["head"], cams["right_wrist"]]})
    else:
        missing.append((sel, lay))
print("candidates:", len(eps), "with videos:", len(rows), "missing:", len(missing), missing[:6])
for i in range(0, len(rows), 40):
    b = rows[i:i + 40]
    out = "/root/flora_work/jobs_pour_r11_b%d.jsonl" % (i // 40 + 1)
    with open(out, "w") as f:
        for r in b:
            f.write(json.dumps(r) + "\n")
    print("batch", i // 40 + 1, len(b), out)

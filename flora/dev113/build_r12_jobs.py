import glob
import json
import os

TASK_TXT = "Pour the liquid from the bottle into the cup."
BASE = "/root/flora_work/r12_pour"
META = "/root/flora_work/r12_pour_meta"

meta_glob = os.path.join(META, "pour_liquid_into_cup_r12", "selector*", "layout*", "episode.json")
if not glob.glob(meta_glob):
    meta_glob = os.path.join(META, "selector*", "layout*", "episode.json")
rows = []
missing = []
for p in glob.glob(meta_glob):
    d = json.load(open(p))
    if d.get("success"):
        continue
    parts = p.split("/")
    sel = int(parts[-3].replace("selector", ""))
    lay = int(parts[-2].replace("layout", ""))
    cams = {}
    for cam in ("left_wrist", "head", "right_wrist"):
        pats = [os.path.join(BASE, "pour_liquid_into_cup_r12", "selector%d/layout%d" % (sel, lay), "rollout_cam_%s_*.mp4" % cam),
                os.path.join(BASE, "selector%d/layout%d" % (sel, lay), "rollout_cam_%s_*.mp4" % cam)]
        for pat in pats:
            g = sorted(glob.glob(pat))
            if g:
                cams[cam] = g[0]
                break
    if len(cams) == 3:
        rows.append({"id": "pour_liquid_into_cup_r12_s%d_l%d" % (sel, lay), "task": TASK_TXT,
                     "videos": [cams["left_wrist"], cams["head"], cams["right_wrist"]]})
    else:
        missing.append((sel, lay))
print("candidates:", len(rows), "missing videos:", len(missing), missing[:6])
for i in range(0, len(rows), 40):
    b = rows[i:i + 40]
    out = "/root/flora_work/jobs_pour_r12_b%d.jsonl" % (i // 40 + 1)
    with open(out, "w") as f:
        for r in b:
            f.write(json.dumps(r) + "\n")
    print("batch", i // 40 + 1, len(b), out)

import json
import os

TASK_TXT = "Pick up the bottles and throw them into the dustbin, using handover when needed."
rows = [l.rstrip("\n").split("\t") for l in open("/root/flora_work/putb_r45_videos.tsv") if l.strip()]
out = []
for r, sel, lay, a, b, c in rows:
    tid = "put_bottles_into_dustbin_%s_s%d_l%d" % (r, int(sel), int(lay))
    out.append({"id": tid, "task": TASK_TXT,
                "videos": [a.replace("/media/star/Work/Sim/data/", "/root/flora_work/media_r45/"),
                           b.replace("/media/star/Work/Sim/data/", "/root/flora_work/media_r45/"),
                           c.replace("/media/star/Work/Sim/data/", "/root/flora_work/media_r45/")]})
print("jobs:", len(out))
for i in range(0, len(out), 40):
    b = out[i:i + 40]
    fn = "/root/flora_work/jobs_putb_r45_b%d.jsonl" % (i // 40 + 1)
    with open(fn, "w") as f:
        for x in b:
            f.write(json.dumps(x) + "\n")
    print("batch", i // 40 + 1, len(b), fn)

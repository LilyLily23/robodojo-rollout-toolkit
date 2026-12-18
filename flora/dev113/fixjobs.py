import json, os
jobs=[json.loads(l) for l in open("/root/flora_work/flora_jobs_240.jsonl")]
for j in jobs:
    j["videos"]=[v for v in j["videos"] if os.path.exists(v)]
    j["id"]=j["id"].replace("/","_")
for i in range(2):
    part=jobs[i::2]
    with open(f"/root/flora_work/jobs_h{i}.jsonl","w") as f:
        for j in part: f.write(json.dumps(j,ensure_ascii=False)+"\n")
    print(f"half{i}: {len(part)} 条, 样例 id:", part[0]["id"])

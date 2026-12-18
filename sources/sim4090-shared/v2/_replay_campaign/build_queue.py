#!/usr/bin/env python3
"""Build the pour+fold replay queue and disjoint per-lane shards.

Priority: cells whose delivered meta.json does NOT yet carry
rerender.label == "regenerated_replay" come first (their current clip is the
old recipe / the original ghosted clip), then the already-regenerated ones.
"""
import csv, json, os, sys, collections

ROOT = "/mnt/public/hhx/Sim/delivery_20261118/data/arm4"
TASKS = ("pour_liquid_into_cup", "fold_clothes")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/mnt/public/hhx/Sim/v2/_replay_campaign"
NLANES = int(sys.argv[2]) if len(sys.argv) > 2 else 13

rows = list(csv.DictReader(open(os.path.join(ROOT, "MANIFEST.tsv")), delimiter="\t"))
sel = [r for r in rows if r["task"] in TASKS]
assert len(sel) == 272, len(sel)

recs, problems = [], collections.Counter()
for r in sel:
    cell = os.path.join(ROOT, r["rel_dir"])
    a = int(r["success_attempt"])
    ep = json.load(open(os.path.join(cell, f"attempt{a}_episode.json")))
    obj = ep["restore_objstate"]
    ref = os.path.join(os.path.dirname(obj), "rollout_cam_head_fail.mp4")
    meta_p = os.path.join(cell, "meta.json")
    meta = json.load(open(meta_p)) if os.path.isfile(meta_p) else {}
    prev = meta.get("rerender") or {}
    ok = True
    for name, p in (("objstate", obj), ("suffix", os.path.join(cell, f"attempt{a}_suffix.npz")),
                    ("ref_video", ref), ("episode", os.path.join(cell, f"attempt{a}_episode.json"))):
        if not os.path.isfile(p):
            problems[name] += 1; ok = False
    if int(ep["switch_step"]) != int(r["switch_step"]):
        problems["switch_mismatch"] += 1; ok = False
    if not ep.get("success"):
        problems["ep_success_false"] += 1
    recs.append({
        "rel": r["rel_dir"], "task": r["task"], "pass": r["pass"], "policy": r["policy"],
        "L": int(r["task_L"]), "switch_step": int(ep["switch_step"]),
        "attempt": a, "suffix_steps": int(ep["suffix_steps"]),
        "anchor_step": int(ep["restore_report"]["anchor_plan"]["anchor_step"]),
        "already_regen": prev.get("label") == "regenerated_replay",
        "prev_recipe": prev.get("recipe"), "ready": ok,
    })

pend = [x for x in recs if x["ready"] and not x["already_regen"]]
done = [x for x in recs if x["ready"] and x["already_regen"]]
bad = [x for x in recs if not x["ready"]]
# stable interleave: pending first, then already-regenerated
ordered = pend + done
lanes = [[] for _ in range(NLANES)]
for i, x in enumerate(ordered):
    lanes[i % NLANES].append(x["rel"])

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "queue_all.txt"), "w") as fh:
    fh.write("\n".join(x["rel"] for x in ordered) + "\n")
with open(os.path.join(OUT, "queue_priority.txt"), "w") as fh:
    fh.write("\n".join(x["rel"] for x in pend) + "\n")
for i, lane in enumerate(lanes):
    with open(os.path.join(OUT, f"queue_lane{i:02d}.txt"), "w") as fh:
        fh.write("\n".join(lane) + "\n")
json.dump({"n": len(recs), "pending": len(pend), "already_regen": len(done), "not_ready": bad,
           "problems": dict(problems), "lanes": [len(l) for l in lanes],
           "anchor_minus_switch": dict(collections.Counter(x["anchor_step"] - x["switch_step"] for x in recs)),
           "task_pass": {f"{k[0]}|{k[1]}": v for k, v in
                         collections.Counter((x["task"], x["pass"]) for x in recs).items()},
           "suffix_steps_min": min(x["suffix_steps"] for x in recs),
           "suffix_steps_max": max(x["suffix_steps"] for x in recs)},
          open(os.path.join(OUT, "queue_stats.json"), "w"), indent=1)
print(json.dumps(json.load(open(os.path.join(OUT, "queue_stats.json"))), indent=1))
# disjointness assertion
allrel = [r for l in lanes for r in l]
assert len(allrel) == len(set(allrel)) == len(ordered), (len(allrel), len(set(allrel)))
print("DISJOINT OK", len(allrel))

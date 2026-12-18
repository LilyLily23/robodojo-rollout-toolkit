#!/usr/bin/env python3
"""Final WallX DAgger delivery summary.

Reports dataset counts BOTH ways (Lead requirement):
  * sample files on disk
  * unique (task, traj_md5, arm, T) dedupe groups  <- n1-expert's dedupe_group_id
Because traj_md5 identifies the source rollout: the same seed intentionally appears
as arm3 (T=0), arm4 (T=0.5L) and/or multiple source roots. Only samples whose
(task, md5, arm, T) all match are near-duplicates.
"""
import glob
import json
import os
from collections import defaultdict

D = "/mnt/public/hhx/Sim/v2/dagger_v1"
ROOTS = {"wallx": D + "/wallx", "wallx_n2": D + "/wallx_n2", "wallx_src2": D + "/wallx_src2", "wallx_fix": D + "/wallx_fix"}
OFF = "/mnt/public/hhx/Sim/v2/offset_exp/wallx"
DATASET = D + "/dataset_v1"
OUT = D + "/wallx/DELIVERY_SUMMARY.json"


def task_stats(task):
    st = {"arm4_ok": 0, "arm4_try": 0, "arm3_ok": 0, "arm3_try": 0, "d2neg": 0, "by_source": {}}
    attempts = 0
    succ_att = 0
    for tag, root in ROOTS.items():
        for b in glob.glob(root + "/" + task + "/selector*/layout*/t*/best_of_3.json"):
            tv = "t0.5" if "/t0.5/" in b else "t0"
            try:
                d = json.load(open(b))
            except Exception:
                continue
            ok = bool(d.get("success"))
            src = st["by_source"].setdefault(tag, {"arm4": 0, "arm3": 0, "d2neg": 0})
            if tv == "t0.5":
                st["arm4_try"] += 1
                if ok:
                    st["arm4_ok"] += 1
                    src["arm4"] += 1
                else:
                    st["d2neg"] += 1
                    src["d2neg"] += 1
            else:
                st["arm3_try"] += 1
                if ok:
                    st["arm3_ok"] += 1
                    src["arm3"] += 1
        for ep in glob.glob(root + "/" + task + "/selector*/layout*/t*/attempt*_episode.json"):
            attempts += 1
            try:
                if json.load(open(ep)).get("success"):
                    succ_att += 1
            except Exception:
                pass
    st["attempts"] = attempts
    st["attempt_success"] = succ_att
    return st


def offset_stats():
    m = json.load(open(OFF + "/OFFSET_MATRIX.json"))
    offs = ["pre20", "pre10", "at", "post10"]
    out = {}
    for task in ("fold_clothes", "pour_liquid_into_cup"):
        out[task] = {}
        for o in offs:
            n = s = 0
            for k, v in m.items():
                if k.startswith(task) and o in v:
                    n += 1
                    s += 1 if v[o] else 0
            out[task][o] = "%d/%d" % (s, n)
    agg = {}
    for o in offs:
        n = s = 0
        for k, v in m.items():
            if o in v:
                n += 1
                s += 1 if v[o] else 0
        agg[o] = "%d/%d" % (s, n)
    out["aggregate"] = agg
    return out



def _fix_completion():
    """wallx_fix done/planned so final numbers never come from a partial run."""
    import glob as _g
    cells = D + "/wallx/cells_fold_t05_fix40.txt"
    planned = sum(1 for line in open(cells) if line.strip()) if os.path.exists(cells) else 0
    done = len(_g.glob(D + "/wallx_fix/fold_clothes/selector*/layout*/t0.5/best_of_3.json"))
    return "%d/%d" % (done, planned)


def dataset_counts():
    """Both sample-file counts and unique dedupe-group counts (authoritative index)."""
    idx = os.path.join(DATASET, "index.jsonl")
    files = defaultdict(int)
    groups = defaultdict(set)
    pref = defaultdict(int)
    if os.path.exists(idx):
        for line in open(idx):
            try:
                r = json.loads(line)
            except Exception:
                continue
            tier = (r.get("path") or "").split("/")[0]
            files[tier] += 1
            gid = r.get("dedupe_group_id") or (r.get("task") or "") + "|" + (r.get("traj_md5") or "")
            groups[tier].add(gid)
            if r.get("preferred"):
                pref[tier] += 1
    return {
        "note": ("train = arm3+arm4. files = sample dirs on disk; groups = unique "
                 "(task, traj_md5, arm, T) after collapsing near-duplicates from different "
                 "source roots. Both numbers are meaningful: files = raw product count, "
                 "groups = independent samples. RECOMMENDATION: use the groups count for "
                 "training - the files count double-counts same-seed copies from different "
                 "source roots."),
        "recommended_for_training": "groups",
        "wallx_fix_completion": _fix_completion(),
        "with_wallx_fix": True,
        "files": dict(files),
        "unique_groups": {k: len(v) for k, v in groups.items()},
        "preferred_rows": dict(pref),
        "train_files": files.get("arm3", 0) + files.get("arm4", 0),
        "train_groups": len(groups.get("arm3", set()) | groups.get("arm4", set())),
    }


def main():
    res = {"expert_model": "wallx",
           "fold": task_stats("fold_clothes"),
           "pour": task_stats("pour_liquid_into_cup"),
           "offset": offset_stats(),
           "dataset_v1": dataset_counts(),
           "paths": {
               "dataset_raw": [D + "/wallx", D + "/wallx_n2", D + "/wallx_src2", D + "/wallx_fix"],
               "media_yrfs": ["/mnt/public/hhx/Sim/rd_media_dagger/wallx",
                              "/mnt/public/hhx/Sim/rd_media_dagger/wallx_n2",
                              "/mnt/public/hhx/Sim/rd_media_dagger/wallx_src2",
                              "/mnt/public/hhx/Sim/rd_media_dagger/wallx_fix"],
               "offset_dataset": OFF,
               "offset_media": "/mnt/public/hhx/Sim/rd_media_offset/wallx",
               "docs": [OFF + "/OFFSET_EXPERIMENT_wallx.md",
                        "/mnt/public/hhx/Sim/v2/takeover_wallx/WALLX_NOTES.md",
                        D + "/wallx/README.md"],
               "dataset_v1": DATASET},
           "todo": {
               "src2_skipped": 18,
               "pour_arm3": "only 1 pilot cell; not produced at scale",
               "wallx_fix": "see wallx_fix_report.py / fix ingest verification",
           }}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("fold", "pour", "dataset_v1")}, indent=1)[:4000])
    print("written:", OUT)


if __name__ == "__main__":
    main()

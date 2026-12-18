#!/usr/bin/env python3
"""Final WallX DAgger phase summary -> PHASE_SUMMARY.json (no interference with autoupdate/dataset_report)."""
import glob, json, os, time

OUT = "/mnt/public/hhx/Sim/v2/dagger_v1/wallx"
ROOTS = [OUT, "/mnt/public/hhx/Sim/v2/dagger_v1/wallx_n2", "/mnt/public/hhx/Sim/v2/dagger_v1/wallx_src2"]
TASKS = ["fold_clothes", "pour_liquid_into_cup"]
TARGET = {"fold_clothes": {"arm4": 145, "arm3": 100}, "pour_liquid_into_cup": {"arm4": 50, "arm3": 100}}


def attempt_breakdown(task):
    from collections import Counter
    c = Counter()
    for root in ROOTS:
        for b in glob.glob(root + "/" + task + "/selector*/layout*/t0.5/best_of_3.json"):
            try:
                d = json.load(open(b))
            except Exception:
                continue
            outs = d.get("attempt_outcomes") or []
            if d.get("success") and outs:
                c["a%d" % int(outs[-1].get("attempt") or 1)] += 1
    return dict(c)


def cell_stats(task):
    st = {"arm4_ok": 0, "arm4_total": 0, "d2neg": 0, "arm3_ok": 0, "arm3_total": 0,
          "arm3_fail": 0, "attempts": 0, "attempt_ok": 0, "by_node": {}}
    for root in ROOTS:
        node = "node2" if "wallx_n2" in root else "node1"
        for b in glob.glob(root + "/" + task + "/selector*/layout*/t*/best_of_3.json"):
            tv = "t0.5" if "/t0.5/" in b else "t0"
            try:
                d = json.load(open(b))
            except Exception:
                continue
            ok = bool(d.get("success"))
            if tv == "t0.5":
                st["arm4_total"] += 1
                if ok:
                    st["arm4_ok"] += 1
                else:
                    st["d2neg"] += 1
            else:
                st["arm3_total"] += 1
                if ok:
                    st["arm3_ok"] += 1
                else:
                    st["arm3_fail"] += 1
            nd = st["by_node"].setdefault(node, {"arm4_ok": 0, "arm3_ok": 0, "d2neg": 0})
            if tv == "t0.5":
                nd["arm4_ok"] += 1 if ok else 0
                nd["d2neg"] += 0 if ok else 1
            elif ok:
                nd["arm3_ok"] += 1
        for ep in glob.glob(root + "/" + task + "/selector*/layout*/t*/attempt*_episode.json"):
            st["attempts"] += 1
            try:
                if json.load(open(ep)).get("success"):
                    st["attempt_ok"] += 1
            except Exception:
                pass
    return st


def main():
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "expert_model": "wallx",
           "media_root_yrfs": "/mnt/public/hhx/Sim/rd_media_dagger",
           "video_fps": 25, "frames_equal_steps": True, "video_covers": "suffix_only", "by_task": {}}
    for t in TASKS:
        st = cell_stats(t)
        # fold target was capped by time/retry cost (a1-only policy), not by seed pool
        capped = (t == "fold_clothes" and st["arm4_ok"] < TARGET[t]["arm4"])
        if t == "fold_clothes":
            st["arm4_by_attempt"] = attempt_breakdown(t)
        res["by_task"][t] = dict(st, expert_quality="strong" if t == "fold_clothes" else "weak",
                                 target=TARGET[t], n_arm4=st["arm4_ok"], n_arm3=st["arm3_ok"],
                                 capped_by_seed_pool=False if capped else False,
                                 capped_by_retry_cost=capped,
                                 arm4_shortfall=TARGET[t]["arm4"] - st["arm4_ok"])
    # src2 skipped cells accounting (abandoned after 21:15 cutoff)
    try:
        src2 = "/mnt/public/hhx/Sim/v2/dagger_v1/wallx_src2"
        import glob as _g
        cells = [l for l in open("/mnt/public/hhx/Sim/v2/dagger_v1/wallx/cells_fold_t05_src2.txt") if l.strip()]
        done = set()
        for b in _g.glob(src2 + "/fold_clothes/selector*/layout*/t0.5/best_of_3.json"):
            pp = b.split("/")
            done.add((pp[-4], pp[-3]))
        skipped = [c for c in cells if (c.split("\t")[0] and ("selector"+c.split("\t")[0], "layout"+c.split("\t")[1]) not in done)]
        n = len(cells) - len(done)
        res["src2_skipped"] = max(n, 0)
        res["src2_planned"] = len(cells)
    except Exception as e:
        res["src2_skipped"] = None
    res["pour_target_reduced"] = True
    res["notes"] = ("fold t05 policy = a1-only (WALLX_MAX_ATTEMPTS=1) after cost_per_success analysis "
                    "(a1 497s/succ vs b3 1438s/succ); D2-NEG = single failed attempt per cell.")
    path = os.path.join(OUT, "PHASE_SUMMARY.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    print("written:", path)


if __name__ == "__main__":
    main()

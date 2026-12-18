#!/usr/bin/env python3
"""Generate arm4 cells for bt/mk/pour: all π0.5 failures with FLORA-native E, E-40 offset.

The user's 45% rule applies to the **final DAgger/arm4 dataset as a whole**, not per task:
  "如果挤在 0-0.2T，建议适当忽视部分 0-0.2T（在最后的 dagger rollout 占比不高于 45%）
   实在缺可以放宽到 0-0.2T 60%"
So: collect every recoverable cell per task, then enforce the cap GLOBALLY by dropping
the earliest cells until the overall early share is within the cap.

No smoothing, no extra entities: E = first FLORA-native segment with score<=2.
"""
import json, os, re, collections

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, "cells_v2")
META = os.path.join(V2, "episode_meta.json")
SCORES = os.path.join(V2, "flora_campaign_814.jsonl")
TRAJLIST = "/tmp/traj_all.txt"
OUT = os.path.join(V2, "expanded")
EARLY = 0.20
# pour (and others): drop episodes whose FLORA segmentation is degenerate (nseg<3 = a
# single "normal" prefix followed by one failure segment covering everything else;
# user rule 2026-11-04: "只用细分较好的 pour episode").
MIN_SEG = {"pour_liquid_into_cup": 3}   # user: only pour needs fine segmentation; bt/mk unchanged
CAP = float(os.environ.get("CAP", "0.45"))

RULE = {"build_tower": (40, True), "make_kong": (40, False),
        "pour_liquid_into_cup": (40, False)}


def E_frame(rec):
    for seg in rec.get("segments") or []:
        s = seg.get("score")
        if s is not None and s <= 2:
            return seg["start_frame"]
    return None


def main():
    meta = json.load(open(META))
    scores = {}
    for line in open(SCORES):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("id") and r.get("segments") is not None:
            scores[r["id"]] = r

    traj = {}
    for p in open(TRAJLIST).read().split():
        parts = p.split("/farm_sync/")
        if len(parts) < 2:
            continue
        parts = parts[1].split("/")
        if len(parts) < 5:
            continue
        src, task, sel, lay = parts[0], parts[1], parts[2], parts[3]
        try:
            k = (task, int(sel.replace("selector", "")), int(lay.replace("layout", "")))
        except ValueError:
            continue
        pref = 0 if src == "local" else 1
        if k not in traj or pref < traj[k][0]:
            traj[k] = (pref, p)

    allcells = []
    for task, (off, use_drop) in RULE.items():
        n = 0
        for eid, m in meta.items():
            if m.get("task") != task or m.get("success"):
                continue
            mm = re.search(r"_s(\d+)_l(\d+)$", eid)
            if not mm:
                continue
            sel, lay = int(mm.group(1)), int(mm.group(2))
            k = (task, sel, lay)
            if k not in traj:
                continue
            L = m.get("L")
            rec = scores.get(eid)
            if not L or not rec:
                continue
            if len(rec.get("segments") or []) < MIN_SEG.get(task, 1):
                continue
            ef = E_frame(rec)
            if ef is None:
                continue
            nf = rec.get("num_frames") or m.get("nf") or L
            e_step = int(round(ef / nf * L))
            cands = [e_step - off]
            if use_drop and m.get("first_score_drop") is not None:
                cands.append(int(round(m["first_score_drop"])) - off)
            sw = max(0, min(cands))
            allcells.append({"task": task, "sel": sel, "lay": lay, "sw": sw, "L": L,
                             "t": sw / L, "traj": traj[k][1], "E": e_step})
            n += 1
        print(f"  {task}: {n} candidate cells (before global cap)")

    early = [c for c in allcells if c["t"] < EARLY]
    late = [c for c in allcells if c["t"] >= EARLY]
    print(f"  before cap: total={len(allcells)} early={len(early)} ({100*len(early)/len(allcells):.1f}%)")
    # keep every late cell; add early cells (earliest dropped first, i.e. keep the
    # least-early ones) until the global early share hits the cap
    max_early = int(len(late) * CAP / (1 - CAP))
    early_sorted = sorted(early, key=lambda c: -c["t"])   # keep larger t first
    keep = late + early_sorted[:max_early]
    frac = len(early_sorted[:max_early]) / len(keep) if keep else 0
    print(f"  cap={CAP:.2f} -> total={len(keep)} early={len(early_sorted[:max_early])} ({100*frac:.1f}%)")

    os.makedirs(OUT, exist_ok=True)
    for task in RULE:
        rows = sorted([c for c in keep if c["task"] == task], key=lambda c: (c["sel"], c["lay"]))
        off, use_drop = RULE[task]
        fn = os.path.join(OUT, f"cells_{task}.txt")
        with open(fn, "w") as fh:
            fh.write(f"# {task}: E from FLORA native segments (first score<=2); switch = E-{off}"
                     f"{' / score-drop anchor (min)' if use_drop else ''}; GLOBAL early cap {CAP:.0%}\n")
            fh.write("# columns: selector\tlayout\tt(switch_step/L)\ttraj.npz\tswitch_step\tL\n")
            for c in rows:
                fh.write(f"{c['sel']}\t{c['lay']}\t{c['t']:.4g}\t{c['traj']}\t{c['sw']}\t{c['L']}\n")
        with open(os.path.join(OUT, f"cells_{task}_4col.txt"), "w") as fh:
            fh.write("# columns: selector\tlayout\tt\ttraj.npz\n")
            for c in rows:
                fh.write(f"{c['sel']}\t{c['lay']}\t{c['t']:.4g}\t{c['traj']}\n")
        sw = [c["sw"] for c in rows]
        med = sorted(sw)[len(sw) // 2] if sw else 0
        print(f"  wrote {os.path.basename(fn)}: {len(rows)} rows, switch median {med}")


if __name__ == "__main__":
    main()

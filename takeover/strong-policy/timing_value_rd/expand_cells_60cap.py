#!/usr/bin/env python3
"""Regenerate cells for bt/mk/pour from the FULL candidate pool with early-cap 60%.

User rule (2026-11-04): "把 arm4 的数量与 45% 的要求跑够（实在缺可以放宽到 0-0.2T 60%）"
  -> try 45% first; if the resulting cell count is short, allow 60%.
Only FLORA-native E is used (first segment with score<=2); no smoothing.
"""
import json, os, glob, sys, collections, re
_RE = re

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, "cells_v2")
META = os.path.join(V2, "episode_meta.json")
SCORES = os.path.join(V2, "flora_campaign_814.jsonl")
OUT = os.path.join(V2, "expanded")
FARM = "/mnt/public/hhx/Sim/v2/farm_sync"
TRAJLIST = "/tmp/traj_all.txt"

# task -> (E offset, use score-drop anchor)
RULE = {"build_tower": (40, True), "make_kong": (40, False), "pour_liquid_into_cup": (40, False)}
EARLY_FRAC = 0.20          # "0-0.2T" = early band
CAPS = (0.45, 0.60)        # try strict first, then relaxed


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

    # traj index: (task, sel, lay) -> path  (prefer farm_sync/local, then others)
    traj = {}
    for p in open(TRAJLIST).read().split():
        parts = p.split("/farm_sync/")[1].split("/")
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

    os.makedirs(OUT, exist_ok=True)
    for task, (off, use_drop) in RULE.items():
        rows = []
        for eid, m in meta.items():
            if m.get("task") != task:
                continue
            if m.get("success"):
                continue
            if not eid.startswith(task + "_s"):
                continue
            try:
                _m = _RE.search(r"_s(\d+)_l(\d+)$", eid)
                if not _m:
                    continue
                sel, lay = int(_m.group(1)), int(_m.group(2))
            except Exception:
                continue
            L = m.get("L")
            if not L:
                continue
            rec = scores.get(eid)
            ef = E_frame(rec) if rec else None
            if ef is None:
                continue
            nf = rec.get("num_frames") or m.get("nf") or L
            e_step = int(round(ef / nf * L))
            cands = [e_step - off]
            if use_drop and m.get("first_score_drop") is not None:
                cands.append(int(round(m["first_score_drop"])) - off)
            sw = max(0, min(cands))
            k = (task, sel, lay)
            if k not in traj:
                continue
            rows.append({"sel": sel, "lay": lay, "sw": sw, "L": L,
                         "t": sw / L, "traj": traj[k][1], "E": e_step})
        rows.sort(key=lambda r: (r["sw"] / r["L"]))
        early = [r for r in rows if r["t"] < EARLY_FRAC]
        late = [r for r in rows if r["t"] >= EARLY_FRAC]
        picked = None
        for cap in CAPS:
            # later cells first (user rule), then fill with early up to cap
            keep = list(late)
            max_early = int(round(len(keep) * cap / (1 - cap))) if cap < 1 else len(early)
            keep += early[:max_early]
            picked = sorted(keep, key=lambda r: (r["sel"], r["lay"]))
            frac = (sum(1 for r in picked if r["t"] < EARLY_FRAC) / len(picked)) if picked else 0
            if frac <= cap + 0.005 or cap == CAPS[-1]:
                print(f"  {task}: cap={cap:.2f} -> {len(picked)} cells, early={frac:.1%}")
                break
        fn = os.path.join(OUT, f"cells_{task}.txt")
        with open(fn, "w") as fh:
            fh.write(f"# {task}: E from FLORA native segments (first score<=2); switch = E-{off}"
                     f"{' / score-drop anchor (min)' if use_drop else ''}\n")
            fh.write("# columns: selector\tlayout\tt(switch_step/L)\ttraj.npz\tswitch_step\tL\n")
            for r in picked:
                fh.write(f"{r['sel']}\t{r['lay']}\t{r['t']:.4g}\t{r['traj']}\t{r['sw']}\t{r['L']}\n")
        # 4-col variant
        with open(os.path.join(OUT, f"cells_{task}_4col.txt"), "w") as fh:
            fh.write("# columns: selector\tlayout\tt\ttraj.npz\n")
            for r in picked:
                fh.write(f"{r['sel']}\t{r['lay']}\t{r['t']:.4g}\t{r['traj']}\n")
        print(f"  wrote {fn}  ({len(picked)} rows)")


if __name__ == "__main__":
    main()

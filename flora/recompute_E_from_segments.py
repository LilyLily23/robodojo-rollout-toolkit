#!/usr/bin/env python3
"""Recompute E (failure onset) from FLORA's NATIVE `segments` -- no FLORA re-run needed.

Why this exists
---------------
The production E (`build_E_cells_campaign.py`) was derived from `frame_scores` with
`medfilt(k=25)` + "first run of (score 1 or 2) lasting >= 5 frames".  Audit
(FLORA_AUDIT.md, 2026-11-03) showed that filter is lossy on a minority of episodes:

    task                        median delay   p90   max   % episodes delayed >0.5 s
    pour_liquid_into_cup             +0        +114  +144          22 %
    make_kong                        +0         +82  +144          19 %
    fold_clothes                     +0          +8  +137           9 %
    build_tower / stack / putb       +0          +0  +319 / +2 / +206  <=4 %

and it can make E undefined where FLORA did report a failure (make_kong 5,
stack_bowls 9, build_tower 1, fold_clothes 5 episodes).  This script replaces the
post-processing with FLORA's own documented output: the first episode-level segment
whose score is <= 2 (or == 1 for put_bottles, per the standing user rule).

Definition used (recommended)
-----------------------------
    every task               : first segment with score <= 2  (user rule: score∈{1,2} ≡ S)

`segments` is native FLORA output (`core.dense_segments`): episode-level runs of
per-source-frame scores, already at the model's 0.5 s resolution.  Using it means
we never add a filter of our own.

switch_step per task (user rule, 2026-11-03)
--------------------------------------------
    pour_liquid_into_cup : E - 20
    build_tower          : min(E - 40, first_score_drop - 40)   # score-anchored
    make_kong            : E - 40
    fold / stack / putb  : E            (strategy unchanged -> written to
                                         reference_unchanged_strategy/, for comparison only)

Inputs (all shipped in cells_v2/, nothing is modified in place)
---------------------------------------------------------------
  --scores  cells_v2/flora_campaign_814.jsonl    FLORA dense_reward output (id/segments/...)
  --cells   cells_v2/_source_cells_E_campaign.tsv  the PRODUCTION cells: supplies the
            (task, selector, layout) cell set to keep + the traj.npz path to emit
  --meta    cells_v2/episode_meta.json           per-episode L / first_score_drop / success

Outputs -> cells_v2/
  6 columns: selector \t layout \t t \t traj.npz \t switch_step \t L
  4 columns: selector \t layout \t t \t traj.npz
  `t` is the takeover FRACTION (switch_step / L), which is what
  takeover_rollout.py / takeover_wallx.py parse (`switch_step = round(t * L)`);
  columns 5-6 are the explicit integers so either convention can be recovered.

Usage
  python3 recompute_E_from_segments.py                 # writes cells_v2/
  python3 recompute_E_from_segments.py --dry-run       # stats only
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS_V2 = os.path.join(HERE, "cells_v2")
DEFAULT_SCORES = os.path.join(CELLS_V2, "flora_campaign_814.jsonl")
DEFAULT_CELLS = os.path.join(CELLS_V2, "_source_cells_E_campaign.tsv")
DEFAULT_META = os.path.join(CELLS_V2, "episode_meta.json")

TASKS = ["pour_liquid_into_cup", "build_tower", "make_kong",
         "fold_clothes", "stack_bowls", "put_bottles_into_dustbin"]
# task -> (offset applied to E, use score-drop anchor?, is primary deliverable)
RULE = {
    "pour_liquid_into_cup":      (40, False, True),   # 用户 2026-11-04: 改成 E-40step
    "build_tower":               (40, True,  True),
    "make_kong":                 (40, False, True),
    "fold_clothes":              (0,  False, False),
    "stack_bowls":               (0,  False, False),
    "put_bottles_into_dustbin":  (0,  False, False),
}


def load_scores(path):
    """id -> record.  Later duplicates win (the campaign jsonl was written twice)."""
    out = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("id") and rec.get("segments") is not None:
                out[rec["id"]] = rec
    return out


def load_cells(path):
    """(task, selector, layout) -> traj path, preserving file order."""
    order = []
    seen = set()
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 7:
                continue
            key = (p[0], int(p[1]), int(p[2]))
            if key in seen:
                continue
            seen.add(key)
            order.append((key, p[6]))
    return order


def pick_segment(segments, task):
    """Recommended E: first failure (putb) / first failure-or-suboptimal (others) segment."""
    want_max = 2   # 用户规则: score∈{1,2} 等价于 S（所有任务统一）
    for seg in segments:
        if seg.get("score") is not None and seg["score"] <= want_max:
            return seg, want_max
    return None, want_max


def recompute(scores, cells, meta, dry_run=False):
    per_task = defaultdict(list)
    stats = {}
    for (task, sel, lay), traj in cells:
        rid = f"{task}_s{sel}_l{lay}"
        rec = scores.get(rid)
        m = meta.get(rid)
        if rec is None or m is None or not m.get("L"):
            stats.setdefault(task, defaultdict(int))["no_score_or_meta"] += 1
            continue
        seg, want = pick_segment(rec["segments"], task)
        if seg is None:
            stats.setdefault(task, defaultdict(int))[f"no_score<={want}_segment"] += 1
            continue
        L = int(m["L"])
        nf = int(rec.get("num_frames") or m.get("nf") or 0)
        if nf <= 0:
            stats.setdefault(task, defaultdict(int))["bad_num_frames"] += 1
            continue
        # FLORA frame -> episode step.  Use the TRUE nominal length L (episode.json `steps`),
        # not the old nf-1 approximation, which over-estimated L by 1.7-2.0 %.
        e_step = int(round(seg["start_frame"] / nf * L))
        offset, anchor_drop, _ = RULE[task]
        switch = e_step - offset
        drop = m.get("first_score_drop")
        if anchor_drop and drop is not None:
            switch = min(switch, int(round(float(drop))) - offset)
        switch = max(0, switch)
        t = round(switch / L, 4)
        per_task[task].append(dict(selector=sel, layout=lay, t=t, traj=traj,
                                   switch_step=switch, L=L, E_step=e_step,
                                   id=rid, e_frame=int(seg["start_frame"]),
                                   e_score=int(seg["score"]),
                                   anchored_on_drop=bool(anchor_drop and drop is not None
                                                         and (int(round(float(drop))) - offset) < e_step - offset)))
    if dry_run:
        return per_task, stats

    written = {}
    for task, rows in per_task.items():
        _, _, primary = RULE[task]
        outdir = CELLS_V2 if primary else os.path.join(CELLS_V2, "reference_unchanged_strategy")
        os.makedirs(outdir, exist_ok=True)
        tag = task
        six = os.path.join(outdir, f"cells_{tag}.txt")
        four = os.path.join(outdir, f"cells_{tag}_4col.txt")
        offset, anchor_drop, _ = RULE[task]
        with open(six, "w") as fh:
            fh.write(f"# {task}: E from FLORA native segments "
                     f"('first score<=2'); "
                     f"switch = E-{offset}" + (" vs first_score_drop-{} (min)".format(offset) if anchor_drop else "") + "\n")
            fh.write("# columns: selector\tlayout\tt(switch_step/L)\ttraj.npz\tswitch_step\tL\n")
            for r in sorted(rows, key=lambda x: (x["selector"], x["layout"])):
                fh.write(f"{r['selector']}\t{r['layout']}\t{r['t']}\t{r['traj']}\t"
                         f"{r['switch_step']}\t{r['L']}\n")
        with open(four, "w") as fh:
            fh.write(f"# {task}: selector\tlayout\tt \ttraj.npz   (t = switch_step / L)\n")
            for r in sorted(rows, key=lambda x: (x["selector"], x["layout"])):
                fh.write(f"{r['selector']}\t{r['layout']}\t{r['t']}\t{r['traj']}\n")
        written[task] = dict(rows=len(rows), six=six, four=four,
                             med_switch=statistics.median([r["switch_step"] for r in rows]),
                             med_t=statistics.median([r["t"] for r in rows]),
                             med_E=statistics.median([r["E_step"] for r in rows]),
                             med_L=statistics.median([r["L"] for r in rows]),
                             n_drop_anchored=sum(1 for r in rows if r["anchored_on_drop"]),
                             med_e_score=statistics.median([r["e_score"] for r in rows]))
    return per_task, stats, written


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", default=DEFAULT_SCORES)
    ap.add_argument("--cells", default=DEFAULT_CELLS)
    ap.add_argument("--meta", default=DEFAULT_META)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    scores = load_scores(args.scores)
    cells = load_cells(args.cells)
    meta = json.load(open(args.meta))
    print(f"scores: {len(scores)} episodes | cell set: {len(cells)} cells | meta: {len(meta)} episodes")

    if args.dry_run:
        per_task, stats = recompute(scores, cells, meta, dry_run=True)
        print(f"\n{'task':26s} {'cells':>6} {'median E':>9} {'median switch':>14}")
        for t in TASKS:
            rows = per_task.get(t, [])
            if not rows:
                continue
            print(f"{t:26s} {len(rows):6d} {statistics.median([r['E_step'] for r in rows]):9.0f} "
                  f"{statistics.median([r['switch_step'] for r in rows]):14.0f}")
        print("\nskipped:", {k: dict(v) for k, v in stats.items()})
        return 0

    per_task, stats, written = recompute(scores, cells, meta)
    print(f"\n{'task':26s} {'rows':>5} {'med E':>7} {'med switch':>11} {'med t':>7} {'med L':>6} {'drop-anch':>10}")
    for t in TASKS:
        if t not in written:
            continue
        w = written[t]
        print(f"{t:26s} {w['rows']:5d} {w['med_E']:7.0f} {w['med_switch']:11.0f} {w['med_t']:7.3f} "
              f"{w['med_L']:6.0f} {w['n_drop_anchored']:10d}")
    if stats:
        print("\nskipped cells:", {k: dict(v) for k, v in stats.items()})
    print("\nwrote:")
    for t, w in written.items():
        print(f"  {w['six']}  ({w['rows']} rows)")
        print(f"  {w['four']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

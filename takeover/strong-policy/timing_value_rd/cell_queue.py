#!/usr/bin/env python3
"""Deterministic cell queue for the TimingValue-RD T-curve grid.

Why this exists (2026-10-28 incident): the old run_tcurve.sh built its seed
list from BOTH farm/ and pilot/ without de-duplicating (selector, layout), so
two shards of the same task ran the SAME cell concurrently and wrote the same
output directory (attempt*.json / mp4 overwritten mid-write). It also had no
cross-machine coordination: local and cluster could pick the same cell.

This tool fixes both by making cell ownership a pure function of the cell id:

    cell_id = f"{task}/s{selector}/l{layout}/t{t}"
    owner_slot = crc32(cell_id) % SLOT_N

Every worker is given a unique (SLOT, SLOT_N) and only runs cells whose
owner_slot equals its SLOT. Because the hash is deterministic and the seed
universe is identical on every machine (farm/ + pilot/ are mirrored), each
cell is run by exactly one worker in the whole fleet -- no duplicate compute,
no concurrent writes.

Output is TSV: selector<TAB>layout<TAB>t<TAB>traj_path
Only cells that still need work (no best_of_3.json) are printed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import zlib


def parse_t_order(raw: str) -> list[str]:
    out = []
    for tok in raw.split():
        tok = tok.strip()
        if not tok:
            continue
        # canonical formatting identical to run_tcurve.sh's `'%g' % T`
        out.append("%g" % float(tok))
    return out


def collect_seeds(task: str, roots: list[str]) -> "dict[tuple[int,int], str]":
    """(selector, layout) -> traj path. farm/ is preferred over pilot/."""
    seeds: dict[tuple[int, int], str] = {}
    for kind in ("farm", "pilot"):
        for root in roots:
            base = os.path.join(root, kind, task)
            if not os.path.isdir(base):
                continue
            for ep in sorted(glob.glob(os.path.join(base, "selector*", "layout*", "episode.json"))):
                try:
                    with open(ep) as f:
                        d = json.load(f)
                except Exception:
                    continue
                if d.get("success"):
                    continue
                if int(d.get("steps") or 0) <= 0:
                    continue
                traj = os.path.join(os.path.dirname(ep), "traj.npz")
                if not os.path.exists(traj):
                    continue
                sel = int(d.get("selector", 0))
                lay = int(d.get("layout", 0))
                seeds.setdefault((sel, lay), traj)
    return seeds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--data-roots", required=True,
                    help="comma separated data roots (all mirrored); first has priority")
    ap.add_argument("--out-root", required=True, help="root that will receive takeover/ output")
    ap.add_argument("--done-roots", default="",
                    help="extra comma-separated roots whose takeover/ cells count as DONE "
                         "(e.g. a read-only mirror of another machine's output tree); "
                         "cells completed there are skipped (avoids cross-tree duplicate work)")
    ap.add_argument("--slot", type=int, default=None,
                    help="single owned slot (kept for backwards compat)")
    ap.add_argument("--slots", default=None,
                    help="comma separated owned slots, e.g. '1,2,3' (takes precedence)")
    ap.add_argument("--slot-n", type=int, default=1)
    ap.add_argument("--t-order", default="0 0.15 0.3 0.5 0.7 0.9")
    ap.add_argument("--t-filter", default="",
                    help="comma-separated T values to KEEP (e.g. '0.7,0.9'); empty = all. "
                         "Used to focus the remaining fleet on the tail cells that are the "
                         "binding constraint for S4 action-budget matching")
    ap.add_argument("--cell-order", default="spread",
                    choices=("t", "seed", "spread"),
                    help="t: sweep one T across all seeds before the next T (fills the "
                         "curve column by column); seed: one seed over all T; "
                         "spread (default): rotate the T start per seed so a fleet of "
                         "workers fills ALL T columns concurrently (best for curve shape)")
    args = ap.parse_args()

    slots = [int(x) for x in args.slots.split(",")] if args.slots else [int(args.slot or 0)]
    if args.slot_n < 1 or any(not (0 <= sl < args.slot_n) for sl in slots):
        print(f"bad slots {slots}/{args.slot_n}", file=sys.stderr)
        return 2
    slot_set = set(slots)

    roots = [os.path.expanduser(r) for r in args.data_roots.split(",") if r.strip()]
    out_root = os.path.expanduser(args.out_root)
    done_roots = [os.path.expanduser(r) for r in args.done_roots.split(",") if r.strip()]
    t_list = parse_t_order(args.t_order)
    seeds = collect_seeds(args.task, roots)

    t_filter = [x.strip() for x in str(args.t_filter).split(",") if x.strip()]
    if t_filter:
        keep = []
        for x in t_filter:
            v = float(x)
            if any(abs(float(t) - v) < 1e-9 for t in t_list):
                keep.append(next(t for t in t_list if abs(float(t) - v) < 1e-9))
            else:
                keep.append(x)  # not in the configured T_ORDER: harmless, matches nothing
        t_list = keep
    cells = []
    for t in t_list:
        for (sel, lay), traj in seeds.items():
            cid = f"{args.task}/s{sel}/l{lay}/t{t}"
            if zlib.crc32(cid.encode()) % args.slot_n not in slot_set:
                continue
            rel = os.path.join("takeover", args.task, f"selector{sel}", f"layout{lay}", f"t{t}",
                               "best_of_3.json")
            roots_to_check = [out_root] + done_roots
            if any(os.path.exists(os.path.join(r, rel)) for r in roots_to_check):
                continue
            # a cell that repeatedly killed its own process is quarantined by
            # run_tcurve.sh (`.poison`, written after 2 crash strikes); it must
            # not be retried automatically -- it needs a manual look.
            if os.path.exists(os.path.join(os.path.dirname(os.path.join(out_root, rel)), ".poison")):
                continue
            cells.append((t, sel, lay, traj))

    if args.cell_order == "seed":
        cells.sort(key=lambda c: (c[1], c[2], t_list.index(c[0])))
    elif args.cell_order == "spread":
        # Rotate the starting T per seed: seed hash h => order T[h], T[h+1], ... .
        # With many workers the fleet then advances all T columns at the same
        # rate; every (seed, T) cell is still produced exactly once.
        nt = len(t_list)
        def _h(seed):
            return zlib.crc32(f"{args.task}/{seed[0]}/{seed[1]}".encode()) % max(1, nt)
        cells.sort(key=lambda c: (
            (t_list.index(c[0]) - _h((c[1], c[2]))) % max(1, nt),
            c[1], c[2], t_list.index(c[0]),
        ))
    # 't' order already groups by T because of the loop above; keep it.

    for t, sel, lay, traj in cells:
        print(f"{sel}\t{lay}\t{t}\t{traj}")
    print(
        f"[cellq] task={args.task} slots={','.join(map(str, sorted(slot_set)))}/{args.slot_n} seeds={len(seeds)} "
        f"t_order={','.join(t_list)} pending={len(cells)} cell_order={args.cell_order}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

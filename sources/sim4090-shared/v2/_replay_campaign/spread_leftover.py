#!/usr/bin/env python
"""Append the two reserve shards' cells to the 11 running lane queues.

run_lane.sh reads its queue with `while read ... done < "$q"` and then re-runs
the whole file for up to 3 rounds, skipping cells whose rerender.json exists --
so appending to a queue file mid-flight is safe: a lane either picks the new
lines up at EOF in this round or in the next round. Shards stay disjoint.
"""
import sys
from pathlib import Path

camp = Path("/mnt/public/hhx/Sim/v2/_replay_campaign")
leftover = []
for name in ("queue_lane11.txt", "queue_lane12.txt"):
    leftover += [l.strip() for l in (camp / name).read_text().splitlines() if l.strip()]
print("leftover cells", len(leftover))
running = [f"queue_lane{i:02d}.txt" for i in range(11)]
for i, rel in enumerate(leftover):
    lane = running[i % len(running)]
    p = camp / lane
    have = set(p.read_text().split())
    if rel in have:
        continue
    with p.open("a") as fh:
        fh.write(rel + "\n")
for lane in running + ["queue_lane11.txt", "queue_lane12.txt"]:
    n = len([l for l in (camp / lane).read_text().splitlines() if l.strip()])
    print(lane, n)

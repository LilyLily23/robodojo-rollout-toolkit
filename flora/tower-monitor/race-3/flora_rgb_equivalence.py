#!/usr/bin/env python3
"""Verify decoded RGB identity for train media previously scored by FLORA Dense."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path

import av
import numpy as np

from flora_e import archive_records, rows, timelines
from stage import VIEWS, load_index, sha


def compare(current, original, n):
    a_hash, b_hash = sha(current), sha(original)
    base = {"train_sha256": a_hash, "dense_source_sha256": b_hash}
    if a_hash == b_hash:
        return {**base, "status": "same_bytes", "frames": n}
    with av.open(current) as a, av.open(original) as b:
        sa, sb = a.streams.video[0], b.streams.video[0]
        if (sa.width, sa.height, sa.average_rate, sa.frames) != (sb.width, sb.height, sb.average_rate, sb.frames):
            return {**base, "status": "stream_metadata_differs", "frames": None}
        count = 0
        for index, (fa, fb) in enumerate(zip_longest(a.decode(sa), b.decode(sb))):
            if (fa is None or fb is None or fa.pts * fa.time_base != fb.pts * fb.time_base
                    or not np.array_equal(fa.to_ndarray(format="rgb24"), fb.to_ndarray(format="rgb24"))):
                return {**base, "status": "different_decoded_rgb_or_pts", "first_difference": index}
            count += 1
        return {**base, "status": "same_rgb_and_pts" if count == n else "frame_count_differs", "frames": count}


def verify(job):
    identifier, legacy_id, paths, scored = job
    count = len(timelines(paths[0]))
    views = {view: compare(a, b, count) for view, a, b in zip(VIEWS, paths[1:], scored)}
    return {"id": identifier, "legacy_id": legacy_id, "views": views}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("archived_flora", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    approved = load_index(args.index, args.layouts)
    train = rows(args.index)
    archive = archive_records(args.archived_flora, train)
    jobs = []
    for row in train:
        key = (f"clean{row['round']}", row["selector"], row["layout"])
        if key in archive:
            scored = archive[key]
            videos = [Path(scored[f"video_{view}"]) for view in VIEWS]
            jobs.append((row["id"], scored["id"], approved[row["id"]], videos))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        receipts = list(pool.map(verify, jobs))
    report = {"train_index_sha256": sha(args.index), "archived_flora_sha256": sha(args.archived_flora), "episodes": receipts}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    identical = sum(all(view["status"] in ("same_bytes", "same_rgb_and_pts") for view in receipt["views"].values())
                    for receipt in receipts)
    print(f"Verified {identical}/{len(receipts)} historical train episodes at all camera pixels and timestamps")


if __name__ == "__main__":
    main()

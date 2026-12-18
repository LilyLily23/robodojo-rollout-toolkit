#!/usr/bin/env python3
"""Independently decode and verify every selected source frame of a causal V-JEPA clip."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit_packet_inputs import clocks, read_manifest, sample_steps
from stage import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("embeddings", type=Path)
    args = parser.parse_args()
    report = args.embeddings / "summary.json"
    source = json.loads(report.read_text())
    media = {episode.id: episode for episode in read_manifest(args.manifest)}
    claimed = {row["id"]: row for row in source["files"]}
    if (source["input_manifest_sha256"] != sha(args.manifest) or not source["packet_causal"]
            or not claimed.keys() <= media.keys() or len(claimed) != source["episodes"]):
        raise ValueError("V-JEPA input provenance differs from the provided manifest")
    counts = Counter()
    for key, row in claimed.items():
        path = args.embeddings / f"{key}.npz"
        if sha(path) != row["sha256"]:
            raise ValueError(f"Changed causal V-JEPA embeddings for {key}")
        stride = source["stride_steps"]
        clock, timeline = clocks(media[key], stride, ("head",))
        if source["max_requests"] is not None:
            clock = clock[clock[:, 1] <= stride * source["max_requests"]]
        with np.load(path, allow_pickle=False) as data:
            obs, req, high, ready = (data[field] for field in ("observed", "requests", "packets", "available"))
            if (not np.array_equal(np.column_stack((obs, req, high)), clock) or np.any(np.diff(ready) < 0)
                    or not np.all(req <= ready) or timeline.last_step != int(data["steps"]) or len(obs) != row["observations"]):
                raise ValueError(f"V-JEPA timebase mismatch at {key}")
            count, gap = source["observations_per_clip"], source["gap_steps"]
            for observed, used in zip(obs, data["frame_indices"], strict=True):
                basis = sample_steps(int(observed), count, gap, "short")
                frames = (basis[0],) * (count - len(basis)) + basis
                if tuple(used) != tuple(timeline.primary_frames[step] for step in frames):
                    raise ValueError(f"V-JEPA received future or wrong frame in {key}/{observed}")
            counts["episodes"] += 1
            counts["causal_clips"] += len(obs)
            counts["frame_slots"] += count * len(obs)
            counts["clips_ready_in_episode"] += int(np.count_nonzero(ready <= timeline.last_step))
            counts["clips_ready_by_end_plus_25"] += int(np.count_nonzero(ready <= timeline.last_step + 25))
    print(json.dumps({"manifest_sha256": sha(args.manifest), "embeddings_sha256": sha(report), "packet_causal_verified": counts}, indent=2))


if __name__ == "__main__":
    main()

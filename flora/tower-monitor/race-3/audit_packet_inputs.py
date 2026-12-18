#!/usr/bin/env python3
"""Independently verify causal packet watermarks and point provenance for visual runs."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np

TRACK = Path(__file__).resolve().parent
sys.path.insert(0, str(TRACK.parent))
from causal_frames import FPS, Timeline, open_replays, read_manifest, request_steps, sample_steps
from stage import VIEWS, sha


def clocks(episode, stride, views):
    timeline = Timeline.read(episode.directory / "timeline.csv")
    history = []
    with ExitStack() as stack:
        cameras = open_replays(stack, episode, timeline, tuple(views), packet_causal=True)
        previous = -1
        for request in request_steps(timeline.last_step, stride):
            for camera in cameras:
                camera.advance(request - 1)
            frame = min(camera.latest_step for camera in cameras)
            high = max(camera.packet_input_step for camera in cameras)
            assert frame <= high < request
            for camera in cameras:
                camera.discard_before(frame)
            if frame != previous:
                history.append((frame, request, high))
                previous = frame
    return np.asarray(history), timeline


def audit_embeddings(episodes, run, folder, mode, limit):
    views = ("head",) if mode == "dino-dense" else tuple(run["views"])
    subset = {row["id"]: row for row in run["files"]}
    selected = [episode for episode in episodes if episode.id in subset][:limit]
    counts = Counter()
    for episode in selected:
        path = folder / f"{episode.id}.npz"
        if sha(path) != subset[episode.id]["sha256"]:
            raise ValueError(f"Unverifiable embeddings {episode.id}")
        expected, timeline = clocks(episode, run["stride_steps"], views)
        with np.load(path, allow_pickle=False) as data:
            actual = np.column_stack([data[name] for name in ("observed", "requests", "packets")])
            if not np.array_equal(actual, expected) or int(data["steps"]) != timeline.last_step or len(data["features"]) != len(actual):
                raise ValueError(f"Replay clock mismatch at {episode.id}")
            ready = data["available"] if mode == "dino-dense" else actual[:, 1] + data["latencies_ms"][:, 2] * FPS / 1000
            if mode == "dino-dense" and np.any(np.diff(ready) < 0):
                raise ValueError(f"Readiness queue reversed at {episode.id}")
            counts["episodes"] += 1
            counts["observations"] += len(actual)
            counts["ready_in_episode"] += int(np.sum(ready <= timeline.last_step))
            counts["ready_by_end_plus_25"] += int(np.sum(ready <= timeline.last_step + 25))
            counts["first_command_in_episode"] += int(np.sum(np.floor(ready) + 1 <= timeline.last_step))
    return counts


def audit_qwen(episodes, run, folder, limit):
    selected = {item["id"] for item in run["episodes"]}
    ids = {episode.id: episode for episode in episodes if episode.id in selected}
    by_key = {key: [] for key in list(ids)[:limit]}
    modes = run["modes"]
    if set(ids) != selected:
        raise ValueError("Qwen score IDs escaped the neutral manifest")
    with (folder / "timings.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["id"] in by_key:
                by_key[row["id"]].append(row)
    preds = {}
    for mode in modes:
        with (folder / f"{mode}-predictions.jsonl").open(encoding="utf-8") as file:
            rows = [json.loads(line) for line in file]
        if len(rows) != len(ids) or {row["id"] for row in rows} != selected:
            raise ValueError(f"Unexpected number of Qwen rows in {mode}")
        preds[mode] = {row["id"]: row for row in rows}
    counts = Counter()
    views = VIEWS if "three" in modes else ("head",)
    for key, records in by_key.items():
        episode = ids[key]
        expected, timeline = clocks(episode, run["stride"], views)
        end_step = timeline.last_step
        counts["episodes"] += 1
        for mode in modes:
            observed_events = [row for row in records if row["mode"] == mode]
            returned = preds[mode][key]
            prev = 0
            for (observed, request, packet), row, threat, loss in zip(expected, observed_events, returned["threat_points"], returned["loss_points"], strict=True):
                source_steps = sample_steps(int(observed), run["observations_per_request"], run["gap_steps"], "short")
                start = max(prev, request)
                ready = start + row["request_to_score_ms"] * FPS / 1000
                if (row["request"] != request or row["packet_watermark"] != packet
                        or tuple(row["observations"]) != source_steps or tuple(row["frame_indices"]) != tuple(timeline.primary_frames[x] for x in source_steps)
                        or not math.isclose(row["available"], ready, abs_tol=1e-8)
                        or threat != [observed, ready, row["state_probs"]["threat"]]
                        or loss != [observed, ready, row["state_probs"]["loss"]]):
                    raise ValueError(f"Invalid score or causal watermark {key}/{mode}/{request}")
                if not math.isclose(sum(row["state_probs"].values()), 1.0, abs_tol=1e-6):
                    raise ValueError("Invalid categorical state readout")
                prev = ready
                counts[f"{mode}_points"] += 1
                counts[f"{mode}_ready_in_episode"] += int(ready <= end_step)
                counts[f"{mode}_ready_by_end_plus_25"] += int(ready <= end_step + 25)
                counts[f"{mode}_first_command_in_episode"] += math.floor(ready) + 1 <= end_step
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--mode", choices=("dino", "dino-dense", "qwen"), required=True)
    parser.add_argument("--max-episodes", type=int)
    args = parser.parse_args()
    run_path = args.run / "summary.json"
    run = json.loads(run_path.read_text())
    digest = sha(args.manifest)
    if not run["packet_causal"] or digest != run.get("input_manifest_sha256", run.get("input_sha256")):
        raise ValueError("Causal input manifest differs from run contract")
    episodes = read_manifest(args.manifest)
    if args.mode == "qwen":
        result = audit_qwen(episodes, run, args.run, args.max_episodes)
    else:
        result = audit_embeddings(episodes, run, args.run, args.mode, args.max_episodes)
    print(json.dumps({"run_summary_sha256": sha(run_path), "input_manifest_sha256": digest, "mode": args.mode,
                      "packet_causal_verified": result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

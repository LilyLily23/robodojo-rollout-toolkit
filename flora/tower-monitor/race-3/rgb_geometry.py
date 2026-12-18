#!/usr/bin/env python3
"""Extract causal board, support and gripper-motion cues from the fixed head camera."""
from __future__ import annotations

import argparse
import json
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

import cv2 as cv
import numpy as np

from extract_dense_head import crop_frame
from extract_dino import FPS, Timeline, open_replays, read_manifest, request_steps, to_ms
from stage import sha

FRAME_SIZE = (192, 108)
LAGS = (5, 15, 25)


def tiles(image):
    return [part for row in np.array_split(image, 3, axis=0) for part in np.array_split(row, 4, axis=1)]


def components(mask, count):
    h, w = mask.shape
    _, ids, boxes, centers = cv.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    order = sorted(range(1, len(boxes)), key=lambda i: int(boxes[i, cv.CC_STAT_AREA]), reverse=True)
    result = np.zeros((count, 9), dtype=np.float32)
    for slot, index in enumerate(order[:count]):
        _, _, width, height, area = boxes[index]
        if area < 10:
            break
        x, y = centers[index]
        yy, xx = np.nonzero(ids == index)
        covariance = np.cov(np.stack([xx, yy]))
        scale, axis = np.linalg.eigh(covariance)
        vx, vy = axis[:, -1]
        result[slot] = (area / (h * w), x / w, y / h, width / w, height / h,
                        area / (width * height), np.sqrt(max(scale[1], 0) / (1 + max(scale[0], 0))),
                        vx * vx - vy * vy, 2 * vx * vy)
    return result.reshape(-1)


def spatial(rgb):
    hsv = cv.cvtColor(rgb, cv.COLOR_RGB2HSV)
    h, s, v = hsv.transpose(2, 0, 1)
    pale = (h >= 8) & (h <= 43) & (s >= 15) & (s <= 126) & (v >= 164)
    white = (s < 56) & (v > 176)
    dark = (v < 68)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    gy, gx = np.gradient(gray.astype(np.float32) / 255.)
    texture = np.hypot(gx, gy)
    images = (pale, white, dark, texture)
    occupied = [part.mean() for layer in images for part in tiles(layer)]
    dilated = cv.dilate(dark.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)).astype(bool)
    contacts = [part.mean() for layer in (pale & dilated, white & dilated) for part in tiles(layer)]
    graph = np.concatenate([np.asarray(occupied + contacts, dtype=np.float32), components(pale, 3), components(white, 3)])
    return graph, gray


def track_motion(first, last, elapsed_steps):
    source = cv.goodFeaturesToTrack(first, maxCorners=100, qualityLevel=.015, minDistance=4)
    result = np.zeros((12, 5), dtype=np.float32)
    if source is None:
        return result.reshape(-1)
    destination, status, error = cv.calcOpticalFlowPyrLK(first, last, source, None, winSize=(13, 13), maxLevel=2)
    if destination is None:
        return result.reshape(-1)
    valid = status.ravel().astype(bool) & (error.ravel() < 35)
    source, destination = source[valid, 0], destination[valid, 0]
    change = (destination - source) / max(elapsed_steps, 1)
    col = np.minimum((source[:, 0] * 4 / first.shape[1]).astype(int), 3)
    row = np.minimum((source[:, 1] * 3 / first.shape[0]).astype(int), 2)
    for i in range(12):
        tile_row, tile_col = divmod(i, 4)
        selected = change[(row == tile_row) & (col == tile_col)]
        if len(selected):
            speed = np.linalg.norm(selected, axis=1)
            result[i] = (len(selected) / 100., selected[:, 0].mean(), selected[:, 1].mean(), speed.mean(), speed.max())
    return result.reshape(-1)


class Geometry:
    def __init__(self):
        self.recent = deque()

    def update(self, observation, frame):
        gray_graph, gray = spatial(np.asarray(crop_frame(frame).resize(FRAME_SIZE)))
        history = self.recent
        history.append((observation, gray_graph, gray))
        while len(history) > 1 and history[1][0] <= observation - LAGS[-1]:
            history.popleft()
        differences, pointers = [], []
        for lag in LAGS:
            step, prev, pixels = next((entry for entry in reversed(history) if entry[0] <= observation - lag), history[0])
            differences.append(gray_graph - prev)
            pointers.append((step, pixels))
        motion_step, motion_frame = pointers[1]
        motion = track_motion(motion_frame, gray, observation - motion_step)
        return np.concatenate([gray_graph, *differences, motion]).astype(np.float32)


def extract(episode, stride):
    timeline = Timeline.read(episode.directory / "timeline.csv")
    requested, observed, packets, available, runtime, features = [], [], [], [], [], []
    geometry = Geometry()
    prior = -1
    with ExitStack() as stack:
        camera, = open_replays(stack, episode, timeline, ("head",), packet_causal=True)
        for request in request_steps(timeline.last_step, stride):
            start = perf_counter_ns()
            camera.advance(request - 1)
            step = camera.latest_step
            high = camera.packet_input_step
            if not step <= high < request:
                raise ValueError(f"Future RGB packet at {episode.id}/{request}")
            camera.discard_before(step)
            if prior == step:
                continue
            prior = step
            frame = camera.image(step, 384)
            adapter = to_ms(start)
            began = perf_counter_ns()
            representation = geometry.update(step, frame)
            compute = to_ms(began)
            total = to_ms(start)
            ready = max(float(request), available[-1] if available else 0.0) + total * FPS / 1000
            requested.append(request)
            observed.append(step)
            packets.append(high)
            available.append(ready)
            runtime.append((adapter, compute, total, (ready - step) * 1000 / FPS))
            features.append(representation)
    if not features:
        raise ValueError(f"No causal RGB in {episode.id}")
    return {"steps": timeline.last_step, "requests": np.asarray(requested, dtype=np.int32), "observed": np.asarray(observed, dtype=np.int32),
            "packets": np.asarray(packets, dtype=np.int32), "available": np.asarray(available), "latencies_ms": np.asarray(runtime, dtype=np.float32),
            "features": np.stack(features)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    cv.setNumThreads(1)
    if args.stride < 1:
        parser.error("Choose a positive stride")
    episodes = read_manifest(args.manifest)
    start = perf_counter_ns()
    args.output.mkdir(parents=True, exist_ok=False)
    notes, timing = [], []
    with (args.output / "episodes.jsonl").open("x", encoding="utf-8") as index:
        for i, episode in enumerate(episodes, 1):
            data = extract(episode, args.stride)
            target = args.output / f"{episode.id}.npz"
            np.savez(target, **data)
            note = {"id": episode.id, "steps": data["steps"], "frames": len(data["observed"]), "sha256": sha(target)}
            timing.append(data["latencies_ms"])
            notes.append(note)
            index.write(json.dumps(note) + "\n")
            index.flush()
            if i % 10 == 0 or i == len(episodes):
                print(f"Geometry {i}/{len(episodes)}", flush=True)
    measured = np.concatenate(timing)
    report = {"input_manifest_sha256": sha(args.manifest), "source_sha256": sha(Path(__file__)), "views": ["head"],
              "replay": "pale, support, dark gripper occupancy and connected components, 5/15/25-step differences and sparse flow",
              "packet_causal": True, "stride_steps": args.stride, "wall_ms": to_ms(start), "episodes": len(notes), "files": notes,
              "feature_width": int(data["features"].shape[-1]), "flow_resolution": FRAME_SIZE, "clock_lags": LAGS, "opencv": cv.__version__,
              "latency_ms": {key: {name: float(np.quantile(measured[:, i], q)) for name, q in (("p50", .5), ("p95", .95))}
                             for i, key in enumerate(("adapter", "geometry", "full_request", "frame_to_readout"))}}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{len(measured)} causal geometry points, p95 {report['latency_ms']['full_request']['p95']:.2f} ms", flush=True)


if __name__ == "__main__":
    main()

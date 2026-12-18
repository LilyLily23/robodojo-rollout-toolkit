#!/usr/bin/env python3
"""Encode dense head-camera state and a fixed crop of the tower workspace."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from PIL import Image

from extract_dino import FPS, Timeline, Vision, open_replays, read_manifest, request_steps, to_ms
from stage import sha

CROP = (0.235, 0.33, 0.765, 0.73)
MODES = ("full_head", "structure_crop")


def crop_frame(image):
    left, top, right, bottom = CROP
    return image.crop((round(left * image.width), round(top * image.height), round(right * image.width), round(bottom * image.height)))


def replay(episode, vision, stride, max_requests):
    timeline = Timeline.read(episode.directory / "timeline.csv")
    requested, observed, packets, availability, runtime, features = [], [], [], [], [], []
    counts = Counter()
    prev = -1
    with ExitStack() as stack:
        camera, = open_replays(stack, episode, timeline, ("head",), packet_causal=True)
        for request in request_steps(timeline.last_step, stride, max_requests):
            start = perf_counter_ns()
            camera.advance(request - 1)
            step = camera.latest_step
            watermark = camera.packet_input_step
            if not step <= watermark < request:
                raise ValueError(f"Unexpected causal bounds for {episode.id} at request {request}")
            camera.discard_before(step)
            if step == prev:
                counts["no_frame" if step < 0 else "no_new_frame"] += 1
                continue
            prev = step
            frame = camera.image(step, 640)
            crop = crop_frame(frame)
            adapter = to_ms(start)
            embedding = vision.features([frame, crop])
            total = to_ms(start)
            earliest = max(request, availability[-1] if availability else 0)
            ready = earliest + total * FPS / 1000
            requested.append(request)
            observed.append(step)
            packets.append(watermark)
            availability.append(ready)
            runtime.append((adapter, total, (ready - step) * 1000 / FPS, earliest - request))
            features.append(embedding)
            counts["scored"] += 1
    if not features:
        raise ValueError(f"No dense frame reached encoder for {episode.id}")
    return {"steps": timeline.last_step, "requests": np.asarray(requested, dtype=np.int32), "observed": np.asarray(observed, dtype=np.int32),
            "packets": np.asarray(packets, dtype=np.int32), "available": np.asarray(availability), "latencies_ms": np.asarray(runtime, dtype=np.float32),
            "features": np.stack(features)}, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model-code", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--max-requests", type=int)
    args = parser.parse_args()
    if args.stride <= 0 or torch.cuda.device_count() != 1:
        parser.error("Choose a positive stride and select one assigned GPU")
    episodes = read_manifest(args.manifest)[:args.max_episodes]
    if not episodes:
        parser.error("No episodes selected")
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter_ns()
    vision = Vision(args.model_code, args.weights, "large", "cuda")
    setup = to_ms(started)
    started = perf_counter_ns()
    vision.features([Image.new("RGB", (320, 240), (72, 24, 53))] * len(MODES))
    cold = to_ms(started)
    job = os.environ.get("SLURM_JOB_ID") or os.environ.get("TOWER_RACE3_JOB_ID", str(os.getpid()))
    print(f"job_id={job} episodes={len(episodes)} setup_ms={setup:.2f} cold_ms={cold:.2f}", flush=True)
    started = perf_counter_ns()
    notes, latency, counts = [], [], Counter()
    with (args.output / "episodes.jsonl").open("x", encoding="utf-8") as index:
        for n, episode in enumerate(episodes, 1):
            summary, episode_counts = replay(episode, vision, args.stride, args.max_requests)
            destination = args.output / (episode.id + ".npz")
            np.savez(destination, **summary)
            row = {"id": episode.id, "frames": len(summary["observed"]), "last_captured": int(summary["observed"][-1]),
                   "steps": summary["steps"], "counts": episode_counts, "sha256": sha(destination)}
            index.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            index.flush()
            notes.append(row)
            latency.append(summary["latencies_ms"])
            counts.update(episode_counts)
            print(f"{n}/{len(episodes)} {episode.id}: {row['frames']} dense head/crop samples", flush=True)
    elapsed = to_ms(started)
    samples = np.concatenate(latency)
    quantiles = {name: {"p50": float(np.quantile(samples[:, i], .5)), "p95": float(np.quantile(samples[:, i], .95))}
                 for i, name in enumerate(("adapter_ms", "request_to_embedding_ms", "frame_to_embedding_ms", "queue_wait_steps"))}
    report = {"job": job, "packet_causal": True, "input_manifest_sha256": sha(args.manifest), "weights_sha256": sha(args.weights),
              "setup_ms": setup, "synthetic_cold_ms": cold, "wall_ms": elapsed, "episodes": len(notes), "files": notes,
              "modes": MODES, "normalized_crop_box": CROP, "stride_steps": args.stride, "statuses": counts, "latency": quantiles,
              "cuda": {"name": torch.cuda.get_device_name(), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                       "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "torch": torch.__version__}}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

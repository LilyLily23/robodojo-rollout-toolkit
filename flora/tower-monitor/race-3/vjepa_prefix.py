#!/usr/bin/env python3
"""Encode already decodable head-camera clips with the original V-JEPA 2 ViT-L."""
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
import torch.nn.functional as F
from PIL import Image
from transformers import AutoVideoProcessor, VJEPA2Model

from extract_dense_head import crop_frame
from extract_dino import FPS, Timeline, open_replays, read_manifest, request_steps, to_ms
from causal_frames import load_window
from fetch_vjepa import FILE_NAMES, MODEL, REVISION
from stage import sha

VIEWS = ("full-head", "structure-crop")
NUM_FRAMES = 8
GAP = 4


class Encoder:
    def __init__(self, source, device):
        verified = source / "verified-sha256.json"
        self.receipt = sha(verified)
        config = json.loads(verified.read_text())
        if (config["model"] != MODEL or config["revision"] != REVISION or set(config["files"]) != set(FILE_NAMES)
                or any(sha(source / name) != digest for name, digest in config["files"].items())):
            raise ValueError("V-JEPA 2 differs from the pinned public snapshot")
        self.processor = AutoVideoProcessor.from_pretrained(source, local_files_only=True)
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.device = device
        self.model = VJEPA2Model.from_pretrained(source, local_files_only=True, dtype=self.dtype,
                                                 attn_implementation="sdpa").eval().to(device)
        self.grid = self.model.config.crop_size // self.model.config.patch_size
        self.temporal_stride = self.model.config.tubelet_size

    def features(self, clips):
        vectors = [np.stack([np.asarray(frame) for frame in clip]) for clip in clips]
        preprocessed = self.processor(vectors, do_sample_frames=False, return_tensors="pt")
        pixels = preprocessed["pixel_values_videos"].to(self.device, dtype=self.dtype)
        if pixels.shape[:3] != (len(clips), NUM_FRAMES, 3):
            raise ValueError(f"Original video processor changed the supplied frame count {pixels.shape}")
        with torch.inference_mode():
            sequence = self.model.get_vision_features(pixels)
            tokens = sequence.reshape(len(clips), NUM_FRAMES // self.temporal_stride, self.grid, self.grid, -1).float()
            latest = tokens[:, -1].mean(dim=(1, 2))
            first = tokens[:, 0].mean(dim=(1, 2))
            average = tokens.mean(dim=(1, 2, 3))
            values = torch.stack((F.normalize(latest, dim=-1), F.normalize(average, dim=-1),
                                  F.normalize(latest, dim=-1) - F.normalize(first, dim=-1)), dim=1)
            output = values.to(torch.float16).cpu().numpy()
        if not np.all(np.isfinite(output)):
            raise RuntimeError("Nonfinite values in the original V-JEPA visual encoder")
        return output


def encode(episode, model, stride, views, limit):
    timeline = Timeline.read(episode.directory / "timeline.csv")
    samples, req, observed, packet, ready, times, frames = [], [], [], [], [], [], []
    statuses = Counter()
    with ExitStack() as resources:
        cameras = open_replays(resources, episode, timeline, ("head",), packet_causal=True)
        for request in request_steps(timeline.last_step, stride, limit):
            start = perf_counter_ns()
            window = load_window(cameras, timeline, ("head",), request, NUM_FRAMES, GAP, "short", 480)
            if window is None or (observed and window.latest_step == observed[-1]):
                statuses["no_frame" if window is None else "no_new_frame"] += 1
                continue
            earliest = window.observations[0]
            selected = (earliest,) * (NUM_FRAMES - len(window.observations)) + window.observations
            head = [frame.images[0] for frame in selected]
            panels = [head if mode == "full-head" else [crop_frame(image) for image in head] for mode in views]
            adapter_ms = to_ms(start)
            vector = model.features(panels)
            service_ms = to_ms(start)
            latest, high = window.latest_step, cameras[0].packet_input_step
            if not latest <= high < request:
                raise ValueError(f"An unseen packet was used for {episode.id}/{request}")
            score_clock = max(request, ready[-1] if ready else 0) + service_ms * FPS / 1000
            samples.append(vector)
            req.append(request)
            observed.append(latest)
            packet.append(high)
            ready.append(score_clock)
            times.append((adapter_ms, service_ms, (score_clock - latest) * 1000 / FPS))
            frames.append([frame.frame_index for frame in selected])
            statuses["encoded"] += 1
    if not observed:
        raise ValueError(f"No causal visual window arrived in {episode.id}")
    return {"steps": timeline.last_step, "requests": np.asarray(req, dtype=np.int32), "observed": np.asarray(observed, dtype=np.int32),
            "packets": np.asarray(packet, dtype=np.int32), "available": np.asarray(ready, dtype=np.float64),
            "latencies_ms": np.asarray(times, dtype=np.float32), "frame_indices": np.asarray(frames, dtype=np.int32),
            "features": np.stack(samples)}, statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "checkpoint", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=("full-head",))
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.stride < 1 or len(set(args.views)) != len(args.views) or (args.device == "cuda" and torch.cuda.device_count() != 1):
        parser.error("Choose one assigned device, unique views and a positive stride")
    episodes = read_manifest(args.manifest)
    if args.ids:
        allowed = {episode.id for episode in episodes}
        if not set(args.ids) <= allowed:
            parser.error("Choose IDs already present in the approved media manifest")
        episodes = [episode for episode in episodes if episode.id in args.ids]
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter_ns()
    model = Encoder(args.checkpoint, args.device)
    setup_ms = to_ms(start)
    start = perf_counter_ns()
    clip = [Image.new("RGB", (400, 300), (38, 58, 74))] * NUM_FRAMES
    model.features([clip] * len(args.views))
    cold_ms = to_ms(start)
    job = os.environ.get("TOWER_RACE3_JOB_ID") or str(os.getpid())
    print(f"{job} V-JEPA2 warmed, {setup_ms:.0f} ms loading, {cold_ms:.1f} ms first encoded shape", flush=True)
    start = perf_counter_ns()
    records, timings, counts = [], [], Counter()
    with (args.output / "episodes.jsonl").open("x", encoding="utf-8") as handle:
        for index, episode in enumerate(episodes, 1):
            data, point_counts = encode(episode, model, args.stride, args.views, args.max_requests)
            target = args.output / f"{episode.id}.npz"
            np.savez(target, **data)
            row = {"id": episode.id, "observations": len(data["observed"]), "steps": data["steps"], "sha256": sha(target)}
            timings.append(data["latencies_ms"])
            counts.update(point_counts)
            records.append(row)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            print(f"{index}/{len(episodes)} {row['observations']} video clips", flush=True)
    values = np.concatenate(timings)
    report = {"job": job, "model": MODEL, "revision": REVISION, "weight_receipt_sha256": model.receipt,
              "input_manifest_sha256": sha(args.manifest), "source_sha256": sha(Path(__file__)), "packet_causal": True,
              "episodes": len(records), "files": records, "status": counts, "stride_steps": args.stride, "views": args.views,
              "observations_per_clip": NUM_FRAMES, "gap_steps": GAP, "max_requests": args.max_requests,
              "device": args.device, "dtype": str(model.dtype), "encoder_setup_ms": setup_ms, "cold_ms": cold_ms,
              "wall_ms": to_ms(start), "latencies_ms": {field: {name: float(np.quantile(values[:, i], p)) for name, p in (("p50", .5), ("p95", .95))}
                                                       for i, field in enumerate(("adapter", "request_to_score", "frame_to_score"))}}
    if args.device == "cuda":
        report["cuda"] = {"torch": torch.__version__, "name": torch.cuda.get_device_name(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

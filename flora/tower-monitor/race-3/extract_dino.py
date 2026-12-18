#!/usr/bin/env python3
"""Extract DINOv2 scene and spatial embeddings at synchronized causal request ticks."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from PIL import Image

TRACK = Path(__file__).resolve().parent
sys.path.insert(0, str(TRACK.parent))
from causal_frames import FPS, Timeline, open_replays, read_manifest, request_steps
from stage import VIEWS, sha

HW = (168, 224)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def to_ms(start):
    return (perf_counter_ns() - start) / 1_000_000


class Vision:
    def __init__(self, repo, weights, backbone, device):
        sys.path.insert(0, str(repo.resolve(strict=True)))
        from dinov2.hub.backbones import dinov2_vitb14, dinov2_vitl14

        load = {"large": dinov2_vitl14, "base": dinov2_vitb14}[backbone]
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = load(pretrained=False)
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.model.eval().to(device=self.device, dtype=self.dtype)
        self.mean = torch.tensor(MEAN, dtype=self.dtype, device=self.device)[None, :, None, None]
        self.std = torch.tensor(STD, dtype=self.dtype, device=self.device)[None, :, None, None]

    def features(self, images):
        data = np.stack([np.asarray(image.resize(HW[::-1], Image.Resampling.BILINEAR)) for image in images])
        with torch.inference_mode():
            x = torch.from_numpy(data).permute(0, 3, 1, 2).to(device=self.device, dtype=self.dtype)
            x = (x / 255 - self.mean) / self.std
            features = self.model.forward_features(x)
            cls = features["x_norm_clstoken"][:, None, :]
            patch = features["x_norm_patchtokens"].reshape(len(images), HW[0] // 14, HW[1] // 14, -1)
            patch = patch.permute(0, 3, 1, 2).float()
            quadrant = torch.nn.functional.adaptive_avg_pool2d(patch, (2, 2)).flatten(2).transpose(1, 2)
            encoded = torch.cat((cls, quadrant), dim=1).float()
            encoded = torch.nn.functional.normalize(encoded, dim=-1)
            return encoded.to(torch.float16).cpu().numpy()


def extract(episode, vision, stride, max_requests):
    timeline = Timeline.read(episode.directory / "timeline.csv")
    requests, observed, packets, latencies, features = [], [], [], [], []
    counts = Counter()
    with ExitStack() as stack:
        cameras = open_replays(stack, episode, timeline, VIEWS, packet_causal=True)
        for request in request_steps(timeline.last_step, stride, max_requests):
            start = perf_counter_ns()
            for camera in cameras:
                camera.advance(request - 1)
            frame = min(camera.latest_step for camera in cameras)
            packet = max(camera.packet_input_step for camera in cameras)
            if not frame <= packet < request:
                raise RuntimeError(f"Noncausal input {episode.id}/{request}")
            images = None
            if frame >= 0 and (not observed or frame > observed[-1]):
                images = [camera.image(frame, 336) for camera in cameras]
            for camera in cameras:
                camera.discard_before(frame)
            if images is None:
                counts["no_frame" if frame < 0 else "no_new_frame"] += 1
                continue
            adapter_ms = to_ms(start)
            inference = perf_counter_ns()
            values = vision.features(images)
            inference_ms = to_ms(inference)
            request_ms = to_ms(start)
            requests.append(request)
            observed.append(frame)
            packets.append(packet)
            latencies.append((adapter_ms, inference_ms, request_ms, (request - frame) * 1000 / FPS + request_ms))
            features.append(values)
            counts["encoded"] += 1
    if not features:
        raise RuntimeError(f"No samples extracted from {episode.id}")
    return {"features": np.stack(features), "observed": np.asarray(observed, dtype=np.int32),
            "requests": np.asarray(requests, dtype=np.int32), "packets": np.asarray(packets, dtype=np.int32),
            "latencies_ms": np.asarray(latencies, dtype=np.float32), "steps": timeline.last_step}, dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model-code", type=Path, required=True)
    parser.add_argument("--backbone", choices=("large", "base"), default="large")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--max-requests", type=int)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("Use a positive stride")
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError("Use one assigned visible CUDA device")
    episodes = read_manifest(args.manifest)[:args.max_episodes]
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter_ns()
    vision = Vision(args.model_code, args.weights, args.backbone, args.device)
    model_load_ms = to_ms(start)
    start = perf_counter_ns()
    warm = [Image.new("RGB", HW[::-1], (17, 32, 58))] * len(VIEWS)
    vision.features(warm)
    cold_request_ms = to_ms(start)
    job = os.environ.get("SLURM_JOB_ID") or os.environ.get("TOWER_RACE3_JOB_ID", str(os.getpid()))
    print(f"job={job}, episodes={len(episodes)}, load_ms={model_load_ms:.1f}, synthetic_cold_ms={cold_request_ms:.1f}", flush=True)
    results, latency = [], []
    start = perf_counter_ns()
    with (args.output / "episodes.jsonl").open("x", encoding="utf-8") as index:
        for num, episode in enumerate(episodes, 1):
            sample, counts = extract(episode, vision, args.stride, args.max_requests)
            path = args.output / f"{episode.id}.npz"
            np.savez(path, **sample)
            receipt = {"id": episode.id, "steps": sample["steps"], "counts": counts,
                       "first_observed": int(sample["observed"][0]), "last_observed": int(sample["observed"][-1]),
                       "sha256": sha(path)}
            index.write(json.dumps(receipt) + "\n")
            index.flush()
            results.append(receipt)
            latency.append(sample["latencies_ms"])
            print(f"{num}/{len(episodes)} {episode.id} {len(sample['observed'])} synchronized scores", flush=True)
    wall = to_ms(start)
    matrices = np.concatenate(latency)
    summary = {"job": job,"episodes": len(results), "input_manifest_sha256": sha(args.manifest), "weights_sha256": sha(args.weights),
               "views": VIEWS, "resize_hw": HW, "feature_tokens": ["CLS", "upper_left", "upper_right", "lower_left", "lower_right"],
               "stride_steps": args.stride, "clock_hz": FPS, "packet_causal": True, "device": args.device,
               "requests_scored": len(matrices), "raw_features_dimension": vision.model.embed_dim,
               "model_load_ms": model_load_ms, "synthetic_cold_ms": cold_request_ms, "wall_ms": wall,
               "latency_ms": {name: {"p50": float(np.median(matrices[:, index])), "p95": float(np.quantile(matrices[:, index], .95))}
                              for index, name in enumerate(("adapter", "encoder", "request_to_embedding", "frame_to_embedding"))},
               "files": results}
    if args.device == "cuda":
        summary["cuda"] = {"name": torch.cuda.get_device_name(), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                           "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "torch": torch.__version__}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

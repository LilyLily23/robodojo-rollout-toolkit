#!/usr/bin/env python3
"""Run one fixed, packet-causal replay configuration on a neutral head-camera manifest."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backends import RISK_QUESTION, TASK, elapsed_ms, load_backend
from causal_frames import FPS, Observation, Window, read_manifest
from score_replay import describe, replay_episode, runtime_versions, write_line


class TimedOmniJev:
    """Use the existing backend and time the v1.1 processor inside its public entry point."""

    def __init__(self, backend):
        self.backend = backend
        model = backend.model
        encode_many, system_one = model._encode_many, model.system_one

        def timed_encode(*args, **kwargs):
            start = perf_counter_ns()
            encoding = encode_many(*args, **kwargs)
            self.processor_ms = elapsed_ms(start)
            return encoding

        def timed_system_one(*args, **kwargs):
            start = perf_counter_ns()
            result = system_one(*args, **kwargs)
            self.system_one_ms = elapsed_ms(start)
            return result

        model._encode_many = timed_encode
        model.system_one = timed_system_one

    def score(self, window):
        start = perf_counter_ns()
        score, details = self.backend.score(window)
        details.update(
            panel_and_cleanup_ms=max(0.0, elapsed_ms(start) - self.system_one_ms),
            processor_ms=self.processor_ms,
            forward_and_readout_ms=max(0.0, self.system_one_ms - self.processor_ms),
            input_tokens=self.backend.model.last_input_tokens,
        )
        return score, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--method", choices=("omni-base", "omni-fla", "omni-single", "flora-terminal", "smoke"), required=True)
    parser.add_argument("--on-fresh-frame", action="store_true", help="Skip the tick if the decoded capture has not advanced")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--code-root", type=Path)
    parser.add_argument("--stride-steps", type=int, default=5)
    parser.add_argument("--limit-requests", type=int, help="Only for a short runtime canary")
    parser.add_argument("--flora-gpu-util", type=float, default=0.78)
    args = parser.parse_args()
    if args.stride_steps < 1 or (args.limit_requests is not None and args.limit_requests < 1):
        parser.error("Stride and canary request limit must be positive")
    if not 0 < args.flora_gpu_util < 1:
        parser.error("FLORA GPU utilization must be in (0,1)")
    if args.out_dir.resolve().is_relative_to(args.manifest.resolve(strict=True).parent):
        parser.error("Choose an output directory outside the source video package")
    args.backend = "omnijev" if args.method.startswith("omni-") else args.method
    args.device = "cpu" if args.backend == "smoke" else "cuda"
    args.views = "head"
    args.frames = 3
    args.frame_gap = 5
    args.max_edge = 320
    args.window = "prefix" if args.backend == "flora-terminal" else "short"
    args.decode_mode = "packet-causal"
    args.schedule = "busy-drop"
    episode_runner = replay_episode
    if args.on_fresh_frame:
        from fresh_replay import replay_fresh

        episode_runner = replay_fresh
    episodes = read_manifest(args.manifest)
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)

    device = None
    if args.backend == "omnijev":
        for key in ("MSO_ATTN", "MSO_BRANCH", "MSO_BRANCH_CHUNK", "MSO_STATE_CACHE", "MSO_NO_PANELS"):
            os.environ.pop(key, None)
        os.environ["MSO_FLA"] = "1" if args.method == "omni-fla" else "0"
        import torch

        if torch.cuda.device_count() != 1:
            raise RuntimeError("OmniJev requires a single allocated or explicitly selected GPU")
        device = {"name": torch.cuda.get_device_name(0), "cuda_build": torch.version.cuda}

    start = perf_counter_ns()
    backend = load_backend(args)
    startup_ms = elapsed_ms(start)
    if args.backend == "omnijev":
        import transformers.models.qwen3_5.modeling_qwen3_5 as qwen

        fla = bool(getattr(qwen, "_mso_fla", False))
        if fla != (args.method == "omni-fla"):
            raise RuntimeError(f"Requested {args.method}, but upstream FLA hook state is {fla}")
        device["upstream_fla_hook"] = fla
        if args.method == "omni-single":
            from omni_single import SingleNoul

            backend = SingleNoul(backend)
        else:
            backend = TimedOmniJev(backend)

    # Model service starts before the episode clock. This fixed synthetic request
    # initializes the engine without revealing an episode or an outcome.
    image = Image.new("RGB", (320, 240), (80, 90, 100))
    warmup = Window(("head",), tuple(Observation(step, step, (image,)) for step in (0, 5, 10)))
    start = perf_counter_ns()
    backend.score(warmup)
    warmup_ms = elapsed_ms(start)
    print(f"{args.method} ready, startup={startup_ms:.1f}ms synthetic_warmup={warmup_ms:.1f}ms", flush=True)

    summaries, records = [], []
    first_call = True
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as predictions, \
            (output / "timings.jsonl").open("x", encoding="utf-8") as timing:
        for episode in episodes:
            result, summary, scored, first_call = episode_runner(args, episode, backend, timing, first_call)
            write_line(predictions, result)
            predictions.flush()
            timing.flush()
            summaries.append(summary)
            records.extend(scored)
            print(f"{episode.id}: {len(scored)} scores ({len(summaries)}/{len(episodes)})", flush=True)
    counts = Counter()
    for item in summaries:
        counts.update(item["requests"])
    versions = runtime_versions(args.backend)
    if args.backend == "omnijev":
        from importlib.metadata import PackageNotFoundError, version

        try:
            versions["fla-core"] = version("fla-core")
        except PackageNotFoundError:
            versions["fla-core"] = None
        device.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    report = {
        "clock_hz": FPS,
        "timing_clock": "25 Hz nominal replay clock, monotonic wall-clock service time",
        "job_id": os.environ.get("SLURM_JOB_ID") or os.environ.get("TOWER_RACE_JOB_ID"),
        "settings": {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "task": TASK,
        "risk_statement": RISK_QUESTION if args.backend == "omnijev" else None,
        "versions": versions,
        "device": device,
        "startup_ms": startup_ms,
        "synthetic_warmup_ms": warmup_ms,
        "episodes": summaries,
        "requests": dict(counts),
        "scores_available_by_end": sum(item["scores_available_by_end"] for item in summaries),
        "score_in_first_control_command_by_end": sum(
            row["available_step"] < item["steps"] for item in summaries for row in records if row["id"] == item["id"]
        ),
        "real_replay_ms": {key: describe([row[key] for row in records])
                           for key in ("adapter_ms", "backend_ms", "replay_ms", "frame_to_score_ms")},
        "backend_breakdown_ms": {key: describe([row["backend_timing"][key] for row in records
                                                if key in row["backend_timing"]])
                                 for key in ("panel_and_cleanup_ms", "processor_ms", "forward_and_readout_ms", "generate_ms")},
    }
    with (output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()

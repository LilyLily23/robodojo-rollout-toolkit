#!/usr/bin/env python3
"""Read separate causal threat and loss scores from public Qwen3-VL visual state logits."""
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
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

TRACK = Path(__file__).resolve().parent
sys.path.insert(0, str(TRACK.parent))
from causal_frames import FPS, Observation, Timeline, Window, load_window, open_replays, read_manifest, request_steps
from fetch_qwen import MODEL, REVISION
from stage import VIEWS, sha

OPTIONS = ("stable", "threat", "loss", "unclear")
PROMPT = """Judge the physical state at the RIGHTMOST time in this montage of a real robot building a tower with blocks and flat boards. Older views from the same episode are arranged from left to right. {rows}
Judge only the support of parts that had already been released and placed on the elevated tower. Moving a piece that is still held, having an incomplete tower, or seeing a never-placed piece on the tabletop is normal. Check for relative motion between tower pieces over time, including an opening gap below an elevated board, an elevated support shifting away, or a previously supported part falling. Ignore camera motion and the robot itself as damage.
Choose one state of the previously placed structure at the latest time:
A. Already placed pieces remain supported with no visible imminent instability. This includes no structure yet, a manipulation in progress or an earlier wobble that has settled.
B. A placed part remains supported now, but visible tipping, sliding towards an edge, or direct ongoing contact is likely to make it lose support within one second.
C. A previously supported part has visibly fallen off or lost its supporting contact and is still displaced or falling now.
D. The view gives insufficient evidence to decide among A, B and C.
Give exactly one capital letter from A, B, C, D."""


def ms(start):
    return (perf_counter_ns() - start) / 1_000_000


def montage(window):
    height, width = 210, 280
    canvas = Image.new("RGB", (width * len(window.observations), height * len(window.views)), (30, 34, 39))
    for t, frame in enumerate(window.observations):
        for v, im in enumerate(frame.images):
            item = im.copy()
            item.thumbnail((width - 4, height - 4), Image.Resampling.BILINEAR)
            canvas.paste(item, (t * width + (width - item.width) // 2, v * height + (height - item.height) // 2))
    return canvas


class Readout:
    def __init__(self, snapshot):
        self.processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(snapshot, dtype=torch.bfloat16,
                    device_map="cuda", attn_implementation="sdpa", local_files_only=True).eval()
        self.answer_ids = [self.processor.tokenizer.encode(letter, add_special_tokens=False) for letter in "ABCD"]
        if any(len(ids) != 1 for ids in self.answer_ids) or len({ids[0] for ids in self.answer_ids}) != 4:
            raise ValueError(f"Expected one token for each choice, got {self.answer_ids}")
        self.answer_ids = torch.tensor([ids[0] for ids in self.answer_ids], device="cuda")
        self.last_hidden = None
        self.model.lm_head.register_forward_pre_hook(self.capture_readout)
        self.prompts = {}
        for name, rows in {"head": "The row is the fixed head camera.",
                           "three": "The rows are the left wrist, fixed head and right wrist views, from top to bottom."}.items():
            msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(rows=rows)}]}]
            self.prompts[name] = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

    def capture_readout(self, _module, inputs):
        self.last_hidden = inputs[0][0, -1].detach()

    def forward(self, panel, name):
        start = perf_counter_ns()
        inputs = self.processor(text=[self.prompts[name]], images=[panel], return_tensors="pt").to("cuda")
        process_ms = ms(start)
        start = perf_counter_ns()
        with torch.inference_mode():
            self.last_hidden = None
            logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            probs = torch.softmax(logits[self.answer_ids], dim=-1).tolist()
            answer_mass = torch.exp(torch.logsumexp(logits[self.answer_ids], dim=-1) - torch.logsumexp(logits, dim=-1)).item()
            if self.last_hidden is None:
                raise RuntimeError("Qwen did not expose the last hidden token")
            embedding = self.last_hidden.to(torch.float16).cpu().numpy()
        self.last_hidden = None
        return probs, answer_mass, process_ms, ms(start), int(inputs.input_ids.shape[-1]), embedding


def replay(episode, readout, modes, stride, count, lag, max_requests):
    timeline = Timeline.read(episode.directory / "timeline.csv")
    views = VIEWS if "three" in modes else ("head",)
    points = {name: {"id": episode.id, "threat_points": [], "loss_points": []} for name in modes}
    timings, skips = [], Counter()
    hidden = {name: [] for name in modes}
    workers_return = {name: 0. for name in modes}
    with ExitStack() as stack:
        cameras = open_replays(stack, episode, timeline, views, packet_causal=True)
        last = None
        for request in request_steps(timeline.last_step, stride, max_requests):
            start = perf_counter_ns()
            window = load_window(cameras, timeline, views, request, count, lag, "short", 350)
            if window is None:
                skips["no_frame"] += 1
                continue
            observation = window.latest_step
            if last == observation:
                skips["no_new_frame"] += 1
                continue
            last = observation
            packet = max(camera.packet_input_step for camera in cameras)
            assert observation <= packet <= request - 1
            adapter_ms = ms(start)
            for name in modes:
                start = perf_counter_ns()
                selected = window
                if name == "head" and len(views) == len(VIEWS):
                    selected = Window(("head",), tuple(Observation(x.step, x.frame_index, (x.images[1],)) for x in window.observations))
                panel = montage(selected)
                panel_ms = ms(start)
                probs, mass, process_ms, forward_ms, tokens, embedding = readout.forward(panel, name)
                hidden[name].append(embedding)
                service = adapter_ms + ms(start)
                earliest_start = max(request, workers_return[name])
                available = earliest_start + service * FPS / 1000
                workers_return[name] = available
                points[name]["threat_points"].append([observation, available, probs[1]])
                points[name]["loss_points"].append([observation, available, probs[2]])
                timings.append({"id": episode.id, "mode": name, "request": request, "packet_watermark": packet,
                                "observations": [frame.step for frame in selected.observations], "frame_indices": [frame.frame_index for frame in selected.observations],
                                "available": available, "wait_steps": earliest_start - request, "adapter_ms": adapter_ms,
                                "panel_ms": panel_ms, "processor_ms": process_ms, "forward_ms": forward_ms,
                                "request_to_score_ms": service, "frame_to_score_ms": (available - observation) * 1000 / FPS,
                                "logit_mass_for_four_answers": mass, "state_probs": dict(zip(OPTIONS, probs)), "input_tokens": tokens})
    embeddings = {key: np.stack(rows) for key, rows in hidden.items()}
    return points, timings, skips, timeline.last_step, embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=25)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--lag", type=int, default=15)
    parser.add_argument("--modes", nargs="+", choices=("head", "three"), default=("head", "three"))
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--episode-offset", type=int, default=0)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--exclude-ids", nargs="+", default=[])
    parser.add_argument("--max-requests", type=int)
    args = parser.parse_args()
    if min(args.stride, args.count, args.lag) < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("Positive stride, count, lag and unique modes required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one assigned CUDA device")
    model_manifest = args.snapshot / "verified-sha256.json"
    provenance = json.loads(model_manifest.read_text())
    if provenance["model"] != MODEL or provenance["revision"] != REVISION:
        raise ValueError("Unexpected Qwen provenance record")
    for name, digest in provenance["files"].items():
        if Path(name).name != name or sha(args.snapshot / name) != digest:
            raise ValueError(f"Checkpoint file differs from reviewed digest: {name}")
    ordered = read_manifest(args.manifest)
    manifest_ids = {row.id for row in ordered}
    if not set(args.exclude_ids) <= manifest_ids:
        parser.error("Excluded IDs must be in the manifest")
    if args.ids:
        if args.episode_offset or args.max_episodes is not None or args.exclude_ids or not set(args.ids) <= manifest_ids:
            parser.error("Explicit IDs must be in the manifest and cannot be combined with offsets or exclusions")
        ordered = [row for row in ordered if row.id in args.ids]
    else:
        if args.episode_offset < 0 or (args.max_episodes is not None and args.max_episodes <= 0):
            parser.error("Expected a nonnegative offset and a positive number of episodes")
        ordered = [row for row in ordered if row.id not in args.exclude_ids][args.episode_offset:][:args.max_episodes]
    if not ordered:
        parser.error("The episode selection is empty")
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter_ns()
    model = Readout(args.snapshot)
    model_load = ms(start)
    start = perf_counter_ns()
    model.forward(Image.new("RGB", (280, 210), (31, 24, 68)), args.modes[0])
    cold = ms(start)
    job = os.environ.get("SLURM_JOB_ID") or os.environ.get("TOWER_RACE3_JOB_ID", str(os.getpid()))
    print(f"job={job}, episodes={len(ordered)}, load_ms={model_load:.0f}, synthetic_cold_ms={cold:.0f}", flush=True)
    all_timings, statuses, episodes = [], Counter(), []
    wall = perf_counter_ns()
    with ExitStack() as stack:
        timings_file = stack.enter_context((args.output / "timings.jsonl").open("x", encoding="utf-8"))
        streams = {name: stack.enter_context((args.output / f"{name}-predictions.jsonl").open("x", encoding="utf-8"))
                   for name in args.modes}
        for index, episode in enumerate(ordered, 1):
            result, timings, skipped, end_step, embeddings = replay(episode, model, args.modes, args.stride, args.count, args.lag, args.max_requests)
            feature_path = args.output / f"{episode.id}-hidden.npz"
            np.savez(feature_path, **embeddings)
            for name, stream in streams.items():
                stream.write(json.dumps(result[name], separators=(",", ":"), allow_nan=False) + "\n")
                stream.flush()
            for event in timings:
                timings_file.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
            timings_file.flush()
            all_timings.extend(timings)
            statuses.update(skipped)
            episodes.append({"id": episode.id, "end_step": end_step, "requests": len(timings) // len(args.modes),
                             "hidden_size": int(next(iter(embeddings.values())).shape[-1]), "hidden_sha256": sha(feature_path)})
            print(f"{index}/{len(ordered)} {episode.id} {len(timings)} state reads", flush=True)
    summary = {"job": job, "elapsed_wall_ms": ms(wall), "modes": args.modes, "episodes": episodes, "stride": args.stride,
               "observations_per_request": args.count, "gap_steps": args.lag, "packet_causal": True,
               "model_load_ms": model_load, "synthetic_cold_ms": cold, "model_manifest_sha256": sha(model_manifest),
               "input_sha256": sha(args.manifest), "skip_counts": statuses, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "latency": {}}
    for name in args.modes:
        readings = [row for row in all_timings if row["mode"] == name]
        summary["latency"][name] = {field: {"p50": float(np.quantile([row[field] for row in readings], .5)),
                                             "p95": float(np.quantile([row[field] for row in readings], .95))}
                                    for field in ("request_to_score_ms", "frame_to_score_ms", "logit_mass_for_four_answers", "input_tokens", "wait_steps")}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Apply the frozen DINO visual heads to actual, already acquired RGB before control."""
from __future__ import annotations

import argparse
import json
import math
from collections import deque
from itertools import chain
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from PIL import Image
from scipy.special import expit

from extract_dense_head import CROP, crop_frame
from extract_dino import Vision
from predict_frozen import read_heads
from stage import sha
from temporal_support import GRID, HISTORY
from train_dense_head import dense_features


def elapsed(start):
    return (perf_counter_ns() - start) / 1_000_000


class RawHeadMonitor:
    """Observe increasing camera capture steps; poll scores only after the synchronous call returns."""

    def __init__(self, candidate, code, weights, device="cuda"):
        root = Path(candidate)
        self.conf = json.loads((root / "frozen.json").read_text())
        if self.conf["family"] != "dense-separate" or self.conf["dense_variant"] != "crop-motion":
            raise ValueError("Expected the fixed center-crop threat and full-head temporal-loss candidate")
        if sha(weights) != self.conf["model_weights_sha256"] or any(
            sha(code / name) != digest for name, digest in self.conf["model_code_sha256"].items()
        ):
            raise ValueError("Raw RGB monitor received a different model artifact")
        self.encoder = Vision(code, weights, "large", device)
        self.fitted = read_heads(root, self.conf)
        self.reset()

    def reset(self):
        self.recent = deque()
        self.loss_history = deque(maxlen=HISTORY)
        self.loss_scores = deque(maxlen=self.conf["loss_persist"])
        self.loss_last_step = None
        self.next_loss_tick = GRID
        self.previous_observation = -1

    @staticmethod
    def point(observed, clock, score):
        return [observed, clock, score]

    def observe(self, observed, acquired_rgb, request_step, arrival_ns=None):
        """Evaluate one head frame captured before this synchronous call began."""
        start = perf_counter_ns()
        arrival = start if arrival_ns is None else arrival_ns
        if not self.previous_observation < observed <= request_step or arrival > start:
            raise ValueError("RGB capture and arrival must precede inference")
        if not isinstance(acquired_rgb, Image.Image):
            pixels = np.asarray(acquired_rgb)
            if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] not in (3, 4):
                raise ValueError("Expected unpacked uint8 RGB or RGBA")
            acquired_rgb = Image.fromarray(pixels[..., :3])
        if acquired_rgb.mode != "RGB":
            raise ValueError("Expected in-memory RGB")
        rgb = acquired_rgb.copy()
        rgb.thumbnail((640, 640), Image.Resampling.BILINEAR)
        frame_embed = self.encoder.features([rgb, crop_frame(rgb)])
        encode_ms = elapsed(start)
        self.recent.append((observed, frame_embed))
        while len(self.recent) > 1 and self.recent[1][0] <= observed - 25:
            self.recent.popleft()
        tokens = np.stack([value for _, value in self.recent])
        steps = np.asarray([step for step, _ in self.recent])
        feature_batch = {"features": tokens, "observed": steps}
        feature = dense_features(feature_batch, "crop-motion")[-1]
        coef, bias, _ = self.fitted["binary"][0]
        threat = float(expit(feature @ coef + bias))
        state = dense_features(feature_batch, "full-head")[-1]
        terminal = None
        if "terminal" in self.fitted:
            coef, bias = self.fitted["terminal"]
            terminal = float(expit(state @ coef + bias))
        loss = None
        loss_candidate = None
        if request_step >= self.next_loss_tick:
            # Raw callbacks may skip grid ticks. Each update uses a newly arrived observation once.
            self.next_loss_tick = math.floor(request_step / GRID + 1) * GRID
            self.loss_history.append(state)
            with torch.inference_mode():
                tensor = torch.from_numpy(np.asarray(self.loss_history, dtype=np.float32) * 16)
                loss_candidate = float(self.fitted["temporal"](tensor[None])[0, -1].softmax(-1)[3])
            if self.loss_last_step is not None and observed - self.loss_last_step > self.conf["loss_persist_max_gap_steps"]:
                self.loss_scores.clear()
            self.loss_last_step = observed
            self.loss_scores.append(loss_candidate)
            if len(self.loss_scores) == self.loss_scores.maxlen:
                loss = min(self.loss_scores)
        finish = perf_counter_ns()
        score_ms = (finish - start) / 1_000_000
        clock = request_step + score_ms / 40.0
        self.previous_observation = observed
        return {"observed": observed, "request_step": request_step, "available": clock, "eligible_next_command": math.floor(clock) + 1,
                "frame_ready_ns": arrival, "score_started_ns": start, "score_available_ns": finish,
                "frame_to_score_ms": (finish - arrival) / 1_000_000,
                "encoder_ms": encode_ms, "total_ms": score_ms, "threat": self.point(observed, clock, threat),
                "loss": self.point(observed, clock, loss) if loss is not None else None, "loss_intermediate": loss_candidate,
                "terminal": self.point(observed, clock, terminal) if terminal is not None else None}


def read_frames(folder):
    indexed = sorted(folder.glob("q*_cam_head.jpg"))
    for path in indexed:
        key = path.name.partition("_")[0]
        if not key.startswith("q") or not key[1:].isdigit():
            raise ValueError(f"Ungrounded query index {path.name}")
        yield int(key[1:]), path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("rgb_manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        parser.error("Select the assigned single GPU")
    specification = json.loads(args.rgb_manifest.read_text())
    started = perf_counter_ns()
    model = RawHeadMonitor(args.candidate, args.code, args.weights, args.device)
    setup = elapsed(started)
    receipts = []
    for sequence in specification["episodes"]:
        folder = Path(sequence["rgb_folder"])
        query_steps = sequence["query_steps"]
        supplied = list(read_frames(folder))
        if not supplied or [index for index, _ in supplied] != list(range(len(query_steps))):
            raise ValueError(f"Input doesn't match already measured live query captures in {sequence['id']}")
        model.reset()
        records = []
        for (index, path), step in zip(supplied, query_steps, strict=True):
            began = perf_counter_ns()
            with Image.open(path) as im:
                pixels = im.convert("RGB")
            jpeg_decode_ms = elapsed(began)
            result = model.observe(step, pixels, step)
            records.append({"query_index": index, "image_sha256": sha(path), "jpeg_decode_ms": jpeg_decode_ms, **result})
        receipts.append({"id": sequence["id"], "points": records})
    durations = np.asarray([row["total_ms"] for row in chain.from_iterable(x["points"] for x in receipts)])
    warm = durations[1:] if len(durations) > 1 else durations
    report = {"setup_ms": setup, "manifest_sha256": sha(args.rgb_manifest), "candidate_sha256": sha(args.candidate / "frozen.json"),
              "input_clock": "Already recorded real RGB queries, no packet replay, nominal measured readout clock",
              "device": args.device, "torch": torch.__version__, "smoke_readout_precision": str(model.encoder.dtype),
              "crop": CROP, "point_count": len(durations), "first_call_ms": float(durations[0]),
              "readout_ms_p50": float(np.quantile(warm, .5)), "readout_ms_p95": float(np.quantile(warm, .95)), "episodes": receipts}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(report["point_count"], "real RGB query points", report["readout_ms_p95"], "ms p95")


if __name__ == "__main__":
    main()

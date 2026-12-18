#!/usr/bin/env python3
"""Verify sealed stock raw frames, independent control clocks, and original consumed ROI pixels."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from replay_native_head import load_capture
from stage import sha
from stock_recorded_arrival import action_clock


def write(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("branch", "capture", "output", "neutral_clock"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--window", nargs=2, type=int, required=True)
    args = parser.parse_args()
    branch = args.branch.resolve(strict=True)
    capture = args.capture.resolve(strict=True)
    if not capture.is_relative_to(branch) or args.window[0] >= args.window[1]:
        parser.error("Capture folder must be the episode inside the specified stock branch")
    seal_path = branch / "stock-finished.json"
    context = branch / "context.json"
    seal = json.loads(seal_path.read_text())
    if seal["context_sha256"] != sha(context):
        raise ValueError("Raw source branch context differs from the stock seal")
    names = ("head-native.json", "head-native.npz", "head-roi.npz", "episode.json")
    fingerprints = {name: sha(capture / name) for name in names}
    if any(seal["files"][name] != digest for name, digest in fingerprints.items()):
        raise ValueError("A sealed raw stock file changed")
    path = capture / "episode.json"
    trace = action_clock(path)
    receipt = json.loads((capture / names[0]).read_text())
    if [receipt["start_step"], receipt["end_step"]] != args.window:
        raise ValueError("The planned native capture window changed")
    write(args.neutral_clock, trace)
    receipt, frames, actions = load_capture(capture, args.neutral_clock)
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "race3/live"))
    from live_monitor import camera_roi

    with np.load(capture / "head-roi.npz", allow_pickle=False) as region:
        observed = dict(zip(region["step"], zip(region["roi"], region["arrival_ns"], strict=True), strict=True))
        for row, frame in zip(receipt["frames"], frames, strict=True):
            target, timing = observed[row["control_step"]]
            if row["pre_encoder_arrival_ns"] != timing or not np.array_equal(camera_roi(cv2, frame), target):
                raise ValueError(f"Full raw differs from exact ROI feature input at {row['control_step']}")
    output = {"stock_seal_sha256": sha(seal_path), "neutral_action_clock_sha256": sha(args.neutral_clock),
              "raw_and_reference_files": fingerprints, "inclusive_capture_steps": args.window,
              "native_shape_hwc": receipt["shape_hwc"], "lossless_raw_frames": len(frames),
              "executed_action_timestamps": len(actions), "same_pre_encoder_arrival_ns_as_monitor": len(frames),
              "exact_roi_rgb_matches": len(frames), "missing_frame_steps": receipt["missing_frame_steps"]}
    write(args.output, output)
    print(f"{len(frames)} exact raw frames and ROI timestamps verified against {len(actions)} executed actions")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Validate recorded raw-frame arrival and determine which stock commands remain before a deadline."""
from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from pathlib import Path
from statistics import median

import numpy as np

from replay_native_head import load_capture
from stage import sha


def timings(data):
    return {"p50": median(data), "p95": float(np.quantile(data, .95)), "max": max(data)} if len(data) else None


def audit(capture, window, service, strides, action_clock=None):
    receipt, images, actions = load_capture(capture, action_clock)
    del images
    origin, close = window
    action_ns = [time for time, _ in actions]
    action_steps = [step for _, step in actions]
    if set(range(origin, close)) - set(action_steps):
        raise ValueError("The real capture must span every action entry in the specified threat window")
    points = receipt["frames"]
    for row in points:
        ns = row["pre_encoder_arrival_ns"]
        i = bisect_right(action_ns, ns) - 1
        if i >= 0 and action_steps[i] != row["control_step"]:
            raise ValueError(f"Capture read occurred in a different action at {row['control_step']}")
        if row["control_step"] > 0 and row["take_action_enter_ns"] > ns:
            raise ValueError(f"Pre-encoder frame capture predates stock action entry for {row['control_step']}")
    output = []
    for stride in strides:
        for duration in service:
            last = 0
            commands = []
            for frame in points:
                step = frame["control_step"]
                if step % stride:
                    continue
                queued = frame["copy_complete_ns"]
                start = max(last, queued)
                last = start + round(duration * 1_000_000)
                after = bisect_right(action_ns, last)
                eligible = action_steps[after] if after < len(actions) else None
                if step >= origin and eligible is not None and eligible < close:
                    commands.append({"obs": step, "next_recorded_action_enter_step": eligible,
                                     "input_ready_ns": queued, "assumed_completion_ns": last,
                                     "time_until_recorded_action_ms": (action_ns[after] - last) / 1e6})
            output.append({"stride_modulo_zero_steps": stride, "assumed_serial_service_ms": duration,
                           "eligible_new_risk_observation_count": len(commands), "opportunities": commands})
    return {"capture_sha256": sha(capture / "head-native.json"), "uncompressed_frames_sha256": receipt["archive_sha256"],
            "action_times_scope": "complete independent trace" if action_clock else "frame-bearing actions covering the specified window",
            "neutral_stock_action_clock_sha256": sha(action_clock) if action_clock else None,
            "window_closed_open": window, "native_shape_hwc": receipt["shape_hwc"], "n_frames": len(points),
            "missing_frame_steps": receipt["missing_frame_steps"], "unexecuted_action_steps": receipt["unexecuted_action_steps"],
            "camera_arrival_to_image_copy_ms": timings([(row["copy_complete_ns"] - row["pre_encoder_arrival_ns"]) / 1e6 for row in points]),
            "capture_started_before_same_action_return": sum(row["take_action_return_ns"] is not None
                                                              and row["pre_encoder_arrival_ns"] < row["take_action_return_ns"] for row in points),
            "actual_action_entry_interval_ms": timings(np.diff(action_ns) / 1e6), "scope": "hypothetical service against measured stock action entry; no dispatched commands",
            "service_experiment": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--window", nargs=2, type=int, required=True)
    parser.add_argument("--action-clock", type=Path, help="The independent neutral stock action times")
    parser.add_argument("--service-ms", type=float, nargs="+", default=(0, 15, 25, 40, 60, 100, 200))
    parser.add_argument("--strides", type=int, nargs="+", default=(1, 2, 5, 10, 25, 50))
    args = parser.parse_args()
    if not 0 <= args.window[0] < args.window[1] or min(args.service_ms) < 0 or min(args.strides) < 1:
        parser.error("Use a valid half-open control window, nonnegative service and positive cadence")
    result = audit(args.capture, args.window, args.service_ms, args.strides, args.action_clock)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(len(result["service_experiment"]), "cadence and service combinations on measured clocks", result["n_frames"], "lossless frames")


if __name__ == "__main__":
    main()

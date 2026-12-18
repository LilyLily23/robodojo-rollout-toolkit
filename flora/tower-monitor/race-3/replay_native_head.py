#!/usr/bin/env python3
"""Replay native stock camera captures and place measured inference on the recorded action clock."""
from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from live_rgb import RawHeadMonitor, elapsed
from stage import sha
from temporal_support import Temporal

SCHEMA = "tower_stock_native_head/v1"


def load_capture(folder, action_clock=None):
    metadata = folder / "head-native.json"
    archive = folder / "head-native.npz"
    receipt = json.loads(metadata.read_text())
    if receipt["schema"] != SCHEMA or receipt["archive_sha256"] != sha(archive):
        raise ValueError("Unexpected stock native capture or changed media")
    rows = receipt["frames"]
    with np.load(archive, allow_pickle=False) as data:
        if any(not np.array_equal(data[key], [row[key] for row in rows]) for key in (
                "control_step", "pre_encoder_arrival_ns", "copy_complete_ns")):
            raise ValueError("The native image array and action trace differ")
        images = data["rgb"]
    n = len(rows)
    if n == 0 or n != receipt["recorded_frames"] or images.shape != (n, *receipt["shape_hwc"]) or images.dtype != np.uint8:
        raise ValueError("Recorded native capture inventory or pixel format differs")
    entries = [(row["take_action_enter_ns"], row["control_step"]) for row in rows if row["control_step"] != 0]
    if action_clock is not None:
        fields = {"step", "take_action_enter_ns", "take_action_return_ns", "head_arrival_ns"}
        clock = json.loads(action_clock.read_text())
        if not isinstance(clock, list) or not clock or any(set(row) != fields for row in clock):
            raise ValueError("Expected a separate neutral list of stock action entry, return and head arrival times")
        by_step = {row["step"]: row for row in clock}
        if len(by_step) != len(clock) or any(b["step"] != 1 + a["step"] for a, b in zip(clock, clock[1:])):
            raise ValueError("The neutral stock action clock has missing or duplicate executed commands")
        for frame in rows:
            if frame["control_step"] == 0:
                continue
            action = by_step[frame["control_step"]]
            if (action["take_action_enter_ns"] != frame["take_action_enter_ns"]
                    or action["take_action_return_ns"] != frame["take_action_return_ns"]
                    or action["head_arrival_ns"] != frame["pre_encoder_arrival_ns"]):
                raise ValueError("Native capture does not match independently recorded action")
        entries = [(row["take_action_enter_ns"], row["step"]) for row in clock]
    if (any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(entries, entries[1:]))
            or any(row["pre_encoder_arrival_ns"] > row["copy_complete_ns"] for row in rows)
            or any(a["copy_complete_ns"] >= b["copy_complete_ns"] for a, b in zip(rows, rows[1:]))):
        raise ValueError("Stock actions and image arrival clocks must be increasing")
    return receipt, images, entries


def load_oof(model, reference_id, threat_root, loss_root, dual_root):
    dual = json.loads((dual_root / "summary.json").read_text())
    head = json.loads((threat_root / "summary.json").read_text())
    tail = json.loads((loss_root / "summary.json").read_text())
    index, = [i for i, fold in enumerate(dual["folds"]) if reference_id in fold["held"]]
    if (set(head["folds"][index]["held_ids"]) != set(dual["folds"][index]["held"])
            or set(tail["folds"][index]["held"]) != set(dual["folds"][index]["held"])):
        raise ValueError("Threat and loss did not hold out the same layout")
    linear = threat_root / f"fold-{index}-heads.npz"
    tcn = loss_root / f"fold-{index}-readout.pt"
    with np.load(linear, allow_pickle=False) as readout:
        model.fitted["binary"][0] = (readout["threat_coef"], readout["threat_bias"], {})
    network = Temporal(2048)
    network.load_state_dict(torch.load(tcn, weights_only=True, map_location="cpu"))
    model.fitted["temporal"] = network.eval()
    model.fitted.pop("terminal", None)
    thresholds = dual["folds"][index]["thresholds"]["conservative-persist2"]
    return {"held_fold": index, "source_report_sha256": sha(dual_root / "summary.json"),
            "head_sha256": sha(linear), "loss_sha256": sha(tcn),
            "thresholds": {channel: thresholds[channel]["threshold"] for channel in ("threat", "loss")}}


def replay(model, receipt, images, entries, stride, thresholds):
    model.reset()
    enter_times = [ns for ns, _ in entries]
    records, completion_ns = [], 0
    first_input = next((row["control_step"] for row in receipt["frames"] if row["control_step"] % stride == 0), None)
    if first_input is None:
        raise ValueError(f"No recorded raw camera observations at stride {stride}")
    for frame, row in zip(images, receipt["frames"], strict=True):
        step = row["control_step"]
        if step % stride:
            continue
        result = model.observe(step, frame, step)
        available = row["copy_complete_ns"]
        start = max(available, completion_ns)
        completion_ns = start + round(1_000_000 * result["total_ms"])
        eligible = bisect_right(enter_times, completion_ns)
        next_command = entries[eligible][1] if eligible < len(entries) else None
        next_enter = enter_times[eligible] if eligible < len(enter_times) else None
        if next_command is not None and next_command <= step:
            raise ValueError("Projected command predates its camera observation")
        records.append({"observation": step, "recorded_pre_encoder_arrival_ns": row["pre_encoder_arrival_ns"],
                        "recorded_frame_ready_ns": available,
                        "projected_cpu_gpu_start_ns": start, "projected_return_ns": completion_ns,
                        "first_recorded_action_after_projected_return": next_command,
                        "first_recorded_action_entry_ns_after_projected_return": next_enter,
                        "spare_ms_before_eligible_entry": (next_enter - completion_ns) / 1e6 if next_enter is not None else None,
                        "recorded_copy_ms": (available - row["pre_encoder_arrival_ns"]) / 1e6,
                        "projected_queue_ms": (start - available) / 1e6,
                        "readout_ms": result["total_ms"], "measured_encoder_plus_adapter_ms": result["encoder_ms"],
                        "next_nominal_40ms_step": result["eligible_next_command"],
                        "full_25_step_motion_context": step >= first_input + 25,
                        "full_140_step_loss_context": step >= first_input + 140,
                        "threat": result["threat"][2], "loss": result["loss"][2] if result["loss"] else None})
    calls = [row["readout_ms"] for row in records]
    warmed = calls[1:] or calls
    crossings = {field: next((row for row in records if row[field] is not None and row[field] > value), None)
                 for field, value in thresholds.items() if value is not None}
    contexts = {"threat": "full_25_step_motion_context", "loss": "full_140_step_loss_context"}
    full_context_crossings = {field: next((row for row in records if row[contexts[field]] and row[field] is not None
                                           and row[field] > value), None) for field, value in thresholds.items() if value is not None}
    return {"stride_steps": stride, "encoded": len(records), "initial_cold_readout_ms": calls[0],
            "warmed_readout_ms_p50": median(warmed), "warmed_readout_ms_p95": float(np.quantile(warmed, .95)),
            "has_recorded_next_action": sum(row["first_recorded_action_after_projected_return"] is not None for row in records),
            "crossings": crossings, "full_context_crossings": full_context_crossings, "points": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("candidate", "capture", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--id", required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--strides", type=int, nargs="+", default=(2,))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--held-layout-readouts", type=Path, nargs=3, metavar=("THREAT", "LOSS", "DUAL"))
    parser.add_argument("--action-clock", type=Path, help="A neutral continuously indexed stock action clock")
    args = parser.parse_args()
    if min(args.strides) <= 0 or (args.device == "cuda" and torch.cuda.device_count() != 1):
        parser.error("Choose positive cadence and assign one device for CUDA")
    receipt, pixels, actions = load_capture(args.capture, args.action_clock)
    start = perf_counter_ns()
    model = RawHeadMonitor(args.candidate, args.code, args.weights, args.device)
    setup = elapsed(start)
    fit = load_oof(model, args.id, *args.held_layout_readouts) if args.held_layout_readouts else None
    results = [replay(model, receipt, pixels, actions, stride, fit["thresholds"] if fit else {}) for stride in args.strides]
    report = {"id": args.id, "capture_manifest_sha256": sha(args.capture / "head-native.json"),
              "recorded_native_sha256": receipt["archive_sha256"], "frozen_candidate_sha256": sha(args.candidate / "frozen.json"),
              "neutral_stock_action_clock_sha256": sha(args.action_clock) if args.action_clock else None,
              "action_times_scope": "complete independent trace" if args.action_clock else "action entries with a captured frame only",
              "held_layout_fit": fit, "setup_ms": setup, "device": args.device,
              "input_arrival_is_actual_stock_capture": True, "execution": "offline raw inference projected onto unchanged recorded action entry times",
              "preceding_native_history_observed": False, "capture_window_inclusive": [receipt["start_step"], receipt["end_step"]],
              "static_motion_history_steps": 25, "loss_history_at_full_context_steps": 140,
              "cadences": results}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    for cadence in results:
        print(cadence["stride_steps"], cadence["encoded"], cadence["warmed_readout_ms_p95"], cadence["crossings"])


if __name__ == "__main__":
    main()

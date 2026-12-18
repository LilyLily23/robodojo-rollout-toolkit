#!/usr/bin/env python3
"""Check actual pre-encoder frame availability in an already recorded development stock branch."""
from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np

from stage import sha


def stats(ns):
    return {label: float(np.quantile(ns, p) / 1e6) for label, p in (("p50", .5), ("p95", .95), ("max", 1.0))} if len(ns) else None


def action_clock(source):
    fields = ("step", "take_action_enter_ns", "take_action_return_ns", "head_arrival_ns")
    metadata = json.loads(source.read_text())
    hook = metadata["step_hook"]
    if hook["schema"] != "tower_race3_live/v1":
        raise ValueError("Expected a stock pre-encoder camera tap")
    clocks = [{field: row[field] for field in fields} for row in hook["action_clock"]]
    if ([row["step"] for row in clocks] != list(range(1, metadata["steps"] + 1))
            or any(a["take_action_return_ns"] > b["take_action_enter_ns"] for a, b in zip(clocks, clocks[1:]))
            or any(row["take_action_return_ns"] < row["take_action_enter_ns"] for row in clocks)):
        raise ValueError("Noncontiguous or unordered stock action clock")
    return clocks


def analyze(clock, start, stop, cadences, services):
    entries = [row["take_action_enter_ns"] for row in clock]
    captures = [(row["step"], row["head_arrival_ns"]) for row in clock if row["head_arrival_ns"] is not None]
    if not 0 < start < stop <= len(entries) + 1 or any(b[1] <= a[1] for a, b in zip(captures, captures[1:])):
        raise ValueError("Wrong scope or unordered camera arrivals")
    for step, ready in captures:
        subsequent = entries[step] if step < len(entries) else None
        if entries[step - 1] > ready or (subsequent is not None and ready > subsequent):
            raise ValueError(f"Recorded head arrival does not belong to the same command {step}")
    eligible = []
    for stride in cadences:
        for delay in services:
            last = 0
            selected = []
            for step, ready in captures:
                if step >= stop:
                    break
                if step % stride:
                    continue
                last = max(last, ready) + round(delay * 1e6)
                idx = bisect_right(entries, last)
                if start <= step < idx + 1 < stop:
                    selected.append({"fresh_observed_step": step, "next_command_step": idx + 1,
                                     "projected_return_ns": last, "ms_left_before_command": (entries[idx] - last) / 1e6})
            eligible.append({"cadence": stride, "serial_service_ms": delay, "eligible": selected})
    around = [{**clock[step - 1], "next_action_ns": entries[step] if step < len(entries) else None,
               "head_to_next_action_ms": (entries[step] - ns) / 1e6 if step < len(entries) else None}
              for step, ns in captures if start - 2 <= step <= stop]
    return {"action_entries": len(entries), "actions_with_head_tap": len(captures),
            "actual_action_to_next_entry_ms": stats(np.diff(entries)),
            "time_between_camera_taps_ms": stats(np.diff([ns for _, ns in captures])),
            "time_from_capture_to_next_action_ms": stats([entries[step] - ns for step, ns in captures if step < len(entries)]),
            "window_closed_open": [start, stop], "around_window": around, "assumed_model_service": eligible}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock_episode", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--export-neutral-clock", type=Path)
    parser.add_argument("--window", type=int, nargs=2, required=True)
    args = parser.parse_args()
    times = action_clock(args.stock_episode)
    output = {"stock_ep_sha256": sha(args.stock_episode), "camera": "actual pre-encoder tap, retained ROI and no retained full-width raw",
              "score": "hypothetical serial latency; no visual candidate output or command switch measured here",
              **analyze(times, *args.window, (1, 2, 5, 10, 25, 50), (0, 15, 25, 40, 60, 100, 200, 400))}
    if args.export_neutral_clock:
        with args.export_neutral_clock.open("x", encoding="utf-8") as f:
            json.dump(times, f, indent=2)
            f.write("\n")
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
    for clock in output["assumed_model_service"]:
        if clock["serial_service_ms"] in (25, 40) and clock["cadence"] in (1, 2, 50):
            print(clock["cadence"], clock["serial_service_ms"], [(p["fresh_observed_step"], p["next_command_step"]) for p in clock["eligible"]])


if __name__ == "__main__":
    main()

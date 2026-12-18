#!/usr/bin/env python3
"""Bound fixed-grid alert opportunities by causally decodable camera observations."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from audit_packet_inputs import FPS, VIEWS, Timeline, open_replays, read_manifest
from stage import sha


def opportunities(episode, risk, strides, budgets, views):
    timeline = Timeline.read(episode.directory / "timeline.csv")
    first, upper = risk
    output = {}
    with ExitStack() as stack:
        cameras = open_replays(stack, episode, timeline, tuple(views), packet_causal=True)
        for request in range(1, min(upper, timeline.last_step + 1)):
            for camera in cameras:
                camera.advance(request - 1)
            newest = min(camera.latest_step for camera in cameras)
            for camera in cameras:
                camera.discard_before(newest)
            if newest < first:
                continue
            for stride in strides:
                if request % stride:
                    continue
                for latency_ms in budgets:
                    name = f"stride{stride}_after{latency_ms}ms"
                    available = request + latency_ms * FPS / 1000
                    command = math.floor(available) + 1
                    if name not in output:
                        output[name] = {"first_fresh_observation": newest, "first_request": request,
                                        "first_available": available, "first_possible_command": command,
                                        "available_in_window": available < upper, "command_in_window": command < upper}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.references.open() as file:
        timed = {row["id"]: row["threat_window"] for line in file if (row := json.loads(line))["threat_window"] is not None
                 and row["split"] == "train"}
    episodes = {episode.id: episode for episode in read_manifest(args.manifest)}
    if not timed or not timed.keys() <= episodes.keys():
        raise ValueError("Timed development ID missing")
    cases = []
    totals = {view: Counter() for view in ("head", "three")}
    strides, ideal_latencies = (1, 2, 5, 10, 25), (0, 25, 100, 250)
    for identifier, risk in sorted(timed.items()):
        row = {"id": identifier, "visible_risk_window": risk}
        for name, views in (("head", ("head",)), ("three", VIEWS)):
            row[name] = values = opportunities(episodes[identifier], risk, strides, ideal_latencies, views)
            for configuration, count in values.items():
                totals[name][configuration] += count["command_in_window"]
        cases.append(row)
    record = {"episodes": len(timed), "modeled_service_ms": ideal_latencies, "stride_steps": strides,
              "input_manifest_sha256": sha(args.manifest), "references_sha256": sha(args.references),
              "using_observation_after_confirmed_risk_and_command_before_loss": totals, "cases": cases}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, allow_nan=False)
        file.write("\n")
    for view, result in totals.items():
        print(view, dict(result))


if __name__ == "__main__":
    main()

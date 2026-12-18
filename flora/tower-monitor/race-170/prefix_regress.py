#!/usr/bin/env python3
"""Compute recent progress regression from causally available FLORA terminal scores."""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from statistics import median
from time import perf_counter_ns

HISTORY_STEPS = 25
CLOCK_HZ = 25


def regress(points, processing_ns=perf_counter_ns):
    """Each point keeps its latest input step and pays for the incremental CPU update."""
    history = deque()
    result, costs = [], []
    previous_available = previous_observed = -1
    for observed, available, risk in points:
        if not (previous_observed <= observed <= available and previous_available <= available
                and math.isfinite(available) and 0 <= risk <= 1):
            raise ValueError("Expected chronological, finite, single-worker FLORA predictions")
        previous_observed, previous_available = observed, available
        start = processing_ns()
        while history and history[0][0] < observed - HISTORY_STEPS:
            history.popleft()
        regret = max(0.0, risk - history[0][1]) if history else 0.0
        while history and history[-1][1] >= risk:
            history.pop()
        history.append((observed, risk))
        cost = processing_ns() - start
        costs.append(cost)
        emitted_at = available + cost * CLOCK_HZ / 1_000_000_000
        if result and emitted_at < result[-1][1]:
            emitted_at = result[-1][1]
        result.append([observed, emitted_at, regret])
    return result, costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines()]
    if not source or len({row["id"] for row in source}) != len(source):
        raise ValueError("Expected unique FLORA episode predictions")
    output, timings = [], []
    for row in source:
        points, costs = regress(row["points"])
        output.append({"id": row["id"], "points": points})
        timings.extend(costs)
    with args.output.open("x", encoding="utf-8") as file:
        for row in output:
            file.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    costs_ms = sorted(cost / 1_000_000 for cost in timings)
    print(json.dumps({"history_steps": HISTORY_STEPS, "count": len(timings),
                      "update_ms_p50": median(costs_ms) if costs_ms else None,
                      "update_ms_p95": costs_ms[math.ceil(0.95 * len(costs_ms)) - 1] if costs_ms else None}))


if __name__ == "__main__":
    main()

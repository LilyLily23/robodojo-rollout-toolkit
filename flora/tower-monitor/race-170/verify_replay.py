#!/usr/bin/env python3
"""Check replay prediction times against every request, packet watermark and media timeline."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from causal_frames import FPS, Timeline, read_manifest, request_steps, sample_steps


def rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def verify(manifest, run):
    episodes = read_manifest(manifest)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    settings = summary["settings"]
    if settings["decode_mode"] != "packet-causal" or settings["schedule"] != "busy-drop":
        raise ValueError("Expected packet-causal replay with one busy-drop worker")
    timings = defaultdict(list)
    for row in rows(run / "timings.jsonl"):
        timings[row["id"]].append(row)
    predictions = list(rows(run / "predictions.jsonl"))
    ids = [episode.id for episode in episodes]
    if ids != [row["id"] for row in predictions] or set(ids) != set(timings):
        raise ValueError("Timing, prediction and manifest IDs differ")
    counts = Counter()
    seen_by_end = 0
    min_capture_after_request = math.inf
    min_ready_after_request = math.inf
    commands = 0
    for episode, prediction in zip(episodes, predictions, strict=True):
        timeline = Timeline.read(episode.directory / "timeline.csv")
        trace = timings[episode.id]
        grid = list(request_steps(timeline.last_step, settings["stride_steps"], settings["limit_requests"]))
        if grid != [row["request_step"] for row in trace]:
            raise ValueError(f"Unexpected request grid in {episode.id}")
        predicted = iter(prediction["points"])
        busy_until = 0.0
        last_requested = -1
        previous_watermark = -1
        for row in trace:
            step, packet_step = row["request_step"], row["packet_input_step"]
            status = row["status"]
            counts[status] += 1
            if not previous_watermark <= packet_step < step:
                raise ValueError(f"Future decoder packet or regressing watermark in {episode.id}/{step}")
            previous_watermark = packet_step
            if status == "busy":
                if (not step < busy_until == row["busy_until_step"]
                        or (settings.get("on_fresh_frame") and row["decoded_step"] <= last_requested)):
                    raise ValueError(f"Unexpected busy drop in {episode.id}/{step}")
                continue
            if status == "no_new_frame":
                if not settings.get("on_fresh_frame") or row["decoded_step"] != last_requested:
                    raise ValueError(f"Unexpected stale-frame skip in {episode.id}/{step}")
                continue
            if status == "no_frame":
                if last_requested >= 0 or step < busy_until:
                    raise ValueError(f"Unexpected unavailable capture in {episode.id}/{step}")
                continue
            if status != "scored" or step < busy_until:
                raise ValueError(f"Unexpected score dispatch in {episode.id}/{step}")
            observed, available, score = next(predicted)
            if settings.get("on_fresh_frame") and not last_requested < observed == row["decoded_step"]:
                raise ValueError(f"Dispatched an old capture in {episode.id}/{step}")
            last_requested = observed
            expected = sample_steps(observed, settings["frames"], settings["frame_gap"], settings["window"])
            if row["inputs"] != [[timeline.primary_frames[k], k] for k in expected]:
                raise ValueError(f"Model RGB input disagrees with timeline in {episode.id}/{step}")
            if not (observed == row["input_step"] <= packet_step < step < available == row["available_step"]
                    and math.isfinite(available) and 0 <= score <= 1
                    and math.isclose(available, step + row["replay_ms"] * FPS / 1000, abs_tol=1e-9)):
                raise ValueError(f"Noncausal benchmark point in {episode.id}/{step}")
            min_capture_after_request = min(min_capture_after_request, step - observed)
            min_ready_after_request = min(min_ready_after_request, available - step)
            busy_until = available
            seen_by_end += available <= timeline.last_step
            commands += math.floor(available) + 1 <= timeline.last_step
        if next(predicted, None) is not None:
            raise ValueError(f"Unmatched prediction in {episode.id}")
    if summary["requests"] != dict(counts) or summary["scores_available_by_end"] != seen_by_end:
        raise ValueError("Summary counters disagree with full request trace")
    return {"episodes": len(ids), "requests": dict(counts), "scores_available_by_end": seen_by_end,
            "scores_with_possible_control_step_by_end": commands,
            "min_request_minus_observed_steps": min_capture_after_request if counts["scored"] else None,
            "min_available_minus_request_steps": min_ready_after_request if counts["scored"] else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.manifest, args.run), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

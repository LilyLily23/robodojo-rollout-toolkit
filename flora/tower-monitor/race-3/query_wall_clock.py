#!/usr/bin/env python3
"""Place already captured q50 image readout on measured stock action times."""
from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from pathlib import Path
from statistics import median

from live_rgb import read_frames
from stage import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("inventory", "readouts", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    encodings = json.loads(args.readouts.read_text())
    if encodings["manifest_sha256"] != sha(args.inventory):
        raise ValueError("The input images are not grounded in the sealed query manifest")
    examples = {row["id"]: row for row in encodings["episodes"]}
    episodes = []
    for row in json.loads(args.inventory.read_text())["episodes"]:
        folder = Path(row["rgb_folder"])
        folder_input = folder.parent / "episode.json"
        hook = json.loads(folder_input.read_text())["step_hook"]
        clocks = hook["action_clock"]
        entries = [p["take_action_enter_ns"] for p in clocks]
        replies = {p["query_step"]: p["returned_ns"] for p in hook["chunk_replies"]}
        if not all(b > a for a, b in zip(entries, entries[1:])) or not all(p["step"] == i for i, p in enumerate(clocks, 1)):
            raise ValueError("Stock action trace does not have expected monotonic clock")
        seen, projections, last_ns = [], [], 0
        for (index, image), step, measure in zip(read_frames(folder), row["query_steps"], examples[row["id"]]["points"], strict=True):
            if measure["observed"] != step or measure["query_index"] != index or measure["image_sha256"] != sha(image):
                raise ValueError(f"Recorded q50 input or step changed at {row['id']} step {step}")
            ready = replies[step]
            arrival = clocks[step - 1]["head_arrival_ns"] if step else None
            if arrival is not None and not arrival <= ready <= entries[step]:
                raise ValueError("Query availability bound disagrees with the stock camera and reply trace")
            duration = measure["total_ms"] + measure["jpeg_decode_ms"]
            begin = max(last_ns, ready)
            last_ns = begin + round(duration * 1_000_000)
            j = bisect_right(entries, last_ns)
            seen.append(step)
            projections.append({"query_step": step, "rgb_sha256": measure["image_sha256"],
                                "pre_encoder_head_arrival_ns": arrival, "known_original_query_metadata_ready_ns": ready,
                                "jpeg_decode_plus_readout_ms": duration, "projected_return_ns": last_ns,
                                "first_measured_action_entry_after_projected_return": j + 1 if j < len(entries) else None,
                                "projected_queue_ms": (begin - ready) / 1e6})
        episodes.append({"id": row["id"], "query_cadence": seen, "stock_episode_sha256": sha(folder_input),
                         "median_recorded_action_interval_ms": median((b - a) / 1e6 for a, b in zip(entries, entries[1:])),
                         "points": projections})
    report = {"scope": "recorded query JPEG replay; archived reply return bounds image availability from above; no commands were dispatched",
              "inventory_sha256": sha(args.inventory), "readouts_sha256": sha(args.readouts), "device": encodings["device"], "episodes": episodes}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    for episode in episodes:
        print(episode["id"], "query frames", len(episode["points"]), "median recorded action interval", episode["median_recorded_action_interval_ms"])


if __name__ == "__main__":
    main()

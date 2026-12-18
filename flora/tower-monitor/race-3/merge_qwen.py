#!/usr/bin/env python3
"""Assemble disjoint Qwen run chunks and verify the complete neutral episode inventory."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from stage import sha


def read_lines(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("chunks", type=Path, nargs="+")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = {item["id"]: item for item in manifest["episodes"]}
    if len(rows) != len(manifest["episodes"]) or not rows:
        raise ValueError("Invalid manifest episode inventory")
    digest = sha(args.manifest)
    fields = ("modes", "stride", "observations_per_request", "gap_steps", "packet_causal", "model_manifest_sha256", "input_sha256")
    fixed, episode_notes = None, {}
    episode_paths, by_mode, costs = {}, {}, []
    statuses = Counter()
    for root in args.chunks:
        current = json.loads((root / "summary.json").read_text())
        observed = {field: current[field] for field in fields}
        if fixed is None:
            fixed = observed
            by_mode = {mode: {} for mode in fixed["modes"]}
        if fixed != observed or not fixed["packet_causal"] or fixed["input_sha256"] != digest:
            raise ValueError(f"Differing Qwen setup in {root}")
        part = {episode["id"]: episode for episode in current["episodes"]}
        if not part.keys() <= rows.keys() or episode_notes.keys() & part.keys() or len(part) != len(current["episodes"]):
            raise ValueError(f"Unexpected or overlapping episodes in {root}")
        for key, episode in part.items():
            path = root / f"{key}-hidden.npz"
            if sha(path) != episode["hidden_sha256"]:
                raise ValueError(f"Qwen feature fingerprint mismatch for {key}")
            episode_paths[key] = str(path)
        episode_notes.update(part)
        for mode, values in by_mode.items():
            loaded = list(read_lines(root / f"{mode}-predictions.jsonl"))
            if {r["id"] for r in loaded} != part.keys() or len(loaded) != len(part):
                raise ValueError(f"Incorrect predictions inventory in {root} / {mode}")
            for row in loaded:
                count = part[row["id"]]["requests"]
                if len(row["threat_points"]) != count or len(row["loss_points"]) != count:
                    raise ValueError("Incomplete dual-channel Qwen predictions")
                values[row["id"]] = row
        costs.append({"directory": str(root), "summary_sha256": sha(root / "summary.json"), "job": current["job"],
                      "wall_ms": current["elapsed_wall_ms"], "setup_ms": current["model_load_ms"],
                      "peak_reserved_bytes": current["peak_reserved_bytes"]})
        statuses.update(current["skip_counts"])
    if episode_notes.keys() != rows.keys():
        raise ValueError(f"{rows.keys() - episode_notes.keys()} expected IDs missing")
    args.output.mkdir(parents=True, exist_ok=False)
    checks = {}
    for mode, predictions in by_mode.items():
        path = args.output / f"{mode}-predictions.jsonl"
        with path.open("x", encoding="utf-8") as handle:
            for key in rows:
                handle.write(json.dumps(predictions[key], separators=(",", ":"), allow_nan=False) + "\n")
        checks[mode] = sha(path)
    measurements = {mode: [] for mode in by_mode}
    with (args.output / "timings.jsonl").open("x", encoding="utf-8") as handle:
        for root in args.chunks:
            for row in read_lines(root / "timings.jsonl"):
                measurements[row["mode"]].append(row)
                handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    latency = {}
    for mode, elapsed in measurements.items():
        if sum(row["requests"] for row in episode_notes.values()) != len(elapsed):
            raise ValueError("Chunk timing counts differ from episode receipts")
        latency[mode] = {field: {"p50": float(np.quantile([row[field] for row in elapsed], .5)),
                                 "p95": float(np.quantile([row[field] for row in elapsed], .95))}
                         for field in ("request_to_score_ms", "frame_to_score_ms", "logit_mass_for_four_answers", "input_tokens", "wait_steps")}
    out = {**fixed, "job": "+".join(row["job"] for row in costs), "episodes": [episode_notes[key] for key in rows],
           "hidden_files": episode_paths, "skip_counts": statuses,
           "predictions_sha256": checks, "timings_sha256": sha(args.output / "timings.jsonl"), "latency": latency,
           "chunks": costs}
    (args.output / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"Assembled {len(episode_notes)} Qwen episodes and {sum(map(len,measurements.values()))} two-channel semantic reads")


if __name__ == "__main__":
    main()

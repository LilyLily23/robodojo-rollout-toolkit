#!/usr/bin/env python3
"""Validate a frozen visual replay with only the neutral mapping and derived I/O."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from stage import sha


def jsonl(path):
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    receipt = json.loads((root / "vision/receipt.json").read_text())
    mapping = json.loads((root / "media/mapping.json").read_text())["mapping"]
    dino = json.loads((root / "embeddings/summary.json").read_text())
    image_steps = {x["id"]: x["steps"] for x in dino["files"]}
    durations = {record["id"]: image_steps[key] for key, record in mapping.items()}
    if len(durations) != receipt["episodes"] or receipt["feature_run_sha256"] != sha(root / "embeddings/summary.json"):
        raise ValueError("Feature, scoring, and media inventories disagree")
    all_rows, loss_only = [jsonl(root / f"vision/{name}") for name in ("predictions.jsonl", "loss-only-predictions.jsonl")]
    if not all_rows.keys() == loss_only.keys() == durations.keys():
        raise ValueError("Submission differs from offered neutral data")
    results = {}
    for channel in ("threat", "loss", "terminal"):
        field = f"{channel}_points"
        summary = Counter()
        for key, row in all_rows.items():
            if loss_only[key] != {"id": key, "threat_points": [], "loss_points": row["loss_points"]}:
                raise ValueError(f"Loss-only ablation has different points in {key}")
            points, end = row[field], durations[key]
            for index, (observation, available, probability) in enumerate(points):
                if not (0 <= observation <= end and observation <= available and math.isfinite(available) and 0 <= probability <= 1
                        and (not index or points[index - 1][1] <= available)):
                    raise ValueError(f"Invalid derived {channel} point {key}/{index}")
                summary["points"] += 1
                summary["ready_in_episode"] += available <= end
                summary["ready_by_end_plus_25"] += available <= end + 25
            summary["episodes_with_scores"] += bool(points)
        if summary["points"] != receipt["candidate_streams"][channel]:
            raise ValueError("Derived point count disagrees with published receipt")
        results[channel] = summary
    report = {"frozen_config_sha256": receipt["candidate_sha256"], "episodes": len(durations), "matched_loss_only": True,
              "receipt_sha256": sha(root / "vision/receipt.json"), "coverage_by_channel": results}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

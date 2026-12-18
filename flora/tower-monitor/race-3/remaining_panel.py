#!/usr/bin/env python3
"""Build disjoint remaining neutral inputs and assemble separately audited panel streams."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stage import sha


def load(path):
    rows = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            key = record["id"]
            if key in rows:
                raise ValueError(f"Duplicate neutral ID {key}")
            rows[key] = record
    return rows


def write_rows(output, rows):
    with output.open("x", encoding="utf-8") as handle:
        for key, data in sorted(rows.items()):
            handle.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


def prepare(args):
    input_records = {}
    for split, total_size, prior_size in (("cal", 125, 25), ("blind", 145, 29)):
        full_path, prior_path = args.release / f"{split}.jsonl", args.release / f"{split}-r04.jsonl"
        full, prior = load(full_path), load(prior_path)
        if (len(full) != total_size or len(prior) != prior_size or not prior.keys() <= full.keys()
                or any(full[key] != row for key, row in prior.items())):
            raise ValueError(f"Original r04 inventory differs from the complete {split} panel")
        remainder = {key: {name: value[name] for name in ("id", "videos", "timeline_csv", "steps")}
                     for key, value in full.items() if key not in prior}
        input_records[split] = (full_path, prior_path, remainder)
    args.output.mkdir(parents=True, exist_ok=False)
    result = {}
    for split, (full_path, prior_path, remainder) in input_records.items():
        target = args.output / f"{split}-remaining.jsonl"
        write_rows(target, remainder)
        result[split] = {"neutral_full_source_sha256": sha(full_path), "approved_r04_source_sha256": sha(prior_path),
                         "remaining_neutral_sha256": sha(target), "episodes": len(remainder)}
    (args.output / "staging-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Prepared 100 calibration plus 116 held replay-only entries")


def merge(args):
    formal_sources = [args.r04, args.remaining]
    receipts = [json.loads((path / "receipt.json").read_text()) for path in formal_sources]
    if len({record["candidate_sha256"] for record in receipts}) != 1 or [row["episodes"] for row in receipts] != [54, 216]:
        raise ValueError("Need disjoint R04 and remaining candidate outputs from one frozen hash")
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"frozen_sha256": receipts[0]["candidate_sha256"], "parts": [
        {"job": record["feature_job"], "episodes": record["episodes"], "receipt_sha256": sha(path / "receipt.json")}
        for path, record in zip(formal_sources, receipts, strict=True)]}
    for name in ("predictions.jsonl", "loss-only-predictions.jsonl", "readout-timings.jsonl"):
        result = {}
        for folder, receipt in zip(formal_sources, receipts, strict=True):
            source = folder / name
            if sha(source) != receipt["output_sha256"][name]:
                raise ValueError(f"Changed neutral prediction shard {source}")
            rows = load(source)
            if len(rows) != receipt["episodes"] or result.keys() & rows.keys():
                raise ValueError(f"Incorrect part or overlapping predictions in {folder}")
            result.update(rows)
        output = args.output / name
        write_rows(output, result)
        summary[name] = {"sha256": sha(output), "episodes": len(result)}
    (args.output / "receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Merged 270 neutral episodes from the unchanged frozen candidate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    neutral = commands.add_parser("prepare")
    neutral.add_argument("release", type=Path)
    neutral.add_argument("output", type=Path)
    neutral.set_defaults(function=prepare)
    complete = commands.add_parser("merge")
    complete.add_argument("r04", type=Path)
    complete.add_argument("remaining", type=Path)
    complete.add_argument("output", type=Path)
    complete.set_defaults(function=merge)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()

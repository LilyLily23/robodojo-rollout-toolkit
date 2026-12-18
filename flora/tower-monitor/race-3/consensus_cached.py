#!/usr/bin/env python3
"""Join the two neutral v2 CPU readouts of packet-audited frozen v1 embeddings."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_consensus_clocks import read_rows
from stage import sha

SIZES = {"r04": 54, "remaining": 216}
OUTPUTS = ("predictions.jsonl", "loss-only-predictions.jsonl", "vote-clocks.jsonl")


def inputs(candidate, root, count):
    meta_path = root / "embeddings/summary.json"
    metadata = json.loads(meta_path.read_text())
    mapping = json.loads((root / "media/mapping.json").read_text())
    packet = json.loads((root / "packet-audit.json").read_text())
    lengths = {row["id"]: row["steps"] for row in mapping["mapping"].values()}
    if (not metadata["packet_causal"] or packet["mode"] != "dino-dense" or not
            (metadata["episodes"] == packet["packet_causal_verified"]["episodes"] == len(lengths) == count)
            or packet["run_summary_sha256"] != sha(meta_path)
            or metadata["input_manifest_sha256"] != packet["input_manifest_sha256"]
            or metadata["input_manifest_sha256"] != mapping["manifest_sha256"]
            or metadata["weights_sha256"] != candidate["model_weights_sha256"]
            or metadata["stride_steps"] != candidate["encoder_stride_steps"]
            or len(metadata["files"]) != count
            or any(set(row) != {"id", "steps", "media_sha256"} for row in mapping["mapping"].values())):
        raise ValueError(f"Unexpected packet-audited video feature inventory: {root}")
    return lengths, metadata


def check(paths, config):
    lengths = [inputs(config, paths[part], count)[0] for part, count in SIZES.items()]
    if lengths[0].keys() & lengths[1].keys():
        raise ValueError("Duplicate neutral episode between the independently audited batches")
    return dict(lengths[0], **lengths[1])


def merge(args, config, paths, lengths):
    candidate_hash = sha(args.candidate / "frozen.json")
    merged = {f: {} for f in OUTPUTS}
    split_receipt = {}
    for part, count in SIZES.items():
        directory = args.output / part
        receipt_path = directory / "receipt.json"
        receipt = json.loads(receipt_path.read_text())
        audit = json.loads((directory / "vote-audit.json").read_text())
        prior = paths[part]
        if (receipt["candidate_sha256"] != candidate_hash or audit["candidate_sha256"] != candidate_hash
                or receipt["episodes"] != count or audit["episodes"] != count
                or receipt["feature_run_sha256"] != sha(prior / "embeddings/summary.json")
                or audit["predictions_sha256"] != receipt["output_sha256"][OUTPUTS[0]]):
            raise ValueError(f"The vote clock audit or feature provenance differs for {part}")
        for name in OUTPUTS:
            target = directory / name
            if sha(target) != receipt["output_sha256"][name]:
                raise ValueError(f"A recorded neutral {part} output changed: {name}")
            rows = read_rows(target)
            if len(rows) != count or merged[name].keys() & rows.keys():
                raise ValueError(f"Unequal coverage or overlapping neutral {part} ID: {name}")
            merged[name].update(rows)
        split_receipt[part] = {"episodes": count, "prediction_receipt_sha256": sha(receipt_path),
                               "packet_audit_sha256": sha(prior / "packet-audit.json"), "source_clock_job": receipt["feature_job"],
                               "consensus_vote_audit_sha256": sha(directory / "vote-audit.json"),
                               "consensus_vote_sets": audit["vote_counts"]}
    streams, ablated, _ = (merged[name] for name in OUTPUTS)
    if any(rows.keys() != lengths.keys() for rows in merged.values()):
        raise ValueError("The combined readouts differ from the 270 expected neutral IDs")
    counts = {ch: Counter() for ch in ("threat", "loss")}
    for key, prediction in streams.items():
        if ablated[key] != {**prediction, "threat_points": []}:
            raise ValueError(f"Loss-only ablation changed a score or timestamp: {key}")
        end = lengths[key]
        for channel, record in counts.items():
            points = prediction[f"{channel}_points"]
            record["episodes_with_signals"] += bool(points)
            for observed, ready, score in points:
                if not (0 <= observed <= end and observed <= ready and 0.0 <= score <= 1.0):
                    raise ValueError(f"Invalid combined score or clock in {key}")
                record["points"] += 1
                record["ready_in_episode"] += ready <= end
                record["ready_by_end_plus_25"] += ready <= end + 25
    for name, rows in merged.items():
        with (args.output / name).open("x", encoding="utf-8") as file:
            for key in sorted(rows):
                file.write(json.dumps(rows[key], allow_nan=False, separators=(",", ":")) + "\n")
    report = {"episodes": len(lengths), "candidate_sha256": candidate_hash, "matched_loss_ablation": True,
              "predictions_are_neutral_only": True, "strict_frozen_dispatch_threshold": config["dispatch_cutoff_strict_gt"],
              "cpu_only": True, "part_receipts": split_receipt, "coverage_by_channel": counts,
              "output_sha256": {name: sha(args.output / name) for name in OUTPUTS}}
    with (args.output / "receipt.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Independently clock-audited {len(lengths)} neutral dual and ablated consensus episodes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "merge"))
    for name in ("candidate", "r04", "remaining"):
        parser.add_argument(name, type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    config = json.loads((args.candidate / "frozen.json").read_text())
    paths = {part: getattr(args, part) for part in SIZES}
    lengths = check(paths, config)
    if args.action == "merge":
        if args.output is None:
            parser.error("Provide the new combined output folder")
        merge(args, config, paths, lengths)
    else:
        print(f"Verified input feature and packet clocks for {len(lengths)} neutral episodes")


if __name__ == "__main__":
    main()

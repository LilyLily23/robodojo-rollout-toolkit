#!/usr/bin/env python3
"""Report paired uncertainty across independent selector/layout groups in development."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from stage import sha
from train_dino import read_reference, read_rows, score_case, validate

CHANNELS = ("threat", "loss")
STATS = ("timely_threat", "confirmed_loss", "joint_false_alarm", "new_risk_frame_command_in_window")


def counts(row, result):
    window = row["threat_window"]
    crossing = result["threat"]["first_alarm"]
    fresh = bool(window and crossing and window[0] <= crossing[0] and window[0] <= math.floor(crossing[1]) + 1 < window[1])
    return (
        (window is not None, result["threat"]["outcome"] == "confirmed"),
        (row["loss_window"] is not None, result["loss"]["outcome"] == "confirmed"),
        (row["target"] == "negative", row["target"] == "negative" and result["any_alarm"]),
        (window is not None, fresh),
    )


def interval(samples):
    return [float(q) for q in np.nanquantile(samples, [.025, .975])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("references", "layouts", "first_report", "first_predictions", "second_predictions", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    p1, p2 = (read_rows(path) for path in (args.first_predictions, args.second_predictions))
    validate(refs, p1)
    validate(refs, p2)
    first = json.loads(args.first_report.read_text())
    if first["reference_sha256"] != sha(args.references) or first["layout_sha256"] != sha(args.layouts):
        raise ValueError("First fixed development settings do not match the methods' layout source")
    thresholds = {key: fold["thresholds"]["conservative-persist2"] for fold in first["folds"] for key in fold["held"]}
    second_cutoffs = {channel: {"threshold": 0.0} for channel in CHANNELS}
    groups = sorted({(row["selector"], row["layout"]) for row in refs.values()})
    index = {group: i for i, group in enumerate(groups)}
    cube = np.zeros((len(groups), 2, len(STATS), 2), dtype=np.int16)
    for key, row in refs.items():
        i = index[(row["selector"], row["layout"])]
        cube[i, 0] += counts(row, score_case(row, p1[key], thresholds[key]))
        cube[i, 1] += counts(row, score_case(row, p2[key], second_cutoffs))
    rng = np.random.default_rng(261127)
    draws = rng.choice(len(groups), (6000, len(groups)), replace=True)
    totals = cube.sum(0)
    sampled = cube[draws].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = sampled[..., 1] / sampled[..., 0]
    paired = rates[:, 1] - rates[:, 0]
    result = {}
    for j, name in enumerate(STATS):
        result[name] = {"first_candidate": {"count": totals[0,j,1].item(), "n": totals[0,j,0].item(), "95_percent": interval(rates[:,0,j])},
                        "consensus_candidate": {"count": totals[1,j,1].item(), "n": totals[1,j,0].item(), "95_percent": interval(rates[:,1,j])},
                        "paired_delta_consensus_minus_first_95_percent": interval(paired[:,j])}
    report = {"scope": "Development-only, 6,000 paired bootstrap resamples by (selector, layout), frozen development predictions",
              "groups": len(groups), "reference_sha256": sha(args.references), "first_predictions_sha256": sha(args.first_predictions),
              "consensus_predictions_sha256": sha(args.second_predictions), "results": result}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

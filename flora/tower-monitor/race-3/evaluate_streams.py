#!/usr/bin/env python3
"""Apply the same held layouts and calibration partitions to fixed vision streams."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from stage import sha
from train_dino import CHANNELS, calibrate, partition, read_reference, read_rows, score_case, subgroups, summarize, validate


def persistent(points, length, max_gap):
    buffer, output = [], []
    for index, (observed, available, score) in enumerate(points):
        if index and not 0 < observed - points[index - 1][0] <= max_gap:
            buffer.clear()
        buffer.append(score)
        if len(buffer) > length:
            buffer.pop(0)
        if len(buffer) == length:
            output.append([observed, available, min(buffer)])
    return output


def predicted_intervention(references, outcomes):
    counts = Counter()
    rows = []
    for key, case in sorted(outcomes.items()):
        ref = references[key]
        arrival = case["threat"]["first_alarm"]
        window = ref["threat_window"]
        command = math.floor(arrival[1]) + 1 if arrival else None
        if window is not None:
            fresh = arrival is not None and arrival[0] >= window[0]
            inside = command is not None and window[0] <= command < window[1]
            counts["timed_episodes"] += 1
            counts["first_possible_command_in_threat_window"] += inside
            counts["in_window_and_observed_confirmed_risk"] += inside and fresh
        rows.append({"id": key, "first_threat_obs_ready_score": arrival, "first_possible_command": command,
                     "threat_window": window, "first_loss_alarm": case["loss"]["first_alarm"],
                     "label_dispositions": ref["risk_dispositions"]})
    return {"counts": counts, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--cal-folds", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--persist-loss", type=int, default=1)
    parser.add_argument("--persist-threat", type=int, default=1)
    parser.add_argument("--max-gap", type=int, default=12)
    args = parser.parse_args()
    if min(args.persist_loss, args.persist_threat, args.max_gap) < 1:
        parser.error("Persistence length and observation gap must be positive")
    refs = read_reference(args.references, args.layouts)
    raw = read_rows(args.predictions)
    validate(refs, raw)
    predictions = {}
    for key, row in raw.items():
        predictions[key] = {"id": key}
        for channel, length in zip(CHANNELS, (args.persist_threat, args.persist_loss)):
            points = row[f"{channel}_points"]
            predictions[key][f"{channel}_points"] = persistent(points, length, args.max_gap) if length > 1 else points
    folds = partition(refs)
    notes, results, without_compute, grids = [], {}, {}, {str(value): {} for value in (0.0, .05, .15, .2)}
    for index, held in enumerate(folds):
        cal = sorted(key for offset in range(1, args.cal_folds + 1) for key in folds[(index + offset) % len(folds)])
        held_groups = {(refs[k]["selector"], refs[k]["layout"]) for k in held}
        if any((refs[k]["selector"], refs[k]["layout"]) in held_groups for k in cal):
            raise RuntimeError("Calibration and held layouts intersect")
        cal_refs = {key: refs[key] for key in cal}
        fixed = calibrate(cal_refs, predictions)
        notes.append({"held_ids": held, "cal_ids": cal, "thresholds": fixed})
        for key in held:
            row = predictions[key]
            results[key] = score_case(refs[key], row, fixed)
            effect = {f"{ch}_points": sorted([o, o, p] for o, _, p in row[f"{ch}_points"]) for ch in CHANNELS}
            without_compute[key] = score_case(refs[key], effect, fixed)
        for budget, scored in grids.items():
            diagnostic = calibrate(cal_refs, predictions, budget=float(budget))
            scored.update({key: score_case(refs[key], predictions[key], diagnostic) for key in held})
    report = {"method": args.name, "source_predictions_sha256": sha(args.predictions), "reference_sha256": sha(args.references),
              "layout_sha256": sha(args.layouts), "cal_layout_folds": args.cal_folds,
              "minimum_consecutive_loss": args.persist_loss, "minimum_consecutive_threat": args.persist_threat,
              "layout_folds": notes, "result": summarize(refs, results), "observation_only": summarize(refs, without_compute),
              "subgroups": subgroups(refs, results), "planned_e": predicted_intervention(refs, results),
              "budgets": {value: summarize(refs, outcomes) for value, outcomes in grids.items()}}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    metrics = report["result"]
    print(f"{args.name} threat={metrics['threat']['recall']}, loss={metrics['loss']['recall']}, false alarms={metrics['joint_false_alarm']}")


if __name__ == "__main__":
    main()

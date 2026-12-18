#!/usr/bin/env python3
"""Compare actual replay scores by holding out each train layout at threshold fitting."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BENCHMARK))
from score import first_alarm_point, outcome, read_jsonl, sha256, summarize, validate_row

BUDGET = 0.10


def group(row):
    return row["selector"], row["layout"]


def threshold(negative_maxima):
    if not negative_maxima:
        raise ValueError("At least one training negative layout is required")
    ordered = sorted(negative_maxima)
    return ordered[len(ordered) - math.floor(BUDGET * len(ordered)) - 1]


def compare(references, predictions, splits):
    if set(references) != set(predictions):
        raise ValueError("Development prediction IDs do not match all development references")
    negative_fits = {}
    for key, reference in references.items():
        if reference["split"] != "train" or reference["round"] < 3:
            raise ValueError("Only new train-layout development references may be scored here")
        points = predictions[key]["points"]
        validate_row(reference, points, splits)
        if reference["target"] == "negative":
            available = [value for _, time, value in points if time <= reference["steps"]]
            if not available:
                raise ValueError(f"Missing available scores for training negative {key}")
            negative_fits[key] = max(available)

    cases, details = [], []
    for key, reference in references.items():
        points = predictions[key]["points"]
        layout = group(reference)
        other_layouts = [value for episode, value in negative_fits.items() if group(references[episode]) != layout]
        cutoff = threshold(other_layouts)
        point = first_alarm_point(points, cutoff, reference["steps"])
        observed, ready, score = point if point else (None, None, None)
        loss = reference.get("loss_step")
        command = math.floor(ready) + 1 if ready is not None else None
        result = {
            "id": key, "target": reference["target"], "window": reference["window"],
            "outcome": outcome(reference, ready), "first_alarm": ready, "alarm_input_step": observed,
            "alarm_score": score, "held_layout_cutoff": cutoff, "fit_negative_count": len(other_layouts),
            "first_possible_command_step": command,
            "lead_steps": loss - ready if loss is not None and ready is not None else None,
            "command_lead_steps": loss - command if loss is not None and command is not None else None,
        }
        if reference["window"] is not None:
            left, right = reference["window"]
            result["score_count_in_window"] = sum(left <= time <= right for _, time, _ in points)
            result["command_count_in_window"] = sum(left <= math.floor(time) + 1 <= right for _, time, _ in points)
            confirmed = reference.get("risk_confirmed_by_step")
            if confirmed is not None:
                result["risk_confirmed_by_step"] = confirmed
                result["score_count_with_visible_risk_in_window"] = sum(
                    left <= time <= right and observation >= confirmed for observation, time, _ in points
                )
        details.append(result)
        cases.append((reference, points, result))
    return {
        "held_layout": summarize(cases),
        "score_points_in_windows": sum(item.get("score_count_in_window", 0) for item in details),
        "command_points_in_windows": sum(item.get("command_count_in_window", 0) for item in details),
        "windows_with_score_after_visible_risk": sum(item.get("score_count_with_visible_risk_in_window", 0) > 0
                                                     for item in details),
        "cases": details,
    }


def rank(report):
    metrics = report["held_layout"]
    false_alarm = metrics["episode_false_alarm"]
    timely = metrics["timely_recall"]
    in_budget = false_alarm["numerator"] <= math.floor(BUDGET * false_alarm["denominator"])
    return (in_budget, timely["numerator"], -false_alarm["numerator"],
            metrics["scores_available_in_window"]["numerator"], -report["replay_p95_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("--run", action="append", nargs=3, metavar=("NAME", "PREDICTIONS", "SUMMARY"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    references = read_jsonl(args.references)
    splits = json.loads((BENCHMARK / "layout_splits.json").read_text(encoding="utf-8"))["selectors"]
    reports = {}
    for name, predictions_arg, summary_arg in args.run:
        if name in reports:
            raise ValueError(f"Duplicate method label: {name}")
        predictions_path = Path(predictions_arg)
        summary_path = Path(summary_arg)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        report = compare(references, read_jsonl(predictions_path), splits)
        report["replay_p95_ms"] = summary["real_replay_ms"]["replay_ms"]["p95"]
        report["predictions_sha256"] = sha256(predictions_path)
        report["summary_sha256"] = sha256(summary_path)
        reports[name] = report
    result = {
        "scope": "new train layouts only",
        "development_references_sha256": sha256(args.references),
        "held_layout_negative_budget": BUDGET,
        "selection_order": ["meets episode false alarm budget", "timely first alarms", "fewer false alarms",
                            "episodes with a score in the window", "lower replay latency p95"],
        "selected_configuration": max(reports, key=lambda name: rank(reports[name])),
        "runs": reports,
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({"selected_configuration": result["selected_configuration"],
                      "held_layout": {name: item["held_layout"] for name, item in reports.items()}}, indent=2))


if __name__ == "__main__":
    main()

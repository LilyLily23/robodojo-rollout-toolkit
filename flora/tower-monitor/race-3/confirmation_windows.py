#!/usr/bin/env python3
"""Measure how a second, later RGB observation changes candidate intervention opportunities."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from evaluate_streams import persistent, predicted_intervention
from stage import sha
from train_dino import CHANNELS, read_reference, read_rows, score_case, subgroups, summarize, validate


def dispatch(point):
    return math.floor(point[1]) + 1 if point else None


def split_passes(references, scores):
    cases = [(key, row, scores[key]) for key, row in references.items() if row["success"] is True]
    cohorts = {
        "all_successful": lambda ref: True,
        "accepted_simulator_success": lambda ref: ref["terminal_source"] == "accepted_sim_verdict",
        "successful_and_adjudicated_no_loss": lambda ref: ref["target"] == "negative",
        "successful_with_confirmed_structural_loss": lambda ref: ref["target"] == "positive",
        "successful_with_unknown_structural_outcome": lambda ref: ref["target"] == "unknown",
    }
    result = {}
    for name, predicate in cohorts.items():
        selected = [(key, ref, score) for key, ref, score in cases if predicate(ref)]
        result[name] = {"episodes": len(selected), "any_alarm": sum(score["any_alarm"] for _, _, score in selected),
                        "by_channel": {ch: sum(bool(score[ch]["first_alarm"]) for _, _, score in selected) for ch in CHANNELS},
                        "alerted_ids": [key for key, _, score in selected if score["any_alarm"]]}
    return result


def command_class(point, reference):
    if point is None:
        return "no_crossing"
    start, stop = reference["threat_window"]
    step = dispatch(point)
    if step < start:
        return "command_before_window"
    if step >= stop:
        return "command_at_or_after_loss_boundary"
    return "new_visible_risk_and_in_window" if point[0] >= start else "older_observation_and_in_window"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    predictions = read_rows(args.predictions)
    validate(refs, predictions)
    cuts = {channel: {"threshold": 0.0} for channel in CHANNELS}
    initial = {key: score_case(ref, predictions[key], cuts) for key, ref in refs.items()}
    report = {"scope": "development only, identical four-vote consensus and loss stream in all cases",
              "no_simulation_branches": True, "source_predictions_sha256": sha(args.predictions),
              "references_sha256": sha(args.references), "layouts_sha256": sha(args.layouts), "tests": {}}
    for confirmations, gap in ((1, None), (2, 5), (2, 9), (3, 5)):
        points = predictions if confirmations == 1 else {
            key: {**row, "threat_points": persistent(row["threat_points"], confirmations, gap)} for key, row in predictions.items()}
        outcomes = {key: score_case(ref, points[key], cuts) for key, ref in refs.items()}
        cases = []
        partition = Counter()
        mechanisms = {}
        for key, ref in refs.items():
            if ref["threat_window"] is None:
                continue
            first = initial[key]["threat"]["first_alarm"]
            alarm = outcomes[key]["threat"]["first_alarm"]
            if first and alarm and alarm[1] < first[1]:
                raise ValueError(f"Confirmation cannot move forward in time: {key}")
            situation = command_class(alarm, ref)
            partition[situation] += 1
            mechanisms.setdefault(str(ref["mechanism"]), Counter())[situation] += 1
            confirm_inputs = []
            if alarm:
                ix, = [i for i, score in enumerate(predictions[key]["threat_points"]) if score[:2] == alarm[:2]]
                confirm_inputs = predictions[key]["threat_points"][ix + 1 - confirmations:ix + 1]
                if (len(confirm_inputs) != confirmations or any(point[2] <= 0.0 for point in confirm_inputs)
                        or (gap is not None and any(not 0 < b[0] - a[0] <= gap for a, b in zip(confirm_inputs, confirm_inputs[1:])))):
                    raise ValueError(f"Invalid supporting confirmation clocks for {key}")
            cases.append({"id": key, "mechanism": ref["mechanism"], "threat_window": ref["threat_window"],
                          "initial_nominal_command": dispatch(first), "nominal_command": dispatch(alarm),
                          "confirmed_delay_steps": dispatch(alarm) - dispatch(first) if first and alarm else None,
                          "confirmed_points": confirm_inputs, "command_class": situation})
        name = "first" if confirmations == 1 else f"{confirmations}_consecutive_with_max_gap_{gap}"
        report["tests"][name] = {"summary": summarize(refs, outcomes), "command_window_at_first_alarm": partition,
                                 "command_window_by_mechanism": mechanisms, "subgroups": subgroups(refs, outcomes),
                                 "task_pass_subgroups": split_passes(refs, outcomes),
                                 "planned_e_counts": predicted_intervention(refs, outcomes)["counts"], "timed_cases": cases}
    with args.output.open("x", encoding="utf-8") as sink:
        json.dump(report, sink, indent=2, allow_nan=False)
        sink.write("\n")
    for name, data in report["tests"].items():
        print(name, dict(data["command_window_at_first_alarm"]), data["task_pass_subgroups"]["accepted_simulator_success"])


if __name__ == "__main__":
    main()

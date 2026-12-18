#!/usr/bin/env python3
"""Audit first alarms around confirmed reversible events and ordinary terminal failures."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from stage import sha
from train_dino import read_reference, read_rows, score_case, validate

LOCAL = ("near_miss", "recovered_disturbance")


def recovery_regions(ref, prediction, thresholds):
    rows = []
    for event in ref["label_risks"]:
        kind = event["disposition"]
        if kind not in LOCAL or not (event["start"] and event["end"]) or event["confidence"] not in ("high", "medium"):
            continue
        began, stopped = event["start"][1], event["end"][0]
        if stopped < began:
            continue
        horizons = {"threat": ref["steps"], "loss": ref["steps"] + 25}
        crossed = {}
        for channel, end in horizons.items():
            threshold = thresholds[channel]["threshold"]
            def eligible(point):
                return (threshold is not None and point[-1] > threshold and began <= point[0] <= stopped
                        and point[1] <= end)
            crossed[channel] = next((point for point in prediction[f"{channel}_points"] if eligible(point)), None)
        known_later = ref["loss_step_bounds"] and ref["loss_step_bounds"][0] > stopped
        rows.append({"id": ref["id"], "start": began, "end": stopped, "kind": kind, "later_confirmed_loss": bool(known_later),
                     "event_starts_after_loss_confirmed": bool(ref["loss_step_bounds"] and began >= ref["loss_step_bounds"][1]),
                     "structural_target": ref["target"], "score_crossed_in_local_visual_region": crossed})
    return rows


def summary(refs, prediction, thresholds):
    all_regions, strata = [], {}
    for key, ref in refs.items():
        if not ref["coverage_verified"]:
            continue
        local_cut = thresholds[key]
        all_regions.extend(recovery_regions(ref, prediction[key], local_cut))
        judged = score_case(ref, prediction[key], local_cut)
        if ref["target"] == "negative":
            support = "no_loss"
            completion = "task_pass" if ref["success"] else "task_fail" if ref["terminal_failure"] else "unknown_terminal"
            selected = strata.setdefault(f"{support}_{completion}", Counter())
            selected["episodes"] += 1
            selected["threat"] += bool(judged["threat"]["first_alarm"])
            selected["loss"] += bool(judged["loss"]["first_alarm"])
            selected["joint"] += judged["any_alarm"]
    local_counts = {}
    for row in all_regions:
        segment = "pre_loss_same_episode" if row["later_confirmed_loss"] else (
            "post_loss_same_episode" if row["event_starts_after_loss_confirmed"] else row["structural_target"])
        outcomes = local_counts.setdefault(f"{row['kind']}_{segment}", Counter())
        outcomes["labeled_regions"] += 1
        outcomes["threat"] += bool(row["score_crossed_in_local_visual_region"]["threat"])
        outcomes["loss"] += bool(row["score_crossed_in_local_visual_region"]["loss"])
    return {"completion_without_confirmed_loss": strata, "local_visual_regions": local_counts, "region_cases": all_regions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("references", "layouts", "first_report", "first_predictions", "consensus_predictions", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    original = json.loads(args.first_report.read_text())
    if original["reference_sha256"] != sha(args.references) or original["layout_sha256"] != sha(args.layouts):
        raise ValueError("Predefined first cutoffs came from different data")
    first, follow = (read_rows(path) for path in (args.first_predictions, args.consensus_predictions))
    validate(refs, first)
    validate(refs, follow)
    cuts_first = {key: fold["thresholds"]["conservative-persist2"] for fold in original["folds"] for key in fold["held"]}
    cuts_follow = {key: {ch: {"threshold": 0.0} for ch in ("threat", "loss")} for key in refs}
    results = {"first_candidate": summary(refs, first, cuts_first), "four_vote_consensus": summary(refs, follow, cuts_follow)}
    report = {"reference_sha256": sha(args.references), "same_coverage_verified_training_layout_domain": True,
              "scope": "Local point crossings by capture clock. Episode totals use time-ordered first alarms on separate channels.",
              "visual_region": "confirmed start upper bound through confirmed end lower bound for medium and high confidence reversibles",
              "results": results}
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    for name, row in results.items():
        print(name, row["completion_without_confirmed_loss"], row["local_visual_regions"])


if __name__ == "__main__":
    main()

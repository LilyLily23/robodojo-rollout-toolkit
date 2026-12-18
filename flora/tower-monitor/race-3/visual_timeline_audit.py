#!/usr/bin/env python3
"""Replay annotated action timing with explicit clocks and compare visual availability."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from stage import sha
from train_dino import read_reference

MECHANISMS = ("carried_board_sweep", "gripper_or_arm_contact", "carried_small_piece_contact")


def outcomes(reference, case):
    start, stop = reference["threat_window"]
    end = reference["loss_step_bounds"][0]
    action = next((row for row in reference["label_actions"] if row.get("loss") and row["assessment"] == "supported"), None)
    earliest = action["start"][0] if action and action.get("start") else None
    crossing = case["first_threat_obs_ready_score"]
    ready = crossing[1] if crossing else None
    nominal = math.floor(ready) + 1 if ready is not None else None
    return {"id": reference["id"], "mechanism": reference["mechanism"], "human_risk_confirmed_at": start,
            "human_loss_earliest_at": end, "human_threat_window_stop": stop,
            "first_annotated_causative_action_start_lower_bound": earliest,
            "observed_at": crossing[0] if crossing else None, "result_rt": ready, "next_nominal_E": nominal,
            "time_from_available_to_loss_steps": end - ready if ready is not None else None,
            "fresh_and_timely": crossing is not None and start <= crossing[0] and start <= nominal < stop}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("references", "layouts", "summary", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    manifest = json.loads(args.summary.read_text())
    if manifest["references_sha256"] != sha(args.references):
        raise ValueError("Selected score timelines do not match the manual summaries")
    cases = manifest["result"]["4"]["planned_e"]["cases"]
    by_method = {mechanism: Counter() for mechanism in MECHANISMS}
    audits = []
    for case in cases:
        row = refs[case["id"]]
        if row["threat_window"] is None:
            continue
        data = outcomes(row, case)
        clock = by_method.setdefault(row["mechanism"], Counter())
        clock["episodes"] += 1
        if data["time_from_available_to_loss_steps"] is not None:
            clock["first_alert_before_earliest_loss"] += data["time_from_available_to_loss_steps"] > 0
        clock["new_risk_frame_and_eligible_command"] += data["fresh_and_timely"]
        audits.append(data)
    report = {"reference_sha256": sha(args.references), "predictions_summary_sha256": sha(args.summary), "cases": audits,
              "by_mechanism": by_method, "clock_unit": "25Hz control steps"}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(by_method)


if __name__ == "__main__":
    main()

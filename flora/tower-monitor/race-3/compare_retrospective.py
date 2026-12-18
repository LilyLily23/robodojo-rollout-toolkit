#!/usr/bin/env python3
"""Summarize offline risk localization gaps against exact visual sources and tested intervention steps."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from stage import sha


def summarize_marker(items, field):
    distribution = {}
    for row in items:
        group = distribution.setdefault(row["class"], {"episodes": 0, "scored": 0, "where": Counter(), "lead_steps": []})
        group["episodes"] += 1
        step = row["e"][field]
        if step["control_step"] is not None:
            group["scored"] += 1
            group["where"][step["location"]] += 1
            if step["lead_to_loss_steps"] is not None:
                group["lead_steps"].append(step["lead_to_loss_steps"])
    for row in distribution.values():
        lead = row["lead_steps"]
        row["median_lead_before_loss"] = median(lead) if lead else None
        row["range_lead_before_loss"] = [min(lead), max(lead)] if lead else None
    return distribution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_flora", type=Path)
    parser.add_argument("offline_dino", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    flora = json.loads(args.historical_flora.read_text())
    dino = json.loads(args.offline_dino.read_text())
    if not flora["offline_lookahead"]:
        raise ValueError("This diagnostic needs whole-clip retrospective labels")
    report = {"scope": "approved visually matched prior development; incomplete and mechanically unsafe action are separate",
              "original_flora_sha256": sha(args.historical_flora), "centered_dino_sha256": sha(args.offline_dino),
              "flora": {key: summarize_marker(flora["episodes"], key) for key in
                        ("first_suboptimal_or_failure", "first_failure", "prior_user_flora_only")},
              "causal_replay_of_retrospective_clock": {name: dino[name] for name in (
                  "retrospective", "if_wait_for_newest_used_observation", "timing_diagnostic_after_waiting")},
              "warning_for_command_dispatch": "An offline source step samples later frames; execution evidence is required at each chosen E."}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    for variant, categories in report["flora"].items():
        print(variant, categories.get("timed_true_structure_loss"))


if __name__ == "__main__":
    main()

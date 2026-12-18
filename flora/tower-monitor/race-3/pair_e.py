#!/usr/bin/env python3
"""Align vision suggestions with actually executed, source-matched intervention steps."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from stage import sha
from train_dino import read_rows


def read_markers(path, field):
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in field.split("/"):
        payload = payload[key]
    if isinstance(payload, list):
        return {row["id"]: row for row in payload}
    return payload


def checked_short_outcome(command, retained, lost):
    if command is None:
        return "no_suggestion"
    if command in retained:
        return "tested_hold_retained_short_window"
    if command in lost:
        return "tested_hold_lost_support"
    return "step_not_executed"


def marker_details(method, marker):
    if method == "first_alarm":
        point = marker["threat"]["first_alarm"]
        return {"point": point, "proposed_command_step": math.floor(point[1]) + 1 if point else None,
                "timing": "causal_score_then_next_command"}
    if method == "planned_e":
        return {"point": marker["first_threat_obs_ready_score"], "proposed_command_step": marker["first_possible_command"],
                "timing": "causal_score_then_next_command"}
    return {"point": marker["e"][method], "proposed_command_step": marker["e"][method]["control_step"],
            "timing": "retrospective_annotation_time"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair_scan", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", action="append", nargs=4, metavar=("NAME", "PATH", "JSON_FIELD", "MARKER_TYPE"), required=True)
    args = parser.parse_args()
    pairs = json.loads(args.pair_scan.read_text(encoding="utf-8"))["fixed_schedule_failure_sources"]
    refs = read_rows(args.references)
    inputs = [{"name": name, "file": path, "sha256": sha(Path(path)), "markers": field, "marker_type": method}
              for name, path, field, method in args.method]
    methods = [(spec["name"], spec["marker_type"], read_markers(Path(spec["file"]), spec["markers"])) for spec in inputs]
    compared = []
    for key, record in pairs.items():
        ref = refs[key]
        identity = {name: ref[name] for name in ("round", "selector", "layout", "split")}
        if identity != record["identity"] or ref["loss_step_bounds"] != record["video_loss_bounds"] or ref["split"] != "train":
            raise ValueError(f"Reference and actual replay do not share identity for {key}")
        retained, lost = record["short_hold_retained_at_tested_E"], record["short_hold_loss_at_tested_E"]
        latest = max(retained, default=None)
        suggestions = []
        for name, method, markers in methods:
            if key not in markers:
                suggestions.append({"name": name, "status": "no_source_matched_scores"})
                continue
            item = marker_details(method, markers[key])
            command = item["proposed_command_step"]
            suggestions.append({"name": name, **item, "observed_short_hold_outcome_at_proposed_step": checked_short_outcome(command, retained, lost),
                                "offset_vs_latest_tested_retaining": command - latest if command is not None and latest is not None else None})
        compared.append({"id": key, "identity": identity, "human_threat_window": ref["threat_window"],
                         "human_loss_bounds": ref["loss_step_bounds"], "tested_retaining_short_hold_steps": retained,
                         "tested_losing_short_hold_steps": lost, "latest_tested_expert_success_E": record["latest_tested_expert_success_E"],
                         "suggestions": suggestions})
    report = {"scope": "train replay-source identities only", "pair_source_sha256": sha(args.pair_scan),
              "references_sha256": sha(args.references), "visual_source_files": inputs, "cases": compared}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    for record in compared:
        print(record["id"], "retained", record["tested_retaining_short_hold_steps"], "lost", record["tested_losing_short_hold_steps"],
              {row["name"]: row.get("proposed_command_step") for row in record["suggestions"]})


if __name__ == "__main__":
    main()

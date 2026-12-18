#!/usr/bin/env python3
"""Join a nominal visual command opportunity to separately executed CPU E493 branches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stage import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pair_alignment", "four_vote_confirmation", "retreat", "regrasp", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases = json.loads(args.pair_alignment.read_text())["cases"]
    confirmation = json.loads(args.four_vote_confirmation.read_text())["tests"]
    baseline, = [case for case in cases if case["id"] == "T-537EBB74"]
    assert baseline["identity"] == {"round": 4, "selector": 2, "layout": 0, "split": "train"}
    primary, = [row for row in baseline["suggestions"] if row["name"] == "DINO-dense-dual"]
    four_votes, = [row for row in confirmation["first"]["timed_cases"] if row["id"] == baseline["id"]]
    primary_e = primary["proposed_command_step"]
    if primary_e != four_votes["nominal_command"]:
        raise ValueError("The two independently evaluated visual versions did not select the same nominal E")
    evidence, stock_inputs = {}, set()
    for mode in ("retreat", "regrasp"):
        source = getattr(args, mode)
        audit = json.loads(source.read_text())
        changes, common = audit["first_actual_changed_command"], audit["matched_commands"]
        if changes != primary_e or common != changes - 1 or any(audit["same_cpu_prefix_state_deltas"].values()):
            raise ValueError(f"The actual CPU branch and its matching continue prefix could not be tied to E{primary_e}")
        donor = {name: hash_ for name, hash_ in audit["input_hashes"].items() if "/continued/" in name}
        stock_inputs.add(tuple(sorted(donor.items())))
        phases = [{name: item[name] for name in ("phase", "step", "count")} for item in audit["executed_phases"]]
        evidence[mode] = {"source_file": str(source), "source_sha256": sha(source), "backend": "render-free CPU PhysX",
                          "same_cpu_prefix_commands": common, "actual_first_changed_command": changes,
                          "continued": {"steps": audit["terminal"]["continue"]["take_action_cnt"],
                                        "final_verdict": audit["terminal"]["continue"]["verdict"],
                                        "unrecovered_protected_count": audit["footprints"]["continue"]["unrecovered_protected_loss_count_end"]},
                          "intervened": {"steps": audit["terminal"]["intervene"]["take_action_cnt"],
                                         "final_verdict": audit["terminal"]["intervene"]["verdict"],
                                         "unrecovered_protected_count": audit["footprints"]["intervene"]["unrecovered_protected_loss_count_end"],
                                         "first_board_seated": audit["footprints"]["intervene"]["first_stably_seated_short_board_step"]},
                          "executed_phases": phases, "controller_internal_failure": audit["controller_internal_failure"]}
    if len(stock_inputs) != 1 or len(next(iter(stock_inputs))) != 2:
        raise ValueError("Expert variants need one exact continuation donor")
    report = {"id": baseline["id"], "train_identity": baseline["identity"],
              "vision_source": {"scope": "recorded GPU RGB, layout held out, causal decode and measured readout",
                                "shared_nominal_command": primary_e, "frozen_v1_oof_crossing": primary["point"],
                                "v2_four_vote_oof_crossing": four_votes["confirmed_points"][0],
                                "human_threat_window": baseline["human_threat_window"], "human_loss_bounds": baseline["human_loss_bounds"],
                                "pair_alignment_sha256": sha(args.pair_alignment), "confirmation_report_sha256": sha(args.four_vote_confirmation)},
              "cpu_expert_is_live_vision_dispatch": False, "acceptance_scope": "equal CPU commands and physical state through step 492",
              "gpu_reset_byte_identical_to_cpu": False, "physical_branches": evidence}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print({mode: (row["actual_first_changed_command"], row["intervened"]) for mode, row in evidence.items()})


if __name__ == "__main__":
    main()

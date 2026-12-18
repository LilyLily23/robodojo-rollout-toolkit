"""Summarize matched fixed-versus-adaptive closed-loop rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np

from data import write_json

IDENTITY = ("round", "task", "selector", "layout", "policy_seed")
ACTION_KEYS = ("action_left_arm_joint_state", "action_left_ee_joint_state",
               "action_right_arm_joint_state", "action_right_ee_joint_state")


def scan(root):
    runs = {}
    for index in sorted(root.rglob("probe/alignment.jsonl")):
        query = [json.loads(line) for line in index.read_text().splitlines()]
        folder = index.parent.parent
        episode = json.loads((folder / "episode.json").read_text())
        verdict = episode["real_verdict"]["verdict"]
        key = tuple(query[0][name] for name in IDENTITY)
        if verdict not in {"pass", "fail"} or key in runs:
            raise ValueError(f"Missing authoritative verdict or duplicate pair identity in {folder}")
        with np.load(folder / "traj.npz", allow_pickle=False) as packet:
            issued = np.column_stack([packet[key] for key in ACTION_KEYS])
        end = 0
        first_plan = None
        for i, row in enumerate(query):
            start, stop = row["executed_start_step"], row["executed_end_step"]
            if (tuple(row[k] for k in IDENTITY) != key or row["query_idx"] != i
                    or start != end or start != row["control_step"]
                    or not 0 < stop - start <= row["selected_prefix"] <= row["predicted_steps"]
                    or (i < len(query) - 1 and stop - start != row["selected_prefix"])
                    or not row["request_monotonic_ns"] <= row["response_monotonic_ns"] <= row["score_ready_monotonic_ns"] <= row["first_command_monotonic_ns"]):
                raise ValueError(f"Invalid executed interval or latency in {folder}, query {i}")
            with np.load(index.parent / row["probe_chunk"] / "arrays.npz", allow_pickle=False) as packet:
                plan = packet["predicted_actions"]
            if not np.array_equal(plan[:stop - start], issued[start:stop]):
                raise ValueError(f"Executed actions differ from selected plan in {folder}, query {i}")
            if i == 0:
                first_plan = plan
            end = stop
        if end != episode["steps"] or end != len(issued):
            raise ValueError(f"Last executed step does not match {folder}")
        runs[key] = {"success": verdict == "pass", "steps": end, "queries": len(query), "first_plan": first_plan,
                     "policy_to_command_ms": [(row["first_command_monotonic_ns"] - row["request_monotonic_ns"]) / 1e6
                                              for row in query],
                     "score_ms": [(row["score_ready_monotonic_ns"] - row["score_start_monotonic_ns"]) / 1e6
                                  for row in query]}
    return runs


def arm_summary(arm):
    runs = list(arm.values())
    num_queries = sum(row["queries"] for row in runs)
    num_steps = sum(row["steps"] for row in runs)
    return {"successful": sum(row["success"] for row in runs), "episodes": len(runs),
            "queries": num_queries, "control_steps": num_steps, "queries_per_100_steps": num_queries * 100 / num_steps,
            **{field: dict(zip(("p50", "p95"),
                               map(float, np.quantile([x for row in runs for x in row[field]], [.5, .95])), strict=True))
               for field in ("policy_to_command_ms", "score_ms")}}


def compare(reference, candidate):
    if not reference or reference.keys() != candidate.keys():
        raise ValueError(f"Need paired runs; missing candidate={len(reference.keys() - candidate.keys())}, "
                         f"missing reference={len(candidate.keys() - reference.keys())}")
    details = []
    for identity, base in reference.items():
        selected = candidate[identity]
        details.append(dict(zip(IDENTITY, identity, strict=True)) |
                       {"reference_success": base["success"], "candidate_success": selected["success"],
                        "reference_queries": base["queries"], "candidate_queries": selected["queries"],
                        "first_plan_max_abs_difference": float(np.max(np.abs(base["first_plan"] - selected["first_plan"])))})
    return {"reference": arm_summary(reference), "candidate": arm_summary(candidate),
            "rescues": sum(not r["reference_success"] and r["candidate_success"] for r in details),
            "harms": sum(r["reference_success"] and not r["candidate_success"] for r in details), "pairs": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, compare(scan(args.reference), scan(args.candidate)))

"""Compare three physical arms plus boundary-only shadows on the same seed plan."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark import ROOT, read_json, write_json
from cadence_transfer import case_key, count, compare_by_layout, evaluate, first_alarm, load


def votes(data, keys, reading):
    return [evaluate(data[k]["truth"]["events"], first_alarm(data[k]["capture"], reading)) for k in keys]


def event_comparison(left, right, keys):
    pairs = Counter()
    offsets = []
    for key in keys:
        a, b = left[key]["truth"]["events"], right[key]["truth"]["events"]
        pairs["both" if a and b else "left_only" if a else "right_only" if b else "neither"] += 1
        if a and b:
            offsets.append(int(b[0]["a"]) - int(a[0]["a"]))
    return {"presence": dict(pairs), "signed_first_a_offsets": offsets}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("physical", type=Path)
    cli.add_argument("observation", type=Path)
    cli.add_argument("--allow-partial", action="store_true")
    cli.add_argument("--action-integrity", type=Path)
    cli.add_argument("--output", type=Path, default=ROOT / "observation_execution_isolation.json")
    params = cli.parse_args()
    plan = {case_key(r): r for r in read_json(ROOT / "q50_new_seed_plan.json")["full_development"]}
    acted25, acted50 = (load(params.physical, mode, plan) for mode in ("q25", "q50"))
    observed25 = load(params.observation, "q25", plan)
    if any(row.get("capture_arm") != "adaptive-combined" for row in observed25.values()):
        raise ValueError("A trajectory did not come from the observe-only physical arm")
    keys = sorted(acted25.keys() & acted50.keys() & observed25.keys())
    if not keys or (len(keys) != len(plan) and not params.allow_partial):
        raise ValueError(f"Incomplete three-way observation/execution control: {len(keys)}/{len(plan)}")
    release = {
        "q50_execution_q50_observation": votes(acted50, keys, "dense"),
        "q50_execution_q25_control_boundary": votes(observed25, keys, "boundary"),
        "q50_execution_q25_control_dense": votes(observed25, keys, "dense"),
        "q25_execution_q50_shadow": votes(acted25, keys, "boundary"),
        "q25_execution_q25_observation": votes(acted25, keys, "dense"),
    }
    comparisons = {
        "read_cadence_with_q50_plan": ("q50_execution_q25_control_boundary", "q50_execution_q25_control_dense"),
        "read_cadence_with_q25_plan": ("q25_execution_q50_shadow", "q25_execution_q25_observation"),
        "action_update_at_same_observation_cadence": ("q50_execution_q25_control_dense", "q25_execution_q25_observation"),
        "capture_control_vs_original_at_boundaries": ("q50_execution_q50_observation", "q50_execution_q25_control_boundary"),
    }
    integrity = None
    if params.action_integrity:
        raw = read_json(params.action_integrity)
        if len(raw["rows"]) != len(observed25):
            raise ValueError("Mismatch between action integrity and completed observation controls")
        prefixes = [r["paired_prefix_within_1e_6"] for r in raw["rows"]]
        identical = sum(r["paired_prefix_within_1e_6"] == r["overlap_steps"] for r in raw["rows"])
        integrity = {"with_valid_q50_plan": len(prefixes), "identical_overlap_to_actual_q50": identical,
                     "median_initial_equal_steps": float(np.median(prefixes))}
    write_json(params.output, {
        "scope": "Same seed and layout; actual q50, q25 capture with retained q50 actions, and actual q25.",
        "matched_cases": len(keys), "released_v5": {role: count(rows) for role, rows in release.items()},
        "paired_intervals_pp": {key: compare_by_layout(keys, release[pair[0]], release[pair[1]])
                                for key, pair in comparisons.items()},
        "ab_presence_q50_to_observation_control": event_comparison(acted50, observed25, keys),
        "ab_presence_observation_control_to_q25": event_comparison(observed25, acted25, keys),
        "action_integrity": integrity,
    })
    print(f"The three physical arms and two shadow schedules were compared for {len(keys)} cases")


if __name__ == "__main__":
    main()

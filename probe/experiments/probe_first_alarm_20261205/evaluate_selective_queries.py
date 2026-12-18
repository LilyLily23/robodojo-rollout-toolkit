"""Freeze a selective observation schedule on development and score it once."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmark import ROOT, file_sha256, read_json, read_rows, write_json
from cadence_transfer import case_key, compare_by_layout, count, evaluate, normalize
from score_selective_queries import ROSTERS


def load_sets(root, plan_file, partial=False):
    plan = {case_key(r): r["policy_seed"] for r in read_json(ROOT / plan_file)["full_development"]}
    rows = {}
    for path in sorted(root.glob("*.jsonl.gz")):
        for r in read_rows(path):
            key = normalize(r["case"])
            if key in rows or key not in plan or r["seed"] != plan[key] or r["results"].keys() != ROSTERS.keys():
                raise ValueError(f"Unexpected selective replay row {key}")
            rows[key] = r
    if not rows or (not partial and rows.keys() != plan.keys()):
        raise ValueError("Incomplete prespecified selective-replay panel")
    return rows


def package(rows, keys):
    outcome = {}
    requests = {}
    for name in ROSTERS:
        outcome[name] = np.asarray([evaluate(rows[k]["truth"]["events"], rows[k]["results"][name]["first"])
                                    for k in keys], dtype=int)
        requests[name] = np.asarray([sum(t % 50 != 0 for t in rows[k]["results"][name]["queries_to_first"])
                                     for k in keys], dtype=int)
    return outcome, requests


def choose(scores, costs, subset):
    reference = scores["boundary"][subset].sum(axis=0)
    best = "boundary"
    rank = (0, 0, 0)
    for tag in ("narrow", "broad", "rising"):
        _, near, combined, outside = scores[tag][subset].sum(axis=0) - reference
        if near >= 0 and combined >= 0 and outside <= 0:
            candidate = (2 * near + combined, -outside, -int(costs[tag][subset].sum()))
            if candidate > rank:
                best, rank = tag, candidate
    return best


def details(keys, scores, costs):
    return {name: {"scores": count(votes), "additional_queries_until_first_or_end": int(costs[name].sum()),
                   "paired_delta_vs_boundary_ci95_pp": compare_by_layout(keys, scores["boundary"], votes)}
            for name, votes in scores.items()}


def development(root):
    rows = load_sets(root, "q25_development_plan.json")
    keys = sorted(rows)
    scores, costs = package(rows, keys)
    groups = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key[1:]].append(index)
    fixed = np.ones(len(keys), dtype=bool)
    chosen = choose(scores, costs, fixed)
    crossfit = scores["boundary"].copy()
    choices = []
    for layout, indices in groups.items():
        keep = fixed.copy()
        keep[indices] = False
        selected = choose(scores, costs, keep)
        crossfit[indices] = scores[selected][indices]
        choices.append({"layout": list(layout), "developer_selected": selected})
    write_json(ROOT / "frozen_selective_query_schedule.json", {
        "scope": "Risk bands prespecified; one fixed schedule selected only with historical q25 development rollouts.",
        "scorer_sha256": file_sha256(ROOT / "score_selective_queries.py"), "chosen": chosen,
        "development": details(keys, scores, costs), "crossfit": count(crossfit), "choices": choices,
    })
    print(f"Selective observation schedule frozen on development: {chosen}")


def confirm(root):
    config = read_json(ROOT / "frozen_selective_query_schedule.json")
    if file_sha256(ROOT / "score_selective_queries.py") != config["scorer_sha256"]:
        raise ValueError("Selective query scorer changed after schedule freeze")
    rows = load_sets(root, "q50_new_seed_plan.json")
    keys = sorted(rows)
    scores, costs = package(rows, keys)
    write_json(ROOT / "selective_query_observation_control.json", {
        "scope": "Readout schedule only. All schemes share the same observation-only q50 execution trajectories and their A/B.",
        "development_selected": config["chosen"], "records": details(keys, scores, costs),
    })
    print("Selective schedules evaluated on the independent observation-control trajectories")


def prospective(root, partial):
    plan_file = "prospective_narrow_plan.json"
    rows = load_sets(root, plan_file, partial=partial)
    plan = read_json(ROOT / plan_file)
    keys = sorted(rows)
    scores, costs = package(rows, keys)
    delta = (scores["narrow"] - scores["boundary"]).sum(axis=0)[1:]
    near, combined, outside = delta.tolist()
    complete = len(rows) == len(plan["full_development"])
    output = {
        "scope": "New layouts and seeds, actual q50 proposal execution, prospectively frozen narrow midpoint rule.",
        "complete": complete, "count": len(keys), "expected": len(plan["full_development"]),
        "gates": {"minimum": plan["promotion_gate"], "raised": plan["raised_gate"]},
        "minimum_met": bool(near >= 1 and combined >= 0 and outside <= 0) if complete else None,
        "raised_met": bool(near >= 2 and combined >= 1 and outside < 0) if complete else None,
        "records": details(keys, scores, costs),
    }
    write_json(ROOT / "narrow_midpoint_prospective.json", output)
    print(f"Prospective narrowed midpoint rule evaluated on {len(keys)} eligible fixed-plan executions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--prospective", action="store_true")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.prospective:
        prospective(args.root, args.partial)
    elif args.confirm:
        confirm(args.root)
    else:
        development(args.root)

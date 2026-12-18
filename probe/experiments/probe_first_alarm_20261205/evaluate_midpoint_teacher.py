"""Compare schedule labels with measured marginal changes in first alarms."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from benchmark import ROOT, read_json, read_rows, write_json
from cadence_transfer import case_key, evaluate, normalize


def analyze(root, plan, schedule):
    cases = {}
    for path in sorted(root.glob("*.jsonl.gz")):
        for row in read_rows(path):
            key = normalize(row["case"])
            if key in cases or key not in plan or row["seed"] != plan[key]["policy_seed"]:
                raise ValueError(f"Unexpected counterfactual case {key}")
            cases[key] = row
    if not cases:
        raise ValueError(f"Missing single-query results in {root}")
    totals, tasks = Counter(), defaultdict(Counter)
    evidence = []
    for key, row in cases.items():
        events = row["truth"]["events"]
        original = evaluate(events, row["baseline_first"])
        selected = set(schedule[row["case"]]["query_value_15"])
        for mid, first in row["single_midpoint_first"]:
            actual = evaluate(events, first)
            delta = [b - a for a, b in zip(original[1:], actual[1:], strict=True)]
            promote = delta[0] >= 0 and delta[1] >= 0 and delta[2] <= 0 and any(delta)
            harm = delta[0] < 0 or delta[1] < 0 or delta[2] > 0
            # Geometric label was evaluated at the immediately preceding q50 boundary.
            boundary = mid - 25
            training_proxy = any(15 <= e["a"] - boundary < 40 for e in events)
            advances = mid in selected
            result = {"tested": True, "beneficial": promote, "harmful": harm,
                      "geometry_proxy": training_proxy, "gated": advances, "beneficial_and_geometry": promote and training_proxy,
                      "beneficial_and_gated": promote and advances, "harmful_and_gated": harm and advances}
            for name, yes in result.items():
                totals[name] += int(yes)
                tasks[key[1]][name] += int(yes)
            if promote or harm:
                evidence.append({"case": row["case"], "midpoint": mid, "baseline_first": row["baseline_first"],
                                 "single_midpoint_first": first, "delta": delta,
                                 "geometric_training_proxy": training_proxy, "selected_by_query_value_15": advances})
    return {"cases": len(cases), "planned_cases": len(plan), "opportunities": dict(totals),
            "by_task": {task: dict(x) for task, x in tasks.items()}, "episode_effects": evidence}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    design = {"first": ("q50_new_seed_plan.json", "query_value_schedule.json"),
              "prospective": ("prospective_narrow_plan.json", "query_value_prospective_schedule.json")}
    phases = {}
    for stage, (plan_name, schedule_name) in design.items():
        plan = {case_key(r): r for r in read_json(ROOT / plan_name)["full_development"]}
        schedule = read_json(ROOT / schedule_name)["midpoint_schedule"]
        phases[stage] = analyze(args.root / stage, plan, schedule)
    write_json(ROOT / "midpoint_teacher_attribution.json", {
        "scope": "Add one midpoint to q50 readouts, preserving same physical path; compare first alarms on each trajectory.",
        "panels": phases,
    })
    print("Single-midpoint effect, geometric labels and learned scheduling choices compared")

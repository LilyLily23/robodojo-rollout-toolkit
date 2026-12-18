"""Compare the frozen acquisition budgets on shared executed observation paths."""
from argparse import ArgumentParser
from pathlib import Path

from benchmark import ROOT, file_sha256, read_json, read_rows, write_json
from cadence_transfer import case_key, compare_by_layout, count, evaluate, first_alarm, load, normalize


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("replayed", type=Path)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("--plan", type=Path, default=ROOT / "q50_new_seed_plan.json")
    parser.add_argument("--output", type=Path, default=ROOT / "query_value_observation_control.json")
    parser.add_argument("--prospective-gate", type=Path)
    args = parser.parse_args()
    plan = {case_key(r): r for r in read_json(args.plan)["full_development"]}
    truth = load(args.observation, "q25", plan)
    baseline = {}
    for key, row in truth.items():
        baseline[key] = {name: evaluate(row["truth"]["events"], first_alarm(row["capture"], name))
                         for name in ("boundary", "dense")}
    replayed = {}
    proposed = read_json(args.schedule)
    if proposed["registry_sha256"] != file_sha256(ROOT / "frozen_query_value.json"):
        raise ValueError("Acquisition budgets changed after tracing")
    schedules = proposed["midpoint_schedule"]
    for p in sorted(args.replayed.glob("*.jsonl.gz")):
        for r in read_rows(p):
            key = normalize(r["case"])
            if (key in replayed or key not in truth or r["seed"] != truth[key]["seed"]
                    or r["truth"] != truth[key]["truth"]):
                raise ValueError(f"Mismatched trajectory labels during selective replay: {key}")
            for tag, info in r["results"].items():
                actual = set(t for t in info["queries_to_first"] if t % 50 != 0)
                if not actual <= set(schedules[r["case"]][tag]):
                    raise ValueError(f"A midpoint was queried without permission from its boundary: {key}")
            replayed[key] = r["results"]
    if replayed.keys() != plan.keys():
        raise ValueError("Incomplete learned midpoint policy comparison")
    keys = sorted(plan)
    standard = [baseline[k]["boundary"] for k in keys]
    dense = [baseline[k]["dense"] for k in keys]
    outcomes = {}
    for tag in read_json(ROOT / "frozen_query_value.json")["candidates"]:
        results = [evaluate(truth[k]["truth"]["events"], replayed[k][tag]["first"]) for k in keys]
        outcomes[tag] = {"scores": count(results),
                         "additional_queries_until_first_or_end": sum(
                             sum(t % 50 != 0 for t in replayed[k][tag]["queries_to_first"]) for k in keys),
                         "paired_delta_vs_boundary_ci95_pp": compare_by_layout(keys, standard, results)}
    result = {
        "scope": "Historical-q50 opportunity predictor evaluated with real extra observations and unchanged q50 proposals.",
        "boundary": count(standard), "dense": count(dense), "learned": outcomes,
    }
    if args.prospective_gate:
        gate = read_json(args.prospective_gate)
        if (gate["plan_sha256"] != file_sha256(args.plan)
                or gate["model_sha256"] != file_sha256(ROOT / "query_value_weights.joblib")):
            raise ValueError("Prospective plan or acquisition weights differ from the frozen gate")
        name = gate["candidate"]
        metrics = outcomes[name]["scores"]
        delta = {k: metrics[k] - result["boundary"][k] for k in ("near", "combined", "outside")}
        dense_queries = 0
        for row in truth.values():
            first = first_alarm(row["capture"], "dense")
            dense_queries += sum(q["t"] % 50 != 0 and (first is None or q["t"] <= first) for q in row["capture"])
        cost = outcomes[name]["additional_queries_until_first_or_end"] / max(1, dense_queries)
        minimum = gate["minimum"]
        met = delta["near"] >= minimum["near"] and delta["combined"] >= minimum["combined"] and delta["outside"] <= minimum["outside"]
        raised = met and metrics["near"] >= result["dense"]["near"] and cost <= gate["max_cost_vs_dense"]
        result["prospective_gate"] = {"delta": delta, "minimum": minimum, "met": met, "cost_vs_dense": cost,
                                      "max_cost_vs_dense": gate["max_cost_vs_dense"], "raised_met": raised}
    write_json(args.output, result)
    print("Learned midpoint acquisition replay compared with the always-q25 and boundary schedules")


if __name__ == "__main__":
    main()

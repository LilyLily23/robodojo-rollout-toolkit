"""Identify which boundaries offered advance evidence for useful midpoint alarms."""
from argparse import ArgumentParser
from pathlib import Path

from benchmark import ROOT, read_json, thresholds, write_json
from cadence_transfer import case_key, evaluate, first_alarm, load
from score_selective_queries import ROSTERS, qualifies


def describe(data):
    forecast, active = thresholds()[2:].tolist()
    examples = {"recovered_near": [], "introduced_outside": []}
    for key, row in sorted(data.items()):
        trace, events = row["capture"], row["truth"]["events"]
        b, d = (first_alarm(trace, name) for name in ("boundary", "dense"))
        _, dn, _, do = evaluate(events, d)
        _, bn, _, bo = evaluate(events, b)
        kinds = []
        if dn and not bn:
            kinds.append("recovered_near")
        if do and not bo:
            kinds.append("introduced_outside")
        if not kinds:
            continue
        boundary_step = d - 25 if d % 50 else d - 50
        rows = {t["t"]: t["boundary"] for t in trace if t["boundary"] is not None}
        readout = rows.get(boundary_step)
        previous = rows.get(boundary_step - 50)
        as_dict = lambda value: None if value is None else dict(score=value[0], interval=value[1])
        gates = {name: qualifies(as_dict(readout), as_dict(previous), forecast, active, ROSTERS[name])
                 for name in ("narrow", "broad", "rising")} if readout is not None else {}
        case = {"case": row["case"], "dense_first": d, "boundary_first": b, "first_at_midpoint": d % 50 != 0,
                "previous_boundary_step": boundary_step if readout is not None else None,
                "previous_boundary_reading": as_dict(readout), "would_request_midpoint_at_previous_boundary": gates}
        for kind in kinds:
            examples[kind].append(case)
    return examples


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--new-seed", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plan_file = "q50_new_seed_plan.json" if args.new_seed else "q25_development_plan.json"
    plan = {case_key(r): r for r in read_json(ROOT / plan_file)["full_development"]}
    data = load(args.root, "q25", plan)
    if data.keys() != plan.keys():
        raise ValueError("Missing prespecified trajectories for midpoint-opportunity attribution")
    write_json(args.output, {"scope": "Per-episode comparison on an unchanged q25 observation stream and fixed executed actions.",
                             "examples": describe(data)})

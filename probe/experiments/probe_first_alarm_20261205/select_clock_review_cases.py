"""Prespecify visual checks for where dense and q50-boundary shadow alarms differ."""
import argparse
import hashlib
from pathlib import Path

from benchmark import ROOT, read_json, write_json
from cadence_transfer import case_key, evaluate, first_alarm, load


def identity(r):
    return hashlib.sha256(("rd-cadence-visual-" + r["case"]).encode()).hexdigest()


def panel(records):
    near_gain, outside_gain, new_other = [], [], []
    for row in sorted(records.values(), key=identity):
        near_events = row["truth"]["events"]
        full = first_alarm(row["capture"], "dense")
        base = first_alarm(row["capture"], "boundary")
        if full == base:
            continue
        d = evaluate(near_events, full)
        b = evaluate(near_events, base)
        if d[1] and not b[1]:
            category, stack = "earlier_near", near_gain
        elif d[3] and not b[3]:
            category, stack = "extra_outside", outside_gain
        else:
            category, stack = "other_change", new_other
        stack.append({"category": category, "case": row["case"], "events": near_events,
                       "dense_alarm": full, "boundary_alarm": base})
    # A single pass, with two improved cases and two newly outside cases if they exist.
    def distinct_layout(rows):
        groups = {}
        for entry in rows:
            key = entry["case"].split("/", 2)[2]
            groups.setdefault(key, entry)
        return list(groups.values())

    selected = distinct_layout(near_gain)[:2] + distinct_layout(outside_gain)[:2]
    if len(selected) < 4:
        selected += distinct_layout(new_other)[:4 - len(selected)]
    return selected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("traces", type=Path)
    cli.add_argument("--new-seed", action="store_true")
    args = cli.parse_args()
    plan = ROOT / ("q50_new_seed_plan.json" if args.new_seed else "q25_development_plan.json")
    index = {case_key(row): row for row in read_json(plan)["full_development"]}
    records = load(args.traces, "q25", index)
    if records.keys() != index.keys():
        raise ValueError("Missing q25 results from the prespecified visual audit pool")
    output = ROOT / ("clock_visual_review_new_seed_plan.json" if args.new_seed else "clock_visual_review_plan.json")
    selected = panel(records)
    write_json(output, {"scope": "Selected by categorical disagreement and deterministic identity hash. Visual checks are local diagnostics.",
                        "selected": selected})
    print(f"{len(selected)} selected alarm-disagreement cases")


if __name__ == "__main__":
    main()

"""Inspect task concentration, clock of first alarms, and A/B sensitivity of acquisition."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark import ROOT, read_json, read_rows, write_json
from cadence_transfer import case_key, count, evaluate, first_alarm, load, normalize


def moved(events, offset):
    result = []
    for e in events:
        record = {**e, "a": max(e["a"] + offset, 0)}
        if record.get("b") is not None:
            record["b"] = max(record["b"], record["a"] + 1)
        result.append(record)
    return result


def diagnose(path, scores, plan_file):
    plan = {case_key(r): r for r in read_json(plan_file)["full_development"]}
    base = load(path, "q25", plan)
    learned = {normalize(r["case"]): r["results"]["query_value_15"]["first"]
               for f in sorted(scores.glob("*.jsonl.gz")) for r in read_rows(f)}
    if base.keys() != learned.keys() or base.keys() != plan.keys():
        raise ValueError("Incomplete contrast for query-value mechanism audit")
    by_task = Counter()
    clock = Counter()
    affected = {}
    perturbed = {}
    for delta in (-10, -5, 0, 5, 10):
        std, new = [], []
        for key, row in sorted(base.items()):
            e = moved(row["truth"]["events"], delta)
            b, q = first_alarm(row["capture"], "boundary"), learned[key]
            a, c = evaluate(e, b), evaluate(e, q)
            std.append(a)
            new.append(c)
            if delta == 0 and c[1] and not a[1]:
                by_task[key[1]] += 1
                clock["midpoint" if q % 50 else "boundary"] += 1
            if delta == 0 and a[1:] != c[1:]:
                affected[row["case"]] = {"baseline_first": b, "learned_first": q,
                                         "metric_change_near_combined_outside": (np.asarray(c[1:], dtype=int)
                                                                                  - np.asarray(a[1:], dtype=int)).tolist()}
        counts1, counts2 = count(std), count(new)
        perturbed[str(delta)] = {k: counts2[k] - counts1[k] for k in ("near", "combined", "outside")}
    return {"scope": "Exploratory state-rule A shift; official exact-window scores are unchanged.",
            "near_gains_by_task": dict(by_task), "near_gains_by_first_alarm_clock": dict(clock),
            "label_shift_deltas": perturbed, "episode_changes": affected}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("traces", type=Path)
    cli.add_argument("scores", type=Path)
    cli.add_argument("--plan", type=Path, default=ROOT / "q50_new_seed_plan.json")
    cli.add_argument("--output", type=Path, default=ROOT / "query_value_mechanism_audit.json")
    args = cli.parse_args()
    write_json(args.output, diagnose(args.traces, args.scores, args.plan))
    print("Query-value task and timing attribution archived")

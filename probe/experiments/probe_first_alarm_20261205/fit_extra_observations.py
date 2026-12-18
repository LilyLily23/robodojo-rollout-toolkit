"""Cross-fit supplementary midpoint alarms while preserving the q50 shadow boundary."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from benchmark import ROOT, read_json, thresholds, write_json
from cadence_transfer import case_key, compare_by_layout, count, evaluate, first_alarm, load


@dataclass(frozen=True)
class ExtraRule:
    onset_margin: float
    interval_margin: float
    support: float
    negative_slope_veto: bool


def flags(trace, rule, cutoff):
    release = np.asarray(cutoff)
    streams = np.array([[*q["v4"][:2], *q["dense"][:2]] for q in trace]) - release
    v4, v3, f, a = streams.T
    last_f = np.concatenate((f[:1], f[:-1]))
    last_a = np.concatenate((a[:1], a[:-1]))
    onset = (f > rule.onset_margin) & (v4 > rule.support)
    interval = (a > rule.interval_margin) & (v3 > rule.support)
    if rule.negative_slope_veto:
        onset &= f >= last_f - .025
        interval &= a >= last_a - .025
    return onset | interval


def first_extra(trace, rule, cutoff):
    s = flags(trace, rule, cutoff)
    for j, row in enumerate(trace):
        if (row["boundary"] is not None and row["boundary"][2]) or (row["t"] % 50 != 0 and s[j]):
            return row["t"]
    return None


def outcome(row, proposed_time):
    return evaluate(row["truth"]["events"], proposed_time)


def choose(delta, allowed):
    totals = delta[:, allowed, 1:].sum(axis=1)
    eligible = np.flatnonzero((totals[:, 2] <= 0) & (totals[:, 0] >= 0) & (totals[:, 1] >= 0))
    utility = 2 * totals[eligible, 0] + totals[eligible, 1]
    order = np.lexsort((-eligible, -totals[eligible, 2], utility))
    idx = int(eligible[order[-1]])
    return idx, totals[idx].tolist()


def confirm(root):
    registry = read_json(ROOT / "frozen_midpoint_extra_dev.json")
    plan = {case_key(r): r for r in read_json(ROOT / "q50_new_seed_plan.json")["full_development"]}
    q25 = load(root, "q25", plan)
    if q25.keys() != plan.keys():
        raise ValueError("Incomplete new-seed q25 panel")
    keys = sorted(q25)
    rule = None if registry["rule"] is None else ExtraRule(**registry["rule"])
    release = registry["release_thresholds"]
    baseline = []
    alternative = []
    unconditional = []
    for key in keys:
        row = q25[key]
        trace = row["capture"]
        b = first_alarm(trace, "boundary")
        s = b if rule is None else first_extra(trace, rule, release)
        baseline.append(outcome(row, b))
        alternative.append(outcome(row, s))
        unconditional.append(outcome(row, first_alarm(trace, "dense")))
    write_json(ROOT / "midpoint_supplement_new_seed.json", {
        "scope": "New policy seeds on prespecified heldout layouts, identical q25-executed paths.",
        "frozen_rule": registry["rule"],
        "boundary_only": count(baseline), "dense_unconditional": count(unconditional),
        "frozen_midpoint_supplement": count(alternative),
        "paired_intervals_pp": compare_by_layout(keys, baseline, alternative),
    })
    print("Frozen midpoint supplement compared on new-seed heldout-layout q25 paths")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.confirm:
        confirm(args.root)
        return
    plan = {case_key(r): r for r in read_json(ROOT / "q25_development_plan.json")["full_development"]}
    q25 = load(args.root, "q25", plan)
    keys = sorted(q25)
    if not keys or (not args.allow_partial and len(keys) != len(plan)):
        raise ValueError(f"Expected all physical q25 development captures; found {len(keys)}/{len(plan)}")
    release = thresholds().tolist()
    base_flags = [first_alarm(q25[k]["capture"], "boundary") for k in keys]
    base = np.asarray([outcome(q25[k], t) for k, t in zip(keys, base_flags, strict=True)], dtype=int)
    selectable = [None, *(ExtraRule(*r) for r in product((.015, .045, .08, .13), (.005, .03, .05),
                                                          (-.08, -.03, .025), (False, True)))]
    decisions_by_rule = [base_flags] + [[first_extra(q25[k]["capture"], r, release) for k in keys] for r in selectable[1:]]
    results = np.asarray([[outcome(q25[k], t) for k, t in zip(keys, rows, strict=True)]
                          for rows in decisions_by_rule], dtype=int)
    by_block = defaultdict(list)
    for i, key in enumerate(keys):
        by_block[key[1:]].append(i)
    delta = results - base
    held_out = base.copy()
    selected = []
    for group, episode_rows in by_block.items():
        train = np.ones(len(keys), dtype=bool)
        train[episode_rows] = False
        idx, totals = choose(delta, train)
        held_out[episode_rows] = results[idx, episode_rows]
        selected.append({"held_out_group": list(group), "rule": None if idx == 0 else asdict(selectable[idx]),
                         "other_layout_gain_near_combined_outside": totals})
    out = {"scope": "Leave-one-layout-out with identical q25-executed trajectories and fresh state-rule A/B.",
           "intervention": "Preserve q50 V5 boundary alarm decisions. Supplement at midpoints using a stricter separate rule.",
           "evaluated_layouts": len(by_block), "baseline": count(base), "crossfit_extra": count(held_out),
           "paired_intervals_pp": compare_by_layout(keys, base, held_out), "choices": selected}
    write_json(ROOT / "midpoint_supplement_crossfit.json", out)
    if len(keys) == len(plan):
        winner, gains = choose(delta, np.ones(len(keys), dtype=bool))
        write_json(ROOT / "frozen_midpoint_extra_dev.json", {
            "scope": "All prespecified q25 development layouts; frozen before scoring any new-seed q25 results.",
            "release_thresholds": release, "rule": None if winner == 0 else asdict(selectable[winner]),
            "development_gain_near_combined_outside": gains,
        })
    print("Midpoint supplement compared on fixed executed paths with the held layout excluded from selection")


if __name__ == "__main__":
    main()

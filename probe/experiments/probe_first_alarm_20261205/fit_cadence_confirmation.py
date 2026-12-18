"""Test cadence-aware V5 confirmations on development, then new reset seeds."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from benchmark import ROOT, read_json, thresholds, write_json
from cadence_transfer import case_key, compare_by_layout, count, evaluate, first_alarm, load


@dataclass(frozen=True)
class Confirmation:
    onset_strong: float
    state_strong: float
    confirm_floor: float
    rescue_floor: float
    corroboration: float


def clocks(row, release):
    dense = []
    for tick in row["capture"]:
        t = tick["t"]
        if t % 50 == 0:
            scores = np.asarray(tick["boundary"][:2]) - release[2:]
            support = np.asarray(tick["v4_boundary"][:2]) - release[:2]
        else:
            scores = np.asarray(tick["dense"][:2]) - release[2:]
            support = np.asarray(tick["v4"][:2]) - release[:2]
        dense.append((t, scores, support))
    return dense


def first_confirmed(observed, policy):
    pending = np.zeros(2, dtype=bool)
    strong = np.array([policy.onset_strong, policy.state_strong])
    for step, score, support in observed:
        if step % 50 == 0:
            fired = score > 1e-6
            if np.any(fired & ((score > strong) | ((support > policy.corroboration) & (score > .02)))):
                return step
            pending = fired
        else:
            matching = pending & (score > policy.confirm_floor) & (support > policy.corroboration - .05)
            rescue = (score > policy.rescue_floor) & (support > policy.corroboration)
            if np.any(matching | rescue):
                return step
            pending[:] = False
    return None


def rank(delta, keep, allow_extra):
    near, total, outside = delta[:, keep].sum(axis=1).T
    candidate = np.flatnonzero((near >= 0) & (total >= 0) & (outside <= allow_extra))
    utility = 2 * near[candidate] + total[candidate] - .75 * outside[candidate]
    positions = np.lexsort((-candidate, -outside[candidate], utility))
    best = int(candidate[positions[-1]])
    return best, [int(near[best]), int(total[best]), int(outside[best])]


def freeze(rows, keys):
    release = thresholds()
    boundary, dense = [totals(rows, keys, lambda row: first_alarm(row["capture"], kind))
                       for kind in ("boundary", "dense")]
    options = [None] + [Confirmation(*params) for params in
                        product((.04, .10, .17), (.025, .05, .075), (-.075, -.035, .0),
                                (.025, .075, .125), (-.11, -.04, .025))]
    aligned = [(row["truth"]["events"], clocks(row, release)) for row in (rows[key] for key in keys)]
    acts = [boundary] + [np.asarray([evaluate(events, first_confirmed(history, policy))
                                    for events, history in aligned], dtype=int) for policy in options[1:]]
    delta = np.stack(acts)[..., 1:] - boundary[None, :, 1:]
    groups = defaultdict(list)
    for j, key in enumerate(keys):
        groups[key[1:]].append(j)
    hold = {tol: boundary.copy() for tol in (0, 1)}
    for group in groups.values():
        inside = np.ones(len(keys), dtype=bool)
        inside[group] = False
        for tolerance, votes in hold.items():
            choice, _ = rank(delta, inside, allow_extra=tolerance)
            votes[group] = acts[choice][group]
    fixed = {}
    for tolerance, hold_results in hold.items():
        j, train_delta = rank(delta, np.ones(len(keys), dtype=bool), allow_extra=tolerance)
        fixed[str(tolerance)] = {
            "rule": None if j == 0 else asdict(options[j]), "development_delta": train_delta,
            "crossfit": count(hold_results), "crossfit_intervals_pp": compare_by_layout(keys, boundary, hold_results),
        }
    result = {"scope": "Q25 development executes the same actions under all shadow alarms; layout-only cross-fit.",
              "release_thresholds": release.tolist(), "boundary_only": count(boundary), "dense_v5": count(dense),
              "max_extra_outside_development": fixed}
    write_json(ROOT / "frozen_cadence_confirmation_dev.json", result)
    print("Cadence-aware confirmations frozen, including a conservative shadow option")


def totals(rows, keys, alarm):
    return np.array([evaluate(rows[k]["truth"]["events"], alarm(rows[k])) for k in keys], dtype=int)


def confirm(rows, keys):
    record = read_json(ROOT / "frozen_cadence_confirmation_dev.json")
    release = np.asarray(record["release_thresholds"])
    boundary, dense = [totals(rows, keys, lambda row: first_alarm(row["capture"], kind))
                       for kind in ("boundary", "dense")]
    output = {}
    for tag, item in record["max_extra_outside_development"].items():
        definition = item["rule"]
        if definition is None:
            tested = boundary.copy()
        else:
            rule = Confirmation(**definition)
            tested = totals(rows, keys, lambda row: first_confirmed(clocks(row, release), rule))
        output[tag] = {"rule": definition, "scores": count(tested),
                       "paired_intervals_pp": compare_by_layout(keys, boundary, tested)}
    write_json(ROOT / "cadence_confirmation_new_seed.json", {
        "scope": "Frozen q25 development policies tested on new policy seeds and prespecified held-out layouts.",
        "boundary_only": count(boundary), "dense_v5": count(dense), "candidates": output,
    })
    print("Cadence-aware confirmations tested on the new-seed rollout panel")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    name = "q50_new_seed_plan.json" if args.confirm else "q25_development_plan.json"
    plan = {case_key(r): r for r in read_json(ROOT / name)["full_development"]}
    q25 = load(args.root, "q25", plan)
    if plan.keys() != q25.keys():
        raise ValueError("Incomplete prespecified q25 trajectories")
    (confirm if args.confirm else freeze)(q25, sorted(q25))


if __name__ == "__main__":
    main()

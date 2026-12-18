"""Check matched phase associations on new-seed physical rollout captures."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmark import ROOT, read_json, write_json
from cadence_transfer import case_key, load

STATES = ("strict_lead", "sustained", "recovered")
CHANNELS = ("V4 onset", "V3 active", "V5 onset", "V5 active")


def classes(t, events):
    active = [e for e in events if e["a"] <= t and (e.get("b") is None or t < e["b"])]
    if not active and any(10 < e["a"] - t <= 50 for e in events):
        return "strict_lead"
    if any(t >= e["a"] + 25 for e in active):
        return "sustained"
    if not active and any(e.get("b") is not None and 10 <= t - e["b"] <= 70 for e in events):
        if not any(0 <= e["a"] - t <= 50 for e in events):
            return "recovered"
    if all(t < e["a"] - 75 or (e.get("b") is not None and t >= e["b"] + 100) for e in events):
        return "reference"
    return None


def bank_by_stage(rows, step_filter):
    positions = defaultdict(list)
    for key, row in rows.items():
        events = row["truth"]["events"]
        for q in row["capture"]:
            t = q["t"]
            if step_filter(t):
                stage = classes(t, events)
                score = np.asarray([*q["v4"][:2], *q["dense"][:2]])
                positions[key[1], t].append((key, stage, score))
    return positions


def summarize(rows, step_filter):
    stage_points = defaultdict(lambda: defaultdict(list))
    observations = bank_by_stage(rows, step_filter)
    for group in observations.values():
        candidates = [(key, scores) for key, state, scores in group if state == "reference"]
        for key, stage, scores in group:
            if not candidates or stage not in STATES:
                continue
            controls = defaultdict(list)
            for other, score in candidates:
                if key[1:] != other[1:]:
                    controls[other[1:]].append(score)
            if not controls:
                continue
            # Balance the reference layouts even when both rounds contribute.
            matched = np.stack([np.mean(v, axis=0) for v in controls.values()])
            comparison = scores - matched
            point = np.mean(.5 + .5 * np.sign(comparison), axis=0)
            stage_points[stage][key[1:]].append(point)
    rng = np.random.default_rng(723)
    stats = {}
    for stage, group in stage_points.items():
        dataset = np.stack([np.mean(pts, axis=0) for pts in group.values()])
        boot = rng.integers(len(dataset), size=(4000, len(dataset)))
        resample = dataset[boot].mean(axis=1)
        stats[stage] = {"matched_queries": sum(map(len, group.values())), "matched_layouts": len(group),
                        "fraction_above_normal": dataset.mean(axis=0).tolist(),
                        "interval_layout_bootstrap": np.quantile(resample, (.025, .975), axis=0).T.tolist()}
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("physical", type=Path)
    cli.add_argument("--observation", type=Path)
    args = cli.parse_args()
    plan = {case_key(r): r for r in read_json(ROOT / "q50_new_seed_plan.json")["full_development"]}
    physical = {mode: load(args.physical, mode, plan) for mode in ("q25", "q50")}
    if args.observation:
        physical["q25_observations_q50_plan"] = load(args.observation, "q25", plan)
    if any(plan.keys() != arm.keys() for arm in physical.values()):
        raise ValueError("Incomplete phase-transfer panel")
    stats = {name: {"all": summarize(arm, lambda t: True),
                    "only_boundaries": summarize(arm, lambda t: t % 50 == 0)} for name, arm in physical.items()}
    write_json(ROOT / "phase_transfer_new_seeds.json", {
        "scope": "Descriptive heldout-layout new-seed physical rollouts with exact task and clock matching and own A/B.",
        "channels": list(CHANNELS), "evidence": stats,
    })
    print("New-seed phase rankings and matched-query coverage archived")

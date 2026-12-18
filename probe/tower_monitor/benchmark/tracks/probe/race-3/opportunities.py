#!/usr/bin/env python3
"""Compare observation schedules on original train trajectories without synthesizing any hidden."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "race-2"))
from captures import (BENCHMARK, REFERENCES, TRAIN, WHITE_LIST, allowlist, open_inputs,
                      read_jsonl, registered_inputs, require, sha256_file, write_json)

SEED = "race3-qclock-17003-v1"
FIXED = (10, 15, 20, 25, 30)


def partition(episodes):
    keys = sorted({ep.layout_key for ep in episodes}, key=lambda key: sha256(f"{SEED}/{key}".encode()).digest())
    count = max(1, round(.35 * len(keys)))
    return set(keys[:count])


def action_proposal(chunk, lag=4):
    movement = np.linalg.norm(chunk[lag:, :12] - chunk[:-lag, :12], axis=1)
    gripper = np.abs(chunk[lag:, 12:] - chunk[:-lag, 12:]).max(axis=1)
    unique = movement / max(float(np.percentile(movement, 80)), .05) + gripper / max(float(np.percentile(gripper, 80)), .03)
    admissible = slice(10-lag, 40-lag+1)
    slot = int(np.argmax(unique[admissible]) + 10)
    return float(unique[slot-lag]), slot


def baseline(ep):
    return ep.query.tolist()


def fixed_grid(ep, interval, include_original=False):
    values = set(range(0, ep.steps, interval))
    if include_original:
        values.update(baseline(ep))
    return sorted(values)


def action_grid(ep, cutoff):
    values = set(baseline(ep))
    for query, chunk in zip(ep.query, ep.chunks, strict=True):
        activity, slot = action_proposal(chunk)
        if activity > cutoff and query + slot < ep.steps:
            values.add(int(query + slot))
    return sorted(values)


def evaluate(episodes, refs, schedule, delay):
    channels = {"threat": Counter(), "loss": Counter(), "old_strict": Counter(), "terminal": Counter()}
    rows = []
    rpc = 0
    for ep in episodes:
        row = refs[ep.id]
        points = schedule(ep)
        require(points == sorted(set(points)) and all(type(q) is int and 0 <= q < ep.steps for q in points),
                f"{ep.id}: invalid proposed observation clock")
        rpc += len(points)
        threat, loss, old = (row.get(field) for field in ("threat_window", "loss_window", "window"))
        windows = {"threat": (lambda q: threat[0] <= q + delay < threat[1]) if threat else None,
                   "loss": (lambda q: loss[0] <= q and q + delay <= ep.steps + 25) if loss else None,
                   "old_strict": (lambda q: old[0] <= q + delay <= old[1]) if old else None,
                   "terminal": lambda q: ep.steps - 50 <= q and q + delay <= ep.steps + 25}
        first = {}
        for channel, wanted in windows.items():
            if wanted is None:
                continue
            channels[channel]["windows"] += 1
            match = next((q for q in points if wanted(q)), None)
            if match is not None:
                channels[channel]["covered"] += 1
                first[channel] = [match, match + delay]
        rows.append({"id": ep.id, "selector": ep.selector, "layout": ep.layout, "round": ep.round,
                     "query_count": len(points), "actual_q50_count": len(ep.query), "first_opportunities": first})
    return {"episodes": len(episodes), "layout_count": len({ep.layout_key for ep in episodes}), "total_queries": rpc,
            "coverage": {name: {"numerator": c["covered"], "denominator": c["windows"]} for name, c in channels.items()},
            "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(HERE in args.output.resolve().parents, "Output must stay in race-3")
    allowed = allowlist(WHITE_LIST)
    manifest = registered_inputs(TRAIN, allowed)
    refs = read_jsonl(REFERENCES)
    require(refs.keys() == manifest.keys() and all(row["split"] == "train" and
            (row["selector"], row["layout"]) in allowed for row in refs.values()), "Unexpected iteration references")
    inputs = {key: row for key, row in manifest.items() if row["signals"]["policy_hidden"]}
    episodes = open_inputs(inputs, TRAIN.parent)
    held = partition(episodes)
    fit, test = ([ep for ep in episodes if (ep.layout_key in held) == include] for include in (False, True))
    values = [action_proposal(chunk)[0] for ep in fit for chunk in ep.chunks]
    schedules = {"actual-q50": baseline}
    for interval in FIXED:
        schedules[f"hypothetical-replan-q{interval}"] = lambda ep, n=interval: fixed_grid(ep,n)
        schedules[f"q50-plus-fixed-q{interval}"] = lambda ep, n=interval: fixed_grid(ep,n,True)
    for quantile in (.5, .75, .9):
        cutoff = float(np.quantile(values, quantile))
        schedules[f"q50-plus-action-gate-{quantile}"] = lambda ep, c=cutoff: action_grid(ep,c)
    report = {"hypothesis":"A causal extra query schedule can increase opportunity without assigning hypothetical hidden",
              "partition_seed": SEED, "training_layouts": sorted({ep.layout_key for ep in fit}), "audit_layouts": sorted(held),
              "source_sha256": {str(p.relative_to(BENCHMARK.parent)): sha256_file(p) for p in (TRAIN, REFERENCES, WHITE_LIST, Path(__file__).resolve())},
              "deployment_clock": "q50 capture is synchronous; fixed- or action-gated proposed observations are opportunities only",
              "no_hypothetical_hidden": True, "results": {}}
    for delay in (0, 1, 3, 5, 10):
        report["results"][str(delay)] = {name: {"all": evaluate(episodes, refs, schedule, delay),
                                                      "held": evaluate(test, refs, schedule, delay)}
                                         for name, schedule in schedules.items()}
    write_json(args.output, report)
    print(f"{len(episodes)} recorded train episodes, {len(held)} audit layouts, {len(fit)} gate-fit episodes")
    for name, result in report['results']['0'].items():
        kept = result["held"]
        print(name, kept["total_queries"], kept["coverage"])


if __name__ == "__main__":
    main()

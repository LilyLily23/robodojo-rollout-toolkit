"""Ablate task/phase risk centering with cross-validated internal predictions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from policy import Replay, Rule, read_scores, thresholds
from prepare import write_json


def phase(step):
    return min(max(step, 0) // 200, 4)


def shift_map(replays, rule, method, strength):
    buckets = defaultdict(list)
    pooled = []
    for r in replays:
        risk, _ = r.signal(rule.trigger)
        for i, row in enumerate(r.rows):
            values = risk[i][r.neg[i]]
            pooled.extend(values)
            for j in np.flatnonzero(r.neg[i]):
                task = row["task"]
                current = phase(int(r.times[i, j]))
                key = {"task": task, "phase": str(current), "task_phase": f"{task}/{current}"}.get(method)
                if key is not None:
                    buckets[key].append(float(risk[i, j]))
    baseline = float(np.quantile(pooled, .87))
    return {name: (float(np.quantile(values, .87)) - baseline) * len(values) / (len(values) + strength)
            for name, values in buckets.items()}


def scores(replay, rule, shifts, method):
    risk, _ = replay.signal(rule.trigger)
    if not shifts:
        return risk
    adjustment = np.zeros_like(risk)
    for i, row in enumerate(replay.rows):
        for j, t in enumerate(replay.times[i]):
            task = row["task"]
            current = phase(int(t))
            key = {"task": task, "phase": str(current), "task_phase": f"{task}/{current}"}[method]
            adjustment[i, j] = shifts.get(key, 0.)
    return risk - adjustment


def metric(data):
    return (data["first_cut_early_enough"] / data["events"]
            - .25 * data["short_suggestions"] / data["valid_queries"]
            - .35 * data["first_cut_off_event"] / data["negative_eligible_episodes"])


def assess(replay, rule, cutoff, signal):
    _, near = replay.signal(rule.trigger)
    near_gate = near > (rule.near_scale * np.maximum(replay.risks["a50"], .001))
    lengths = np.where((signal > cutoff) & replay.valid, np.where(near_gate, rule.short, rule.medium), 50)
    return replay.apply(lengths)


def main(args):
    frozen = json.loads((args.root / "release.json").read_text())
    tag = frozen["recipe_key"]
    rows = read_scores(args.root / "extension" / f"oof-blend-{tag}.jsonl.gz")
    folds = [Replay([row for row in rows if row["fold"] == fold]) for fold in range(3)]
    output = {}
    for mode, policy in frozen["policies"].items():
        rule = Rule(**policy["params"])
        procedures = [("global", 0)] + [(kind, shrink) for kind in ("task", "phase", "task_phase") for shrink in (25, 80, 200)]
        grid = []
        for method, shrink in procedures:
            folds_results = []
            for f, replay in enumerate(folds):
                other = [r for i, r in enumerate(folds) if i != f]
                offsets = shift_map(other, rule, method, shrink)
                merged = sum((r.rows for r in other), [])
                forecasts = [v for r in other for v in scores(r, rule, offsets, method)]
                cut, _, _ = thresholds(merged, forecasts, rule.budget)
                counts = assess(replay, rule, cut, scores(replay, rule, offsets, method))
                folds_results.append({"objective": metric(counts), **counts})
            grid.append({"transform": method, "shrink": shrink, "folds": folds_results,
                         "mean_utility": float(np.mean([value["objective"] for value in folds_results]))})
        output[mode] = sorted(grid, key=lambda row: row["mean_utility"], reverse=True)
        best = output[mode][0]
        print(mode, best["transform"], round(best["mean_utility"], 4), "global", round(grid[0]["mean_utility"], 4))
    write_json(args.root / "conditional-calibration-ablation.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    main(parser.parse_args())

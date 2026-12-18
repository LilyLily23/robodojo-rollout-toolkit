#!/usr/bin/env python3
"""Test visual loss confirmation from two independently timed causal readouts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluate_streams import predicted_intervention
from stage import sha
from temporal_support import Temporal, load_rows, predict as predict_temporal
from train_dino import (calibrate, load_episodes, partition, predict, read_reference, read_rows, score_case,
                        subgroups, summarize, validate)


def fuse(first, second, max_age):
    arrivals = [(ready, origin, observed, p) for origin, points in enumerate((first, second))
                for observed, ready, p in points]
    arrivals.sort(key=lambda point: point[0])
    latest = [None, None]
    combined = []
    for ready, origin, obs, score in arrivals:
        latest[origin] = (obs, score)
        if None in latest:
            continue
        (t_first, s_first), (t_second, s_second) = latest
        if abs(t_first - t_second) > max_age:
            continue
        combined.append([max(t_first, t_second), ready, math.sqrt(s_first * s_second)])
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("linear_heads", type=Path)
    parser.add_argument("temporal_heads", type=Path)
    parser.add_argument("second_predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    second = read_rows(args.second_predictions)
    validate(refs, second)
    data, _ = load_episodes(args.features, refs, "head-state")
    temporal, _ = load_rows(args.features, refs, False)
    temporal_run = json.loads((args.temporal_heads / "summary.json").read_text())
    linear_run = json.loads((args.linear_heads / "summary.json").read_text())
    predictions, outcomes, folds = {}, {}, []
    budgets = (.05, .10)
    for budget in budgets:
        outcomes[budget] = {}
    for i, held in enumerate(partition(refs)):
        f_linear, f_temporal = linear_run["folds"][i], temporal_run["folds"][i]
        cal = f_linear["calibration_ids"]
        if set(held) != set(f_linear["held_ids"]) or set(held) != set(f_temporal["held"]) or set(cal) != set(f_temporal["calibration"]):
            raise ValueError("Cannot evaluate fusion with mismatched training and calibration layouts")
        linear_file = args.linear_heads / f"fold-{i}-heads.npz"
        net_file = args.temporal_heads / f"fold-{i}-readout.pt"
        with np.load(linear_file, allow_pickle=False) as heads:
            readouts = [(heads[f"{name}_coeff"], heads[f"{name}_bias"], None) for name in ("threat", "loss")]
        model = Temporal(data[held[0]].features.shape[-1])
        model.load_state_dict(torch.load(net_file, weights_only=True))
        model.eval()
        streams = {}
        for key in held + cal:
            linear, _ = predict(data[key], readouts)
            short, _ = predict_temporal(model, key, temporal[key], "cpu")
            merged = fuse(short["loss_points"], second[key]["loss_points"], 37)
            streams[key] = {"id": key, "threat_points": linear["threat_points"], "loss_points": merged}
        predictions.update({key: streams[key] for key in held})
        keys = {key: refs[key] for key in cal}
        cutoffs = {}
        for budget in budgets:
            config = cutoffs[str(budget)] = calibrate(keys, streams, budget=budget)
            outcomes[budget].update({key: score_case(refs[key], streams[key], config) for key in held})
        folds.append({"held": held, "calibration": cal, "linear_sha256": sha(linear_file), "temporal_sha256": sha(net_file), "cutoffs": cutoffs})
        print(f"Matched causal fusion fold {i + 1}/5", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    validate(refs, predictions)
    output = args.output / "predictions.jsonl"
    with output.open("x", encoding="utf-8") as file:
        for key in sorted(refs):
            file.write(json.dumps(predictions[key], separators=(",", ":"), allow_nan=False) + "\n")
    result = {str(budget): {"summary": summarize(refs, cases), "subgroups": subgroups(refs, cases),
                             "planned_e": predicted_intervention(refs, cases)} for budget, cases in outcomes.items()}
    report = {"fusion": "geometric mean of newest already available scores and maximum 37-step observation age difference",
              "references_sha256": sha(args.references), "second_score_sha256": sha(args.second_predictions),
              "folds": folds, "predictions_sha256": sha(output), "result": result}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({b: [(s["summary"][name]["recall"]["numerator"]) for name in ("threat", "loss")] +
               [s["summary"]["joint_false_alarm"]["numerator"]] for b, s in result.items()})


if __name__ == "__main__":
    main()

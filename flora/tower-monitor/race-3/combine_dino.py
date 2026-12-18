#!/usr/bin/env python3
"""Combine only same-fold causal threat and loss fits before calibration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_streams import persistent, predicted_intervention
from stage import sha
from temporal_support import Temporal, load_rows, predict as predict_temporal
from train_dense_head import load as load_dense, score_episode
from train_dino import calibrate, load_episodes, partition, predict, read_reference, score_case, subgroups, summarize, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("threat_fit", type=Path)
    parser.add_argument("temporal_fit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dense", choices=("full-head", "structure-crop", "crop-motion"))
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    if args.dense:
        episodes, availability, encoded = load_dense(args.features, refs, args.dense)
    else:
        episodes, encoded = load_episodes(args.features, refs, "head-state")
    time_episodes, _ = load_rows(args.features, refs, False, dense=bool(args.dense))
    threat_info = json.loads((args.threat_fit / "summary.json").read_text())
    time_info = json.loads((args.temporal_fit / "summary.json").read_text())
    ref_sha = sha(args.references)
    if (threat_info.get("reference_sha256", threat_info.get("references_sha256")) != ref_sha
            or time_info["references_sha256"] != ref_sha or threat_info["variant"] != (args.dense or "head-state")
            or time_info["archive_job"] is not None or bool(time_info.get("dense_full_head")) != bool(args.dense)):
        raise ValueError("Original risk and temporal layouts or representations do not match")
    args.output.mkdir(parents=True, exist_ok=False)
    specs = {"raw": (.1, 1, True), "conservative": (.05, 1, True), "persist2": (.1, 2, True),
             "conservative-persist2": (.05, 2, True), "loss-only": (.1, 1, False), "loss-only-conservative": (.05, 1, False),
             "loss-only-persist2": (.1, 2, False), "loss-only-conservative-persist2": (.05, 2, False)}
    outcomes = {name: {} for name in specs}
    candidates = {name: {} for name in specs}
    notes = []
    folds = partition(refs)
    for index, held in enumerate(folds):
        cal = folds[(index + 1) % len(folds)]
        held_set, cal_set = set(held), set(cal)
        threat_fold_info, temporal_fold_info = threat_info["folds"][index], time_info["folds"][index]
        if (set(threat_fold_info["held_ids"]) != held_set or set(threat_fold_info["calibration_ids"]) != cal_set
                or set(temporal_fold_info["held"]) != held_set or set(temporal_fold_info["calibration"]) != cal_set):
            raise ValueError("Combined models did not use the same untouched calibration and held layouts")
        threat_path = args.threat_fit / f"fold-{index}-heads.npz"
        temporal_path = args.temporal_fit / f"fold-{index}-readout.pt"
        coefficient_key = "coef" if args.dense else "coeff"
        with np.load(threat_path, allow_pickle=False) as raw:
            risk_fit = [(raw[f"{name}_{coefficient_key}"], raw[f"{name}_bias"], {}) for name in ("threat", "loss")]
        model = Temporal(time_episodes[held[0]]["feature"].shape[-1])
        model.load_state_dict(torch.load(temporal_path, weights_only=True))
        model.eval()
        points = {}
        for key in held + cal:
            if args.dense:
                linear, _ = score_episode(episodes[key], availability[key], risk_fit)
            else:
                linear, _ = predict(episodes[key], risk_fit)
            temporal, _ = predict_temporal(model, key, time_episodes[key], "cpu")
            points[key] = {"id": key, "threat_points": linear["threat_points"], "loss_points": temporal["loss_points"]}
        sustained = {key: {**row, "loss_points": persistent(row["loss_points"], 2, 17)} for key, row in points.items()}
        c_refs = {key: refs[key] for key in cal}
        thresholds = {}
        for name, (budget, length, use_threat) in specs.items():
            prediction = points if length == 1 else sustained
            if not use_threat:
                prediction = {key: {**row, "threat_points": []} for key, row in prediction.items()}
            fixed = thresholds[name] = calibrate(c_refs, prediction, budget=budget)
            candidates[name].update({key: prediction[key] for key in held})
            outcomes[name].update({key: score_case(refs[key], prediction[key], fixed) for key in held})
        notes.append({"held": held, "calibration": cal, "threat_head_sha256": sha(threat_path),
                      "loss_head_sha256": sha(temporal_path), "thresholds": thresholds})
        print(f"DINO separated heads fold {index + 1}/5", flush=True)
    output = {}
    for name, predicted in candidates.items():
        validate(refs, predicted)
        path = args.output / f"{name}-predictions.jsonl"
        with path.open("x", encoding="utf-8") as handle:
            for _, row in sorted(predicted.items()):
                handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        output[name] = {"prediction_sha256": sha(path), "summary": summarize(refs, outcomes[name]),
                        "planned_e": predicted_intervention(refs, outcomes[name]), "subgroups": subgroups(refs, outcomes[name])}
    report = {"variant": "same-layout-fold binary threat and temporal loss", "dense_threat_features": args.dense,
              "encoder_job": encoded["job"],
              "reference_sha256": ref_sha, "layout_sha256": sha(args.layouts), "feature_sha256": sha(args.features / "summary.json"),
              "folds": notes, "methods": output}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({name: [row["summary"][key]["recall"]["numerator"] for key in ("threat", "loss")] +
          [row["summary"]["joint_false_alarm"]["numerator"]] for name, row in output.items()})


if __name__ == "__main__":
    main()

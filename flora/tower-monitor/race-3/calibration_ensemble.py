#!/usr/bin/env python3
"""Test threshold-normalized agreement across rotating calibration-layout fits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.special import logit

from evaluate_streams import persistent, predicted_intervention
from ohem_threat import fit as fit_mined
from refine_head import fit as fit_start
from stage import sha
from temporal_support import load_rows, optimize, predict as temporal_predict
from train_dense_head import load, score_episode
from train_dino import CHANNELS, calibrate, partition, read_reference, score_case, subgroups, summarize, validate


def risks(episode, arrival, head, loss_series, network):
    pred, threat_ms = score_episode(episode, arrival, (head, head))
    series, loss_ms = temporal_predict(network, episode.id, loss_series, "cpu")
    return {"id": episode.id, "threat_points": pred["threat_points"],
            "loss_points": persistent(series["loss_points"], 2, 17),
            "measured_readout_ms": {"threat": threat_ms, "loss": loss_ms}}


def log_odds(score):
    return logit(np.clip(score, 1e-6, 1 - 1e-6))


def combine(member_predictions, thresholds, needed):
    row = {"id": member_predictions[0]["id"]}
    for channel in CHANNELS:
        target = f"{channel}_points"
        points = [np.asarray(item[target], dtype=np.float64).reshape(-1, 3) for item in member_predictions]
        if any(not np.array_equal(p[:, 0], points[0][:, 0]) for p in points[1:]):
            raise ValueError("Members do not share the same causal sampling clocks")
        by_models = np.stack([log_odds(p[:, 2]) - log_odds(t[channel]["threshold"])
                              for p, t in zip(points, thresholds, strict=True)])
        consensus = np.sort(by_models, axis=0)[-needed]
        all_ready = np.max([p[:, 1] for p in points], axis=0)
        member_costs = [member["measured_readout_ms"][channel] for member in member_predictions]
        all_ready += (sum(member_costs) - max(member_costs)) * .025
        row[target] = [[int(o), float(a), float(s)] for o, a, s in zip(points[0][:, 0], all_ready, consensus, strict=True)]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    started = perf_counter_ns()
    refs = read_reference(args.references, args.layouts)
    features, ready, source = load(args.features, refs, "crop-motion")
    temporal, _ = load_rows(args.features, refs, False, dense=True)
    folds = partition(refs)
    args.output.mkdir(parents=True, exist_ok=False)
    methods = (2, 3, 4)
    outcomes, outputs = {k: {} for k in methods}, {k: {} for k in methods}
    rules = {channel: {"threshold": 0.} for channel in CHANNELS}
    assessments = []
    for index, held in enumerate(folds):
        bundle, cutoffs, member_notes = {key: [] for key in held}, [], []
        for inner, cal in enumerate(folds):
            if inner == index:
                continue
            training = sorted(set(refs) - set(held) - set(cal))
            beta = fit_start(features, refs, training, 0, {}, {}, [])
            learned = fit_mined(features, refs, training, beta)
            network, fit_log = optimize(temporal, training, [], "cpu", 14, index * len(folds) + inner)
            predictions = {key: risks(features[key], ready[key], learned, temporal[key], network) for key in held + cal}
            thresholds = calibrate({key: refs[key] for key in cal}, predictions, budget=.10)
            if any(thresholds[channel]["threshold"] is None for channel in CHANNELS):
                raise ValueError("Every member needs visible calibration negatives")
            cutoffs.append(thresholds)
            for key in held:
                bundle[key].append(predictions[key])
            member_notes.append({"calibration": cal, "training": training, "thresholds": thresholds,
                                 "training_loss_last_epoch": fit_log["weighted_training_loss"][-1]})
            print(f"Held {index+1}/5, calibration member {len(member_notes)}/4", flush=True)
        for key in held:
            for n in methods:
                prediction = combine(bundle[key], cutoffs, n)
                outputs[n][key] = prediction
                outcomes[n][key] = score_case(refs[key], prediction, rules)
        assessments.append({"held": held, "members": member_notes})
    report = {"scope": "development only", "method": "agreement at each observation among four independently calibrated layout rotations",
              "source_feature_sha256": sha(args.features / "summary.json"), "feature_job": source["job"],
              "references_sha256": sha(args.references), "layout_sha256": sha(args.layouts), "folds": assessments, "result": {},
              "timing": "Shared encoded input and sum of independently measured CPU durations for a serial four-head ensemble"}
    for n, data in outputs.items():
        validate(refs, data)
        stream = args.output / f"at-least-{n}-predictions.jsonl"
        with stream.open("x", encoding="utf-8") as file:
            for key in sorted(data):
                file.write(json.dumps(data[key], separators=(",", ":"), allow_nan=False) + "\n")
        scores = outcomes[n]
        report["result"][str(n)] = {"summary": summarize(refs, scores), "subgroups": subgroups(refs, scores),
                                   "planned_e": predicted_intervention(refs, scores), "predictions_sha256": sha(stream)}
    report["wall_seconds"] = (perf_counter_ns() - started) / 1_000_000_000
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({n: [r["summary"][c]["recall"]["numerator"] for c in CHANNELS] + [r["summary"]["joint_false_alarm"]["numerator"]]
           for n, r in report["result"].items()})


if __name__ == "__main__":
    main()

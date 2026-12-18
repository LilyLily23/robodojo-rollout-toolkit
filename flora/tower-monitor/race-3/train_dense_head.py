#!/usr/bin/env python3
"""Compare dense full-head, structure-crop and causal crop-motion classifiers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.special import expit

from evaluate_streams import persistent, predicted_intervention
from refine_head import fit
from stage import sha
from train_dino import CHANNELS, Episode, calibrate, model_labels, partition, read_reference, score_case, subgroups, summarize, validate

FEATURE_OPTIONS = ("full-head", "structure-crop", "crop-motion")


def dense_features(data, variant):
    selected = 0 if variant == "full-head" else 1
    tokens = data["features"][:, selected].astype(np.float32)
    observed = data["observed"]
    if variant != "crop-motion":
        return np.ascontiguousarray(np.column_stack((tokens[:, 0], tokens[:, 1:].mean(axis=1))), dtype=np.float32)
    past_10 = np.maximum(0, np.searchsorted(observed, observed - 10, side="right") - 1)
    past_25 = np.maximum(0, np.searchsorted(observed, observed - 25, side="right") - 1)
    change_10 = 1.0 - np.einsum("npd,npd->np", tokens, tokens[past_10])
    change_25 = 1.0 - np.einsum("npd,npd->np", tokens, tokens[past_25])
    return np.ascontiguousarray(np.column_stack((tokens[:, 0], tokens[:, 1:].mean(axis=1), change_10, change_25,
                                                tokens[:, 0] - tokens[past_25, 0])), dtype=np.float32)


def load(root, references, variant):
    run = json.loads((root / "summary.json").read_text())
    if {row["id"] for row in run["files"]} != references.keys() or run["modes"] != ["full_head", "structure_crop"]:
        raise ValueError("Expected matched full-head and fixed-crop visual features")
    episodes, available = {}, {}
    for key, ref in references.items():
        with np.load(root / f"{key}.npz", allow_pickle=False) as data:
            obs, req, pkt, ready = (data[name] for name in ("observed", "requests", "packets", "available"))
            if (obs.shape != req.shape or int(data["steps"]) != ref["steps"] or not np.all((obs <= pkt) & (pkt < req) & (req <= ready))
                    or np.any(np.diff(ready) <= 0) or np.any(np.diff(obs) <= 0)):
                raise ValueError(f"Invalid dense video timeline {key}")
            x = dense_features(data, variant)
            episodes[key] = Episode(key, obs, req, data["latencies_ms"][:, 1], x, model_labels(ref, obs))
            available[key] = ready
    return episodes, available, run


def score_episode(episode, arrival, models):
    row = {"id": episode.id}
    started = perf_counter_ns()
    count = min(32, len(episode.features))
    for vector in episode.features[:count]:
        _ = [float(expit(vector @ coef + bias)) for coef, bias, _ in models]
    readout_ms = (perf_counter_ns() - started) / (count * 1_000_000)
    ready = arrival + readout_ms * .025
    for channel, (coef, bias, _) in zip(CHANNELS, models):
        probabilities = expit(episode.features @ coef + bias)
        row[f"{channel}_points"] = [[int(o), float(t), float(p)] for o, t, p in zip(episode.observed, ready, probabilities)]
    return row, readout_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=FEATURE_OPTIONS, required=True)
    args = parser.parse_args()
    start = perf_counter_ns()
    refs = read_reference(args.references, args.layouts)
    episodes, available, run = load(args.features, refs, args.variant)
    args.output.mkdir(parents=True, exist_ok=False)
    folds = partition(refs)
    options = {"raw": (1, .10), "persist-loss": (2, .10), "conservative": (1, .05), "conservative-persist": (2, .05)}
    matrices = {name: {} for name in options}
    outcomes = {name: {} for name in options}
    fold_notes, head_latencies = [], []
    for index, held in enumerate(folds):
        calibration = folds[(index + 1) % len(folds)]
        training = sorted(set(refs) - set(held) - set(calibration))
        fitted = [fit(episodes, refs, training, channel, {}, {}, []) for channel in range(len(CHANNELS))]
        np.savez(args.output / f"fold-{index}-heads.npz", **{f"{name}_{part}": value
                 for name, head in zip(CHANNELS, fitted) for part, value in zip(("coef", "bias"), head[:2])})
        raw = {}
        for key in held + calibration:
            raw[key], readout = score_episode(episodes[key], available[key], fitted)
            if key in held:
                head_latencies.append(readout)
        persisted = {key: {**row, "loss_points": persistent(row["loss_points"], 2, 12)} for key, row in raw.items()}
        thresholds = {}
        for name, (length, budget) in options.items():
            stream = raw if length == 1 else persisted
            thresholds[name] = fixed = calibrate({key: refs[key] for key in calibration}, stream, budget=budget)
            for key in held:
                outcomes[name][key] = score_case(refs[key], stream[key], fixed)
                matrices[name][key] = stream[key]
        fold_notes.append({"index": index, "fit_ids": training, "calibration_ids": calibration, "held_ids": held, "thresholds": thresholds})
        print(f"{args.variant} held fold {index + 1}/5", flush=True)
    output = {}
    for name in options:
        score = {"result": summarize(refs, outcomes[name]), "subgroups": subgroups(refs, outcomes[name]),
                 "planned_e": predicted_intervention(refs, outcomes[name])}
        if name in ("raw", "persist-loss"):
            destination = args.output / f"{name}-predictions.jsonl"
            validate(refs, matrices[name])
            with destination.open("x", encoding="utf-8") as file:
                for _, row in sorted(matrices[name].items()):
                    file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            score["predictions_sha256"] = sha(destination)
        output[name] = score
    report = {"variant": args.variant, "references_sha256": sha(args.references), "layout_sha256": sha(args.layouts),
              "features_sha256": sha(args.features / "summary.json"), "encoder_job": run["job"], "folds": fold_notes,
              "methods": output, "readout_ms_p95": float(np.quantile(head_latencies, .95)),
              "wall_seconds": (perf_counter_ns() - start) / 1_000_000_000}
    with (args.output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print({name: [(result["result"][channel]["recall"]["numerator"]) for channel in CHANNELS] +
                 [result["result"]["joint_false_alarm"]["numerator"]] for name, result in output.items()})


if __name__ == "__main__":
    main()

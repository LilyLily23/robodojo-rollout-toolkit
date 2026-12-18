#!/usr/bin/env python3
"""Compare causal RGB geometry and localized DINO representations on held layouts."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from evaluate_streams import persistent, predicted_intervention
from ohem_threat import fit as fit_mined
from refine_head import fit
from stage import sha
from temporal_support import Temporal, load_rows, predict as temporal_predict
from train_dense_head import load, score_episode
from train_dino import calibrate, partition, read_reference, score_case, subgroups, summarize, validate

MODELS = ("rgb-geometry", "dino-and-geometry", "spatial-dino")


def inputs(args, references, base, dino_ready, run, method):
    geometry = json.loads((args.geometry / "summary.json").read_text())
    if (geometry["input_manifest_sha256"] != run["input_manifest_sha256"] or geometry["stride_steps"] != run["stride_steps"]
            or not geometry["packet_causal"] or {row["id"] for row in geometry["files"]} != references.keys()):
        raise ValueError("RGB and DINO replay inputs differ")
    features, ready = {}, {}
    for key, episode in base.items():
        with (np.load(args.geometry / f"{key}.npz", allow_pickle=False) as rgb,
              np.load(args.dino / f"{key}.npz", allow_pickle=False) as dino):
            if any(not np.array_equal(rgb[field], dino[field]) for field in ("observed", "requests", "packets", "steps")):
                raise ValueError(f"Geometry used a different source clock for {key}")
            if method == "rgb-geometry":
                x = rgb["features"]
                clocks = rgb["available"]
            elif method == "dino-and-geometry":
                x = np.column_stack((episode.features, rgb["features"]))
                compute = rgb["latencies_ms"][:, 1].astype(np.float64) * .025
                clocks = np.maximum.accumulate(np.maximum(dino_ready[key], rgb["available"]) + compute)
            else:
                parts = dino["features"][:, 1, 1:].astype(np.float32)
                position_contrast = parts[:, :3] - parts[:, 3:4]
                x = np.column_stack((episode.features, position_contrast.reshape(len(parts), -1)))
                clocks = dino_ready[key]
            features[key], ready[key] = replace(episode, features=x), clocks
    return features, ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dino", "geometry", "references", "layouts", "loss_fits", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--method", choices=MODELS, required=True)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    base, dino_ready, dino_run = load(args.dino, refs, "crop-motion")
    episodes, ready = inputs(args, refs, base, dino_ready, dino_run, args.method)
    time_features, _ = load_rows(args.dino, refs, False, dense=True)
    loss_config = json.loads((args.loss_fits / "summary.json").read_text())
    if loss_config["references_sha256"] != sha(args.references) or not loss_config["dense_full_head"]:
        raise ValueError("Use the same-fold dense temporal loss models")
    args.output.mkdir(parents=True, exist_ok=False)
    folds = partition(refs)
    outcomes, by_episode, metadata = {p: {} for p in (.05, .10)}, {}, []
    for i, held in enumerate(folds):
        cal = folds[(i + 1) % len(folds)]
        fit_ids = sorted(set(refs) - set(held) - set(cal))
        if set(held) != set(loss_config["folds"][i]["held"]) or set(cal) != set(loss_config["folds"][i]["calibration"]):
            raise ValueError("The temporal model used a different held/calibration partition")
        source = fit(episodes, refs, fit_ids, 0, {}, {}, [])
        trained = fit_mined(episodes, refs, fit_ids, source)
        model = args.output / f"fold-{i}-threat.npz"
        np.savez(model, coef=trained[0], bias=trained[1])
        loss_path = args.loss_fits / f"fold-{i}-readout.pt"
        loss = Temporal(2048)
        loss.load_state_dict(torch.load(loss_path, weights_only=True))
        loss.eval()
        predictions = {}
        for key in held + cal:
            risk, _ = score_episode(episodes[key], ready[key], (trained, trained))
            structure, _ = temporal_predict(loss, key, time_features[key], "cpu")
            predictions[key] = {"id": key, "threat_points": risk["threat_points"], "loss_points": persistent(structure["loss_points"], 2, 17)}
        by_episode.update({key: predictions[key] for key in held})
        thresholds = {}
        for budget, result in outcomes.items():
            cutoffs = thresholds[str(budget)] = calibrate({key: refs[key] for key in cal}, predictions, budget=budget)
            result.update({key: score_case(refs[key], predictions[key], cutoffs) for key in held})
        metadata.append({"training": fit_ids, "calibration": cal, "held": held, "thresholds": thresholds,
                         "threat_hash": sha(model), "loss_hash": sha(loss_path), "fit": trained[2]})
        print(f"{args.method} fold {i+1}/5", flush=True)
    predictions = args.output / "predictions.jsonl"
    validate(refs, by_episode)
    with predictions.open("x", encoding="utf-8") as handle:
        for key in sorted(by_episode):
            handle.write(json.dumps(by_episode[key], separators=(",", ":"), allow_nan=False) + "\n")
    report = {"method": args.method, "ref_sha256": sha(args.references), "layout_sha256": sha(args.layouts),
              "geometry_summary_sha256": sha(args.geometry / "summary.json"), "dino_summary_sha256": sha(args.dino / "summary.json"),
              "feature_dimension": next(iter(episodes.values())).features.shape[-1], "folds": metadata, "predictions_sha256": sha(predictions),
              "results": {str(b): {"summary": summarize(refs, outcomes), "subgroups": subgroups(refs, outcomes),
                                   "planned_e": predicted_intervention(refs, outcomes)} for b, outcomes in outcomes.items()}}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({name: [row["summary"][ch]["recall"]["numerator"] for ch in ("threat", "loss")] + [row["summary"]["joint_false_alarm"]["numerator"]]
           for name, row in report["results"].items()})


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare head and wrist readouts at equal synchronized acquisition and encoder times."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.special import expit

from evaluate_streams import persistent, predicted_intervention
from ohem_threat import fit as fit_mined
from refine_head import fit
from stage import sha
from temporal_support import Temporal, load_rows, predict as predict_temporal
from train_dino import Episode, calibrate, model_labels, partition, read_reference, score_case, subgroups, summarize, validate

VIEWS = ("left_wrist", "head", "right_wrist")
MODES = {
    "head": np.array([0., 1., 0.]),
    "left_wrist": np.array([1., 0., 0.]),
    "right_wrist": np.array([0., 0., 1.]),
    "head_weighted": np.array([.2, .6, .2]),
    "equal_views": np.array([1/3, 1/3, 1/3]),
}


def feature_view(tokens, obs, index):
    view = tokens[:, index].astype(np.float32)
    previous_10 = np.maximum(np.searchsorted(obs, obs - 10, side="right") - 1, 0)
    previous_25 = np.maximum(np.searchsorted(obs, obs - 25, side="right") - 1, 0)
    deltas = [1.0 - np.einsum("npd,npd->np", view, view[lag]) for lag in (previous_10, previous_25)]
    full = np.column_stack((view[:, 0], view[:, 1:].mean(axis=1), *deltas, view[:, 0] - view[previous_25, 0]))
    return np.ascontiguousarray(full, dtype=np.float32)


def prepare(root, refs):
    receipt = json.loads((root / "summary.json").read_text())
    if (not receipt["packet_causal"] or tuple(receipt["views"]) != VIEWS
            or {x["id"] for x in receipt["files"]} != refs.keys()):
        raise ValueError("Expect held-development packets from three synchronized cameras")
    rows = {view: {} for view in VIEWS}
    clocks = {}
    for key, ref in refs.items():
        with np.load(root / f"{key}.npz", allow_pickle=False) as data:
            obs, req, watermark = (data[name] for name in ("observed", "requests", "packets"))
            if int(data["steps"]) != ref["steps"] or not np.all((obs <= watermark) & (watermark < req)):
                raise ValueError(f"Unsupported frame clock in {key}")
            tokens, latency = data["features"], data["latencies_ms"][:, 2]
            clocks[key] = req + .025 * latency.astype(np.float64)
        y = model_labels(ref, obs)
        for index, view in enumerate(VIEWS):
            rows[view][key] = Episode(key, obs, req, latency, feature_view(tokens, obs, index), y)
    return rows, clocks, receipt


def threat_streams(episodes, arrival, heads, modes):
    observed = episodes[0].observed
    linear = np.stack([row.features @ model[0] + model[1] for row, model in zip(episodes, heads, strict=True)])
    elapsed = {name: [] for name in modes}
    for i in range(min(25, len(observed))):
        for name, weights in modes.items():
            start = perf_counter_ns()
            summed = sum(float(row.features[i] @ model[0] + model[1]) * weight
                         for row, model, weight in zip(episodes, heads, weights, strict=True) if weight > 0)
            _ = float(expit(summed))
            elapsed[name].append((perf_counter_ns() - start) / 1_000_000)
    streams = {}
    for name, weights in modes.items():
        clocks = arrival + float(np.median(elapsed[name])) * .025
        scores = expit(weights @ linear)
        order = np.argsort(clocks, kind="stable")
        streams[name] = [[int(observed[i]), float(clocks[i]), float(scores[i])] for i in order]
    return streams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("dino_three", "dino_dense", "references", "layouts", "loss_fits", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    episodes, readiness, measured = prepare(args.dino_three, refs)
    loss_series, _ = load_rows(args.dino_dense, refs, False, dense=True)
    loss_report = json.loads((args.loss_fits / "summary.json").read_text())
    if loss_report["references_sha256"] != sha(args.references) or not loss_report["dense_full_head"]:
        raise ValueError("Use the same-episode held-layout loss readout")
    args.output.mkdir(parents=True, exist_ok=False)
    metrics = {name: {p: {} for p in (.05, .10)} for name in MODES}
    streams = {name: {} for name in MODES}
    folds, metadata = partition(refs), []
    for fold, held in enumerate(folds):
        cal = folds[(fold + 1) % len(folds)]
        training = sorted(set(refs) - set(held) - set(cal))
        other = loss_report["folds"][fold]
        if set(other["held"]) != set(held) or set(other["calibration"]) != set(cal):
            raise ValueError("Threat and loss grouping mismatch")
        models = []
        for view in VIEWS:
            initial = fit(episodes[view], refs, training, 0, {}, {}, [])
            models.append(fit_mined(episodes[view], refs, training, initial))
        filename = args.output / f"fold-{fold}-threat-heads.npz"
        np.savez(filename, **{f"{view}_{parameter}": value for view, model in zip(VIEWS, models, strict=True)
                            for parameter, value in zip(("coef", "bias"), model[:2], strict=True)})
        loss_path = args.loss_fits / f"fold-{fold}-readout.pt"
        loss_model = Temporal(2048)
        loss_model.load_state_dict(torch.load(loss_path, weights_only=True))
        loss_model.eval()
        all_rows = {name: {} for name in MODES}
        for key in cal + held:
            threat = threat_streams([episodes[view][key] for view in VIEWS], readiness[key], models, MODES)
            raw_loss, _ = predict_temporal(loss_model, key, loss_series[key], "cpu")
            loss = persistent(raw_loss["loss_points"], 2, 17)
            for name in MODES:
                all_rows[name][key] = {"id": key, "threat_points": threat[name], "loss_points": loss}
        by_mode = {}
        for name in MODES:
            streams[name].update({key: all_rows[name][key] for key in held})
            by_mode[name] = {}
            for budget, outcomes in metrics[name].items():
                cutoffs = by_mode[name][str(budget)] = calibrate({key: refs[key] for key in cal}, all_rows[name], budget=budget)
                outcomes.update({key: score_case(refs[key], all_rows[name][key], cutoffs) for key in held})
        metadata.append({"held": held, "calibration": cal, "training": training,
                         "head_sha256": sha(filename), "loss_sha256": sha(loss_path), "settings": by_mode})
        print(f"Independent head and wrist readouts fold {fold+1}/5", flush=True)
    report = {"threat_source": "full frames sharing three-view packet arrival and original DINOv2 inference",
              "loss_source": "identical dense full-head temporal loss in each variant", "feature_job": measured["job"],
              "three_encoded_sha256": sha(args.dino_three / "summary.json"), "dense_encoded_sha256": sha(args.dino_dense / "summary.json"),
              "references_sha256": sha(args.references), "layout_sha256": sha(args.layouts), "folds": metadata, "methods": {}}
    for name, methods in metrics.items():
        filename = args.output / f"{name}-predictions.jsonl"
        validate(refs, streams[name])
        with filename.open("x", encoding="utf-8") as file:
            for key in sorted(streams[name]):
                file.write(json.dumps(streams[name][key], separators=(",", ":"), allow_nan=False) + "\n")
        values = {str(p): {"summary": summarize(refs, cases), "subgroups": subgroups(refs, cases),
                           "planned_e": predicted_intervention(refs, cases)} for p, cases in methods.items()}
        report["methods"][name] = {"predictions_sha256": sha(filename), "weights_left_head_right": MODES[name].tolist(), "calibration": values}
        print(name, {p: [row["summary"][ch]["recall"]["numerator"] for ch in ("threat", "loss")]
                      + [row["summary"]["joint_false_alarm"]["numerator"]] for p, row in values.items()})
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

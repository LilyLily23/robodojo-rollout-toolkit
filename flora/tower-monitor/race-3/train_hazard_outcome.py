#!/usr/bin/env python3
"""Distinguish visible contact hazards and the subset that proceeds to support loss."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate_streams import persistent, predicted_intervention
from stage import sha
from temporal_support import Temporal, load_rows, predict as predict_temporal
from train_dense_head import load
from train_dino import calibrate, partition, read_reference, score_case, subgroups, summarize, validate


def make_labels(ref, observations):
    window = ref["threat_window"]
    hazard = np.full(len(observations), -1, dtype=np.int8)
    outcome = hazard.copy()
    if ref["coverage_verified"] and ref["target"] in ("negative", "positive"):
        if ref["target"] == "negative":
            hazard.fill(0)
        elif window:
            hazard[observations < window[0] - 10] = 0
    for event in ref["label_risks"]:
        if (event["disposition"] not in ("near_miss", "recovered_disturbance") or event["confidence"] not in ("medium", "high")
                or not event["start"] or not event["end"]):
            continue
        began, ended = event["start"][1], event["end"][0]
        visible = (began <= observations) & (observations <= ended)
        if ref["loss_step_bounds"]:
            visible &= observations < ref["loss_step_bounds"][0]
        hazard[visible] = 1
        outcome[visible] = 0
    if window and ref["coverage_verified"]:
        eligible = (window[0] <= observations) & (observations < window[1])
        hazard[eligible] = outcome[eligible] = 1
    return hazard, outcome


def fit(episodes, refs, keys, response):
    rows, targets, counts, weights, ids = [], [], np.zeros(2, dtype=int), [], []
    for key in keys:
        sample = episodes[key]
        y = make_labels(refs[key], sample.observed)[response]
        select = y >= 0
        yy = y[select]
        if len(yy):
            n = np.bincount(yy, minlength=2)
            rows.append(sample.features[select])
            targets.append(yy)
            weights.append(1 / n[yy])
            counts += (n > 0)
            ids.append(key)
    x, y, w = np.concatenate(rows), np.concatenate(targets), np.concatenate(weights)
    if np.any(counts == 0):
        raise ValueError("Both local states required")
    w *= len(y) / (2 * counts[y])
    scaler = StandardScaler().fit(x, sample_weight=w)
    model = LogisticRegression(C=.025, max_iter=260, tol=1e-4).fit(scaler.transform(x), y, sample_weight=w)
    coef = (model.coef_[0] / scaler.scale_).astype(np.float32)
    bias = np.float32(model.intercept_[0] - scaler.mean_ @ coef)
    return coef, bias, {"positive_negative_episode_counts": counts.tolist(), "used_training_ids": ids,
                        "label_points_negative_positive": np.bincount(y, minlength=2).tolist(), "iterations": int(model.n_iter_[0])}


def score(episode, readiness, visual, outcome, dependent):
    start = perf_counter_ns()
    trial = episode.features[:max(1, min(len(episode.features), 32))]
    for sample in trial:
        seen, irrecoverable = (float(expit(sample @ head[0] + head[1])) for head in (visual, outcome))
        _ = seen * irrecoverable if dependent else irrecoverable
    spend = (perf_counter_ns() - start) / (1_000_000 * len(trial))
    x = episode.features
    seen = expit(x @ visual[0] + visual[1])
    irreversible = expit(x @ outcome[0] + outcome[1])
    values = seen * irreversible if dependent else irreversible
    return [[int(o), float(a + spend * .025), float(v)] for o, a, v in zip(episode.observed, readiness, values, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("loss_fits", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    episodes, ready, source = load(args.features, refs, "crop-motion")
    time_features, _ = load_rows(args.features, refs, False, dense=True)
    loss_fits = json.loads((args.loss_fits / "summary.json").read_text())
    ref_sha = sha(args.references)
    if loss_fits["references_sha256"] != ref_sha or not loss_fits["dense_full_head"]:
        raise ValueError("Use the same-layout validated causal temporal loss fits")
    args.output.mkdir(parents=True, exist_ok=False)
    modes = {"hazard_and_outcome": True, "outcome_given_hazard": False}
    outcomes = {mode: {str(rate): {} for rate in (.05, .10)} for mode in modes}
    recorded = {mode: {} for mode in modes}
    folds = partition(refs)
    fold_metadata = []
    for i, held in enumerate(folds):
        cal = folds[(i + 1) % len(folds)]
        train = sorted(set(refs) - set(cal) - set(held))
        loss_fold = loss_fits["folds"][i]
        if set(loss_fold["held"]) != set(held) or set(loss_fold["calibration"]) != set(cal):
            raise RuntimeError("Causal loss and threat use different evaluation layouts")
        haz, irreversible = [fit(episodes, refs, train, label) for label in (0, 1)]
        np.savez(args.output / f"fold-{i}-hazard.npz", visible_coef=haz[0], visible_bias=haz[1], outcome_coef=irreversible[0], outcome_bias=irreversible[1])
        loss = Temporal(time_features[held[0]]["feature"].shape[-1])
        loss_path = args.loss_fits / f"fold-{i}-readout.pt"
        loss.load_state_dict(torch.load(loss_path, weights_only=True))
        loss.eval()
        pred = {mode: {} for mode in modes}
        for key in held + cal:
            r, _ = predict_temporal(loss, key, time_features[key], "cpu")
            loss_points = persistent(r["loss_points"], 2, 17)
            for mode, dependent in modes.items():
                pred[mode][key] = {"id": key, "threat_points": score(episodes[key], ready[key], haz, irreversible, dependent),
                                   "loss_points": loss_points}
        cuts = {}
        for mode, setting in outcomes.items():
            recorded[mode].update({key: pred[mode][key] for key in held})
            cuts[mode] = {}
            for rate, result in setting.items():
                fixed = cuts[mode][rate] = calibrate({key: refs[key] for key in cal}, pred[mode], budget=float(rate))
                result.update({key: score_case(refs[key], pred[mode][key], fixed) for key in held})
        fold_metadata.append({"held": held, "calibration": cal, "train": train, "original_hazard": haz[2], "outcome": irreversible[2],
                              "loss_head_sha256": sha(loss_path), "calibration_thresholds": cuts})
        print(f"Conditional hazard fold {i+1}/5", flush=True)
    report = {"scope": "human train layout only", "uses_local_labels_of_unknown_episodes": True,
              "unknown_context_auto_negative": False, "reference_sha256": ref_sha, "layout_sha256": sha(args.layouts),
              "feature_run_sha256": sha(args.features / "summary.json"), "encoder_job": source["job"],
              "folds": fold_metadata, "methods": {}}
    for mode, settings in outcomes.items():
        path = args.output / f"{mode}-predictions.jsonl"
        validate(refs, recorded[mode])
        with path.open("x", encoding="utf-8") as handle:
            for _, record in sorted(recorded[mode].items()):
                handle.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        report["methods"][mode] = {"predictions_sha256": sha(path), "by_budget": {
            budget: {"summary": summarize(refs, rows), "subgroups": subgroups(refs, rows), "planned_e": predicted_intervention(refs, rows)}
            for budget, rows in settings.items()}}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for mode, conclusion in report["methods"].items():
        print(mode, {k: [r["summary"][n]["recall"]["numerator"] for n in ("threat", "loss")] + [r["summary"]["joint_false_alarm"]["numerator"]]
                     for k, r in conclusion["by_budget"].items()})


if __name__ == "__main__":
    main()

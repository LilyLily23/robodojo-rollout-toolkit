#!/usr/bin/env python3
"""Learn stable motion from past head-camera embeddings and test residuals as threat evidence."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from evaluate_streams import persistent, predicted_intervention
from multistate import targets
from ohem_threat import fit as fit_hard_peaks
from refine_head import fit as fit_linear
from stage import sha
from temporal_support import Temporal, load_rows, predict as predict_temporal
from train_dense_head import load, score_episode
from train_dino import CHANNELS, calibrate, partition, read_reference, score_case, subgroups, summarize, validate

LAGS = (5, 12, 25)
WIDTH = 48


def time_indices(observed):
    return [np.maximum(0, np.searchsorted(observed, observed - lag, side="right") - 1) for lag in LAGS]


def dynamics(z, episode):
    history = time_indices(episode.observed)
    return np.column_stack((*[z[index] for index in history], z[history[0]] - z[history[-1]]))


def fit_normal(rows, raw_features, states, train, seed):
    stable = {}
    for key in train:
        indices = np.flatnonzero((states[key] == 0) & (rows[key].observed >= 25))
        if len(indices):
            stable[key] = indices[np.linspace(0, len(indices) - 1, min(72, len(indices))).astype(int)]
    if not stable:
        raise ValueError("Stable training evidence is empty")
    normal = np.concatenate([raw_features[key][pick] for key, pick in stable.items()])
    pca = PCA(n_components=WIDTH, whiten=True, svd_solver="randomized", random_state=seed).fit(normal)
    projected = {key: pca.transform(raw_features[key]) for key in stable}
    x = np.concatenate([dynamics(projected[key], rows[key])[pick] for key, pick in stable.items()])
    y = np.concatenate([projected[key][pick] for key, pick in stable.items()])
    residual = Ridge(alpha=60).fit(x, y)
    return pca, residual, {"stable_visual_records": len(y), "stable_fit_trajectories": len(stable),
                           "pca_variance_share": float(pca.explained_variance_ratio_.sum())}


def features(row, raw, pca, regressor):
    z = pca.transform(raw)
    inferred = regressor.predict(dynamics(z, row))
    error = z - inferred
    scores = np.column_stack((error, np.abs(error), np.linalg.norm(error, axis=1),
                              np.max(np.abs(error), axis=1), np.mean(error[:, :8] ** 2, axis=1)))
    return scores.astype(np.float32)


def measure(episode, raw, pca, regressor):
    costs = []
    limit = min(len(raw), 24)
    past = time_indices(episode.observed)
    n_components = np.sqrt(np.maximum(pca.explained_variance_, np.finfo(np.float32).eps))
    for i in range(limit):
        start = perf_counter_ns()
        current = [i, *[index[i] for index in past]]
        z, a, b, c = ((raw[current] - pca.mean_) @ pca.components_.T) / n_components
        predicted = regressor.coef_ @ np.concatenate((a, b, c, a - c)) + regressor.intercept_
        error = z - predicted
        _ = (np.abs(error), np.linalg.norm(error), np.max(np.abs(error)), np.mean(error[:8] ** 2))
        costs.append((perf_counter_ns() - start) / 1e6)
    return float(np.median(costs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("dino", "references", "layouts", "temporal", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    base, arrivals, run = load(args.dino, refs, "crop-motion")
    series, _ = load_rows(args.dino, refs, False, dense=True)
    states = {key: targets(refs[key], row.observed) for key, row in base.items()}
    raw = {key: row.features[:, :2048] for key, row in base.items()}
    loss_source = json.loads((args.temporal / "summary.json").read_text())
    if loss_source["references_sha256"] != sha(args.references) or not loss_source["dense_full_head"]:
        raise ValueError("The candidate requires the same human-labeled temporal loss readout")
    args.output.mkdir(parents=True, exist_ok=False)
    modes = ("normal-motion-residual", "dino-plus-normal-residual")
    options = {mode: {str(b): {} for b in (.05, .10)} for mode in modes}
    predictions, receipts = {mode: {} for mode in modes}, []
    all_per_point = []
    folds = partition(refs)
    for i, held in enumerate(folds):
        cal = folds[(i + 1) % len(folds)]
        train = sorted(set(base) - set(held) - set(cal))
        previous = loss_source["folds"][i]
        if set(previous["held"]) != set(held) or set(previous["calibration"]) != set(cal):
            raise ValueError("The comparison must share held and calibration layouts")
        projection, regression, training_notes = fit_normal(base, raw, states, train, 43041 + i)
        anomaly = {key: features(episode, raw[key], projection, regression) for key, episode in base.items()}
        elapsed = {key: measure(base[key], raw[key], projection, regression) for key in held + cal}
        all_per_point.extend(elapsed[key] for key in held)
        loss_head = Temporal(2048)
        loss_path = args.temporal / f"fold-{i}-readout.pt"
        loss_head.load_state_dict(torch.load(loss_path, weights_only=True))
        loss_head.eval()
        confirmed = {}
        for key in held + cal:
            tail, _ = predict_temporal(loss_head, key, series[key], "cpu")
            confirmed[key] = persistent(tail["loss_points"], 2, 17)
        calibrated = {}
        for mode in modes:
            examples = {key: replace(row, features=anomaly[key] if mode == modes[0] else np.column_stack((row.features, anomaly[key])))
                        for key, row in base.items()}
            start = fit_linear(examples, refs, train, 0, {}, {}, [])
            head = fit_hard_peaks(examples, refs, train, start)
            file = args.output / f"fold-{i}-{mode}.npz"
            np.savez(file, coef=head[0], bias=head[1], components=projection.components_, means=projection.mean_,
                     scales=np.sqrt(projection.explained_variance_), regression_weights=regression.coef_, regression_offset=regression.intercept_)
            streams = {}
            for key in held + cal:
                ready = arrivals[key] + elapsed[key] * .025
                predicted, _ = score_episode(examples[key], ready, (head, head))
                streams[key] = {"id": key, "threat_points": predicted["threat_points"], "loss_points": confirmed[key]}
            predictions[mode].update({key: streams[key] for key in held})
            fixed = {}
            for budget, outcomes in options[mode].items():
                thresholds = fixed[budget] = calibrate({key: refs[key] for key in cal}, streams, budget=float(budget))
                outcomes.update({key: score_case(refs[key], streams[key], thresholds) for key in held})
            calibrated[mode] = {"thresholds": fixed, "model_sha256": sha(file)}
        receipts.append({"held": held, "calibration": cal, "training": train, "forecast_fit": training_notes,
                         "loss_head_sha256": sha(loss_path), "settings": calibrated})
        print(f"Stable-motion residual fold {i+1}/5", flush=True)
    output = {"method": "predict already observed embeddings from 5/12/25 earlier control steps; no test states used for the fit",
              "source_job": run["job"], "feature_source_sha256": sha(args.dino / "summary.json"),
              "reference_sha256": sha(args.references), "layout_sha256": sha(args.layouts),
              "p95_incremental_embedding_readout_ms": float(np.quantile(all_per_point, .95)), "folds": receipts, "results": {}}
    for mode, rows in predictions.items():
        validate(refs, rows)
        path = args.output / f"{mode}.jsonl"
        with path.open("x", encoding="utf-8") as file:
            for key in sorted(rows):
                file.write(json.dumps(rows[key], separators=(",", ":"), allow_nan=False) + "\n")
        output["results"][mode] = {"score_sha256": sha(path), "by_budget": {
            b: {"summary": summarize(refs, C), "subgroups": subgroups(refs, C), "planned_e": predicted_intervention(refs, C)}
            for b, C in options[mode].items()}}
        print(mode, {b: [x["summary"][c]["recall"]["numerator"] for c in CHANNELS] + [x["summary"]["joint_false_alarm"]["numerator"]]
                     for b, x in output["results"][mode]["by_budget"].items()})
    (args.output / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Train threat heads against the highest scoring nonthreat moments inside each fit layout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate_streams import persistent, predicted_intervention
from refine_head import fit as baseline_fit, support_weights
from stage import sha
from temporal_support import Temporal, load_rows, predict as predict_temporal
from train_dense_head import load, score_episode
from train_dino import calibrate, partition, read_reference, score_case, subgroups, summarize, validate


def high_peaks(scores, observation, count=4, separation=10):
    selected = []
    for index in np.argsort(-scores, kind="stable"):
        if all(abs(observation[index] - observation[prior]) >= separation for prior in selected):
            selected.append(index)
            if len(selected) == count:
                break
    return selected


def fit(episodes, refs, keys, preliminary):
    coefficient, bias, _ = preliminary
    values, labels, weights, peaks = [], [], [], {}
    balance = np.zeros(2, dtype=int)
    for key in keys:
        episode = episodes[key]
        eligible = episode.targets[:, 0] >= 0
        x, y, obs = episode.features[eligible], episode.targets[eligible, 0], episode.observed[eligible]
        if not len(y):
            continue
        w = support_weights(refs[key], episode)[eligible].astype(np.float64)
        for value in (0, 1):
            indexes = np.flatnonzero(y == value)
            if not len(indexes):
                continue
            balance[value] += 1
            if value == 0:
                k = indexes[high_peaks(x[indexes] @ coefficient + bias, obs[indexes])]
                w[indexes] *= .50 / w[indexes].sum()
                w[k] += .50 / len(k)
                peaks[key] = obs[k].tolist()
            else:
                w[indexes] = 1 / len(indexes)
        values.append(x)
        labels.append(y)
        weights.append(w)
    if np.any(balance == 0):
        raise ValueError("Both threat classes required in fit partition")
    x, y, w = np.concatenate(values), np.concatenate(labels), np.concatenate(weights)
    w *= len(y) / (2 * balance[y])
    scaler = StandardScaler().fit(x, sample_weight=w)
    new = LogisticRegression(C=.018, max_iter=220, tol=1e-4).fit(scaler.transform(x), y, sample_weight=w)
    coef = (new.coef_[0] / scaler.scale_).astype(np.float32)
    shift = np.float32(new.intercept_[0] - scaler.mean_ @ coef)
    return coef, shift, {"mined_fit_peaks_steps": peaks, "fit_episodes_by_class": balance.tolist(), "optimizer_iterations": int(new.n_iter_[0])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("temporal_fits", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    episodes, readiness, feature_run = load(args.features, refs, "crop-motion")
    loss_series, _ = load_rows(args.features, refs, False, dense=True)
    args.output.mkdir(parents=True, exist_ok=False)
    held_predictions = {}
    budgets = (.1, .05, .00)
    results = {str(rate): {} for rate in budgets}
    folds, fold_report = partition(refs), []
    expected_temporal = json.loads((args.temporal_fits / "summary.json").read_text())
    if expected_temporal["references_sha256"] != sha(args.references) or not expected_temporal["dense_full_head"]:
        raise ValueError("Expected the same defined held-layout temporal method")
    for i, held in enumerate(folds):
        cal = folds[(i + 1) % len(folds)]
        train = sorted(set(refs) - set(held) - set(cal))
        if set(held) != set(expected_temporal["folds"][i]["held"]) or set(cal) != set(expected_temporal["folds"][i]["calibration"]):
            raise ValueError("Using a temporal fit that touched held or calibration layouts")
        base = baseline_fit(episodes, refs, train, 0, {}, {}, [])
        new = fit(episodes, refs, train, base)
        np.savez(args.output / f"fold-{i}-mined-threat.npz", coef=new[0], bias=new[1])
        loss_path = args.temporal_fits / f"fold-{i}-readout.pt"
        tcn = Temporal(loss_series[held[0]]["feature"].shape[-1])
        tcn.load_state_dict(torch.load(loss_path, weights_only=True))
        tcn.eval()
        predictions = {}
        for key in held + cal:
            threat, _ = score_episode(episodes[key], readiness[key], (new, new))
            loss, _ = predict_temporal(tcn, key, loss_series[key], "cpu")
            predictions[key] = {"id": key, "threat_points": threat["threat_points"],
                                "loss_points": persistent(loss["loss_points"], 2, 17)}
        held_predictions.update({key: predictions[key] for key in held})
        c_refs = {key: refs[key] for key in cal}
        thresholds = {}
        for budget in budgets:
            fixed = thresholds[str(budget)] = calibrate(c_refs, predictions, budget=budget)
            results[str(budget)].update({key: score_case(refs[key], predictions[key], fixed) for key in held})
        fold_report.append({"held": held, "calibration": cal, "training": train, "loss_source_sha256": sha(loss_path),
                            "details": new[2], "thresholds": thresholds})
        print(f"Alarm-mined crop-threat fold {i+1}/5", flush=True)
    validate(refs, held_predictions)
    output = args.output / "predictions.jsonl"
    with output.open("x", encoding="utf-8") as file:
        for _, row in sorted(held_predictions.items()):
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    out = {"feature_job": feature_run["job"], "feature_run_sha256": sha(args.features / "summary.json"),
           "references_sha256": sha(args.references), "layouts_sha256": sha(args.layouts), "predictions_sha256": sha(output),
           "fit_negative_focus": "50% of within-episode negative weight on four separated peaks found by the fit-only baseline",
           "folds": fold_report, "budgets": {name: {"summary": summarize(refs, cases), "subgroups": subgroups(refs, cases),
                                                    "planned_e": predicted_intervention(refs, cases)} for name, cases in results.items()}}
    (args.output / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print({name: [record["summary"][c]["recall"]["numerator"] for c in ("threat", "loss")] +
                 [record["summary"]["joint_false_alarm"]["numerator"]] for name, record in out["budgets"].items()})


if __name__ == "__main__":
    main()

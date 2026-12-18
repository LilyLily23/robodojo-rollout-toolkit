#!/usr/bin/env python3
"""Evaluate visual completion using only accepted outcomes, with structural and source controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from refine_head import group
from stage import sha
from train_dino import partition, read_reference
from train_terminal import evaluate, known, score, terminal_point, threshold_options, totals, visual_row

LAGS = (10, 25, 50)
SETTINGS = ("endpoint_all", "endpoint_no_loss_training", "temporal_all", "temporal_no_loss_training")


def context(row):
    observed, ready, values = row
    lagged = [np.maximum(np.searchsorted(observed, observed - steps, side="right") - 1, 0) for steps in LAGS]
    reference = values[lagged[0]]
    smoothed = (values + reference + values[lagged[1]]) / 3.0
    movement = [np.linalg.norm(values - values[prior], axis=1) for prior in lagged]
    features = np.column_stack((values, smoothed, values - values[lagged[-1]], *movement)).astype(np.float32)
    return observed, ready, features


def train_linear(rows, refs, train, human, modes):
    per_group = {}
    for key in train:
        source, target = int(key in human), int(refs[key]["terminal_failure"])
        per_group.setdefault((source, target), []).append(key)
    if len(per_group) != 4:
        raise ValueError("Need successful and failed trajectories from both sources")
    xs, ys, ws = [], [], []
    for (source, label), keys in per_group.items():
        source_mass = .35 if source else .65
        for key in keys:
            observed, ready, x = rows[key]
            valid = np.flatnonzero((observed >= refs[key]["steps"] - 50) & (ready <= refs[key]["steps"] + 25))
            if not len(valid):
                raise ValueError(f"No endpoint observation in training for {key}")
            samples = x[valid[-2:]]
            xs.append(samples)
            ys.append(np.full(len(samples), label))
            ws.append(np.full(len(samples), source_mass * .5 / (len(keys) * len(samples))))
    x, y, weight = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    weight *= len(y)
    scaler = StandardScaler().fit(x, sample_weight=weight)
    model = LogisticRegression(C=.012 if modes.startswith("temporal") else .014, max_iter=260, tol=1e-4)
    model.fit(scaler.transform(x), y, sample_weight=weight)
    coeff = (model.coef_[0] / scaler.scale_).astype(np.float32)
    offset = np.float32(model.intercept_[0] - scaler.mean_ @ coeff)
    return coeff, offset, {f"{'human' if source else 'archive'}_{'fail' if label else 'pass'}": len(keys)
                           for (source, label), keys in per_group.items()}


def cutoff(scores, rate):
    if not scores:
        return None
    return threshold_options(scores, int(len(scores) * rate))[-1][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("human_features", "human_ref", "archive_features", "archive_ref", "layouts", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    approved_humans = read_reference(args.human_ref, args.layouts)
    human = known(approved_humans)
    archive = known(read_reference(args.archive_ref, args.layouts))
    if human.keys() & archive.keys():
        raise ValueError("Duplicate supervised trajectory across input sources")
    refs = {**human, **archive}
    all_rows = {key: visual_row(root / f"{key}.npz", refs[key], endpoint_only=False, dense=is_human)
                for is_human, subset, root in ((True, human, args.human_features), (False, archive, args.archive_features)) for key in subset}
    endpoints = {key: tuple(part[all_rows[key][0] >= refs[key]["steps"] - 52] for part in all_rows[key]) for key in refs}
    recent = {}
    for key, row in all_rows.items():
        selection = row[0] >= refs[key]["steps"] - 115
        expanded = context(tuple(part[selection] for part in row))
        near_end = expanded[0] >= refs[key]["steps"] - 52
        recent[key] = tuple(part[near_end] for part in expanded)
    del all_rows
    folds = partition(approved_humans)
    methods = {name: {"pooled_10": {}, "source_max_05": {}} for name in SETTINGS}
    by_archive = {name: {"pooled_10": {}, "source_max_05": {}} for name in SETTINGS}
    args.output.mkdir(parents=True, exist_ok=False)
    cross_validation = []
    for i, held in enumerate(folds):
        held_groups = {group(approved_humans[key]) for key in held}
        cal_groups = {group(approved_humans[key]) for key in folds[(i + 1) % len(folds)]}
        fit = [key for key in refs if group(refs[key]) not in held_groups | cal_groups]
        calibrate = [key for key in refs if group(refs[key]) in cal_groups and not refs[key]["terminal_failure"]]
        fold_state = {"fold": i, "held_groups": sorted(held_groups), "calibration_groups": sorted(cal_groups), "settings": {}}
        for mode in SETTINGS:
            matrix = recent if mode.startswith("temporal") else endpoints
            study = [key for key in fit if refs[key]["target"] == "negative"] if mode.endswith("no_loss_training") else fit
            coef, bias, sampled = train_linear(matrix, refs, study, human, mode)
            output = args.output / f"fold-{i}-{mode}.npz"
            np.savez(output, coef=coef, bias=bias, lags=LAGS)
            points = {}
            for key in calibrate:
                last = terminal_point(refs[key], score(matrix[key], coef, bias))
                if last:
                    points[key] = last[-1]
            splits = [{key: p for key, p in points.items() if key in collection} for collection in (human, archive)]
            separate_limits = [value for subset in splits if (value := cutoff(subset, .05)) is not None]
            thresholds = {"pooled_10": cutoff(points, .10), "source_max_05": max(separate_limits, default=None)}
            for target, sets in ((methods[mode], human), (by_archive[mode], archive)):
                for key in sets:
                    if group(refs[key]) not in held_groups:
                        continue
                    point = terminal_point(refs[key], score(matrix[key], coef, bias))
                    for field, choice in thresholds.items():
                        target[field][key] = evaluate(refs[key], point, choice)
            fold_state["settings"][mode] = {"training_ids": study, "calibration_success_ids": calibrate, "fit_counts": sampled,
                                             "thresholds": thresholds, "fit_sha256": sha(output)}
        cross_validation.append(fold_state)
        print(f"Terminal readout data source ablation {i+1}/5", flush=True)
    report = {"test_scope": "accepted terminal outcomes only, grouped layouts across sources", "human_refs_sha256": sha(args.human_ref),
              "archive_refs_sha256": sha(args.archive_ref), "layouts_sha256": sha(args.layouts), "folds": cross_validation, "settings": {}}
    for mode in SETTINGS:
        report["settings"][mode] = {"human": {name: totals(rows) for name, rows in methods[mode].items()},
                                      "archive": {name: totals(rows) for name, rows in by_archive[mode].items()}}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for mode, outcomes in report["settings"].items():
        print(mode, outcomes["human"])


if __name__ == "__main__":
    main()

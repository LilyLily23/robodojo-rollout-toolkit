#!/usr/bin/env python3
"""Evaluate a separate visual task-completion head using accepted end outcomes."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from refine_head import group
from stage import sha
from train_dense_head import dense_features
from train_dino import features_of, partition, read_reference
from metrics import terminal_point, threshold_options


def visual_row(path, reference, endpoint_only, dense=False):
    with np.load(path, allow_pickle=False) as source:
        observed = source["observed"]
        request = source["requests"]
        packets = source["packets"]
        if int(source["steps"]) != reference["steps"] or not np.all((observed <= packets) & (packets < request)):
            raise ValueError(f"Unverified media clock {reference['id']}")
        select = observed >= reference["steps"] - 50 if endpoint_only else np.ones(len(observed), dtype=bool)
        if not np.any(select):
            raise ValueError(f"Terminal observations missing in {reference['id']}")
        if dense:
            x = dense_features({"features": source["features"][select], "observed": observed[select]}, "full-head")
            ready = source["available"][select]
        else:
            x = features_of(source["features"][select].astype(np.float32), observed[select], "head-state")
            ready = request[select] + source["latencies_ms"][select, 2].astype(np.float64) * .025
        return observed[select], ready, x


def known(rows):
    return {key: ref for key, ref in rows.items()
            if ref["terminal_source"] == "accepted_sim_verdict" and type(ref["terminal_failure"]) is bool}


def score(row, coefficient, intercept):
    obs, arrive, x = row
    start = perf_counter_ns()
    n = min(len(x), 32)
    for vector in x[:n]:
        _ = float(expit(vector @ coefficient + intercept))
    cpu_ms = (perf_counter_ns() - start) / (n * 1_000_000)
    values = expit(x @ coefficient + intercept)
    at = arrive + cpu_ms * .025
    return {"terminal_points": [[int(obs[i]), float(at[i]), float(values[i])] for i in np.argsort(at, kind="stable")]}


def evaluate(ref, point, threshold):
    return {"present": point is not None, "predicted_failure": point is not None and threshold is not None and point[2] > threshold,
            "ground_truth_failure": ref["terminal_failure"], "structural_target": ref["target"], "last_usable_point": point}


def totals(records):
    predicates = {"verified_fail": lambda r: r["ground_truth_failure"], "verified_success": lambda r: not r["ground_truth_failure"],
                  "failed_without_confirmed_structural_loss": lambda r: r["ground_truth_failure"] and r["structural_target"] == "negative"}
    report = {}
    for name, include in predicates.items():
        chosen = [row for row in records.values() if include(row)]
        report[name] = {"predicted_failure": sum(row["predicted_failure"] for row in chosen),
                        "coverage": sum(row["present"] for row in chosen), "denominator": len(chosen)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("human_features", type=Path)
    parser.add_argument("human_refs", type=Path)
    parser.add_argument("archive_features", type=Path)
    parser.add_argument("archive_refs", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--human-dense", action="store_true")
    args = parser.parse_args()
    human_refs = read_reference(args.human_refs, args.layouts)
    archive_refs = known(read_reference(args.archive_refs, args.layouts))
    refs = {**known(human_refs), **archive_refs}
    if set(human_refs) & set(archive_refs):
        raise ValueError("Feature IDs overlapped")
    archive_rows = {key: visual_row(args.archive_features / f"{key}.npz", ref, endpoint_only=True) for key, ref in archive_refs.items()}
    human_rows = {key: visual_row(args.human_features / f"{key}.npz", ref, endpoint_only=False, dense=args.human_dense)
                  for key, ref in human_refs.items()}
    for key, ref in known(human_refs).items():
        observed, available, x = human_rows[key]
        last = observed >= ref["steps"] - 50
        archive_rows[key] = (observed[last], available[last], x[last])
    args.output.mkdir(parents=True, exist_ok=False)
    reports, preds, archive_test, human_test = [], {}, {}, {}
    folds = partition(human_refs)
    for i, held in enumerate(folds):
        calib = folds[(i + 1) % len(folds)]
        test_groups = {group(human_refs[k]) for k in held}
        cal_groups = {group(human_refs[k]) for k in calib}
        if test_groups & cal_groups:
            raise ValueError("Outer split layout overlap")
        train = [key for key, ref in refs.items() if group(ref) not in test_groups | cal_groups]
        cal_pass = [key for key, ref in refs.items() if group(ref) in cal_groups and not ref["terminal_failure"]]
        y_episode = [int(refs[k]["terminal_failure"]) for k in train]
        n_episodes = np.bincount(y_episode, minlength=2)
        total_points = sum(len(archive_rows[k][2]) for k in train)
        x = np.concatenate([archive_rows[k][2] for k in train])
        y = np.concatenate([np.full(len(archive_rows[k][2]), c) for k, c in zip(train, y_episode)])
        w = np.concatenate([np.full(len(archive_rows[k][2]), total_points / (2 * n_episodes[c] * len(archive_rows[k][2])))
                            for k, c in zip(train, y_episode)])
        scaler = StandardScaler().fit(x, sample_weight=w)
        classifier = LogisticRegression(C=.014, max_iter=160, tol=1e-4).fit(scaler.transform(x), y, sample_weight=w)
        coefficient = (classifier.coef_[0] / scaler.scale_).astype(np.float32)
        intercept = np.float32(classifier.intercept_[0] - scaler.mean_ @ coefficient)
        np.savez(args.output / f"fold-{i}-terminal-head.npz", coef=coefficient, bias=intercept)
        cal_points = {key: terminal_point(refs[key], score(archive_rows[key], coefficient, intercept)) for key in cal_pass}
        maxima = {key: point[-1] if point is not None else None for key, point in cal_points.items()}
        _, threshold, false_alarms = threshold_options(maxima, len(cal_pass) // 10)[-1]
        for key in held:
            preds[key] = {"id": key, **score(human_rows[key], coefficient, intercept)}
            if key in refs:
                human_test[key] = evaluate(refs[key], terminal_point(refs[key], preds[key]), threshold)
        for key, ref in archive_refs.items():
            if group(ref) in test_groups:
                terminal = terminal_point(ref, score(archive_rows[key], coefficient, intercept))
                archive_test[key] = evaluate(ref, terminal, threshold)
        reports.append({"fold": i, "training": train, "held_human": held, "calibration_success_ids": cal_pass,
                        "held_groups": sorted(test_groups), "calibration_groups": sorted(cal_groups),
                        "terminal_threshold": threshold, "success_alarms_at_calibration": len(false_alarms),
                        "training_class_size": n_episodes.tolist()})
        print(f"Independent task head fold {i+1}/5, {len(train)} fit and {len(cal_pass)} calibration successes", flush=True)
    with (args.output / "end-predictions.jsonl").open("x", encoding="utf-8") as file:
        for _, val in sorted(preds.items()):
            file.write(json.dumps(val, separators=(",", ":"), allow_nan=False) + "\n")
    report = {"head": "DINOv2 task terminal failure", "dense_human_full_head": args.human_dense, "human_references_sha256": sha(args.human_refs),
              "archive_references_sha256": sha(args.archive_refs), "human_pixels_sha256": sha(args.human_features / "summary.json"),
              "archive_pixels_sha256": sha(args.archive_features / "summary.json"),
              "prediction_sha256": sha(args.output / "end-predictions.jsonl"), "folds": reports, "human": totals(human_test),
              "archive_held_layouts": totals(archive_test), "human_cases": human_test, "archive_cases": archive_test}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["human"], report["archive_held_layouts"])


if __name__ == "__main__":
    main()

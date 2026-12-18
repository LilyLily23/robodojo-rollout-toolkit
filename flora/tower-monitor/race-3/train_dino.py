#!/usr/bin/env python3
"""Train layout-held-out DINOv2 heads and score causal threat/loss predictions."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from stage import sha

TRACK = Path(__file__).resolve().parent
sys.path.insert(0, str(TRACK.parents[2] / "race2"))
from metrics import calibrate, score_case, summarize, validate

CHANNELS = ("threat", "loss")
VARIANTS = ("head-state", "multi-state", "multi-change")
FPS = 25
LAGS = (5, 15, 35)


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    result = {row["id"]: row for row in rows}
    if not result or len(result) != len(rows):
        raise ValueError(f"Expected distinct episode IDs in {path}")
    return result


def read_reference(path, layouts):
    records = read_rows(path)
    splits = json.loads(layouts.read_text(encoding="utf-8"))["selectors"]
    for row in records.values():
        if row["split"] != "train" or row["layout"] not in splits[str(row["selector"])]["train"]:
            raise ValueError(f"Refusing nontrain layout {row['id']}")
    return records


def model_labels(reference, observed):
    n = len(observed)
    targets = np.full((n, 2), -1, dtype=np.int8)
    if not reference.get("coverage_verified"):
        return targets
    if reference["target"] == "negative":
        targets[:] = 0
    elif reference["target"] == "positive" and reference["loss_step_bounds"]:
        earliest, confirmed = reference["loss_step_bounds"]
        targets[observed < earliest - 4, 1] = 0
        targets[observed >= confirmed, 1] = 1
        if reference["threat_window"]:
            first, stop = reference["threat_window"]
            targets[observed < first - 10, 0] = 0
            targets[observed >= confirmed, 0] = 0
            targets[(observed >= first) & (observed < stop), 0] = 1
    return targets


@dataclass
class Episode:
    id: str
    observed: np.ndarray
    requested: np.ndarray
    encoder_ms: np.ndarray
    features: np.ndarray
    targets: np.ndarray


def features_of(frames, observed, variant):
    views = frames[:, 1:2] if variant == "head-state" else frames
    count, _, _, width = views.shape
    cls = views[:, :, 0]
    spatial = views[:, :, 1:].mean(axis=2)
    features = [cls.reshape(count, -1), spatial.reshape(count, -1)]
    if variant == "multi-change":
        for lag in LAGS:
            prior = np.maximum(0, np.searchsorted(observed, observed - lag, side="right") - 1)
            if np.any(prior > np.arange(count)):
                raise RuntimeError("A feature used future embeddings")
            previous = views[prior]
            cos_drift = 1.0 - np.einsum("nvpd,nvpd->nvp", views, previous)
            features.append(cos_drift.reshape(count, -1))
        prior = np.maximum(0, np.searchsorted(observed, observed - 15, side="right") - 1)
        features.append((cls - cls[prior]).reshape(count, -1))
        initial_cos = 1.0 - np.einsum("nvpd,vpd->nvp", views, views[0])
        features.append(initial_cos.reshape(count, -1))
    return np.ascontiguousarray(np.column_stack(features), dtype=np.float32)


def load_episodes(feature_root, references, variant):
    receipt = json.loads((feature_root / "summary.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in receipt["files"]}
    if set(by_id) != set(references):
        raise ValueError("Encoding and labeled development episode inventories differ")
    episodes = {}
    for key, ref in references.items():
        with np.load(feature_root / f"{key}.npz", allow_pickle=False) as data:
            obs, req, pkt = (data[name] for name in ("observed", "requests", "packets"))
            if (not np.all((obs <= pkt) & (pkt < req)) or np.any(np.diff(obs) <= 0)
                    or int(data["steps"]) != ref["steps"]):
                raise ValueError(f"Invalid observations in {key}")
            x = features_of(data["features"].astype(np.float32), obs, variant)
            episodes[key] = Episode(key, obs, req, data["latencies_ms"][:, 2], x, model_labels(ref, obs))
    return episodes, receipt


def partition(references):
    identifiers = np.asarray(sorted(references))
    groups = np.asarray([100 * references[k]["selector"] + references[k]["layout"] for k in identifiers])
    strata = np.asarray(["timed" if references[k]["loss_window"] else references[k]["target"] for k in identifiers])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=43041)
    assignments = [identifiers[test].tolist() for _, test in splitter.split(identifiers, strata, groups=groups)]
    if set().union(*map(set, assignments)) != set(references):
        raise RuntimeError("Fold assignment is incomplete")
    return assignments


def fit(episodes, fit_ids, channel):
    features, targets, counts = [], [], []
    for key in fit_ids:
        episode = episodes[key]
        labels = episode.targets[:, channel]
        selected = labels >= 0
        y = labels[selected]
        if len(y):
            features.append(episode.features[selected])
            targets.append(y)
            counts.append(np.bincount(y, minlength=2))
    n_episodes_by_class = np.asarray([sum(count[i] > 0 for count in counts) for i in (0, 1)])
    x, y = np.concatenate(features), np.concatenate(targets)
    if np.any(n_episodes_by_class == 0):
        raise ValueError("Both classes required in every fit partition")
    weights = np.concatenate([len(y) / (2.0 * n_episodes_by_class[values] * counts[i][values])
                              for i, values in enumerate(targets)])
    scaler = StandardScaler().fit(x)
    x = scaler.transform(x, copy=False)
    model = LogisticRegression(C=.035, max_iter=140, tol=1e-4, solver="lbfgs")
    model.fit(x, y, sample_weight=weights)
    coeff = (model.coef_[0] / scaler.scale_).astype(np.float32)
    bias = np.float32(model.intercept_[0] - scaler.mean_ @ coeff)
    return coeff, bias, {"labeled_points": np.bincount(y, minlength=2).tolist(),
                         "labeled_episodes_by_class": n_episodes_by_class.tolist(), "n_iter": int(model.n_iter_[0])}


def predict(episode, heads):
    p = {"id": episode.id}
    start = perf_counter_ns()
    for feature in episode.features[:min(30, len(episode.features))]:
        _ = [float(expit(feature @ coefficient + bias)) for coefficient, bias, _ in heads]
    cpu_ms = (perf_counter_ns() - start) / (1_000_000 * min(30, len(episode.features)))
    ready = episode.requested + (episode.encoder_ms.astype(np.float64) + cpu_ms) * FPS / 1000
    for name, (coefficient, bias, _) in zip(CHANNELS, heads):
        values = expit(episode.features @ coefficient + bias)
        p[f"{name}_points"] = [[int(episode.observed[i]), float(ready[i]), float(values[i])]
                                for i in np.argsort(ready, kind="stable")]
    return p, cpu_ms


def subgroups(references, cases):
    predicates = {
        "quiet_completed": lambda r: r["target"] == "negative" and not r["has_visible_risk"] and r["success"],
        "quiet_unfinished": lambda r: r["target"] == "negative" and not r["has_visible_risk"] and not r["success"],
        "near_miss_without_loss": lambda r: r["target"] == "negative" and "near_miss" in r["risk_dispositions"],
        "recovered_without_loss": lambda r: r["target"] == "negative" and "recovered_disturbance" in r["risk_dispositions"],
        "timed_true_structure_loss": lambda r: r["loss_window"] is not None,
    }
    out = {}
    for name, predicate in predicates.items():
        subset = [cases[key] for key, ref in references.items() if predicate(ref)]
        out[name] = {"n": len(subset), "alerted": sum(row["any_alarm"] for row in subset),
                     **{ch: dict(Counter(row[ch]["outcome"] for row in subset)) for ch in CHANNELS}}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    started = perf_counter_ns()
    refs = read_reference(args.references, args.layouts)
    folds = partition(refs)
    episodes, run = load_episodes(args.features, refs, args.variant)
    args.output.mkdir(parents=True, exist_ok=False)
    results, predictions, decision, notes, latency = {}, {}, {}, [], []
    for index, held in enumerate(folds):
        calibration = folds[(index + 1) % len(folds)]
        training = sorted(set(refs) - set(held) - set(calibration))
        seen = [{(refs[k]["selector"], refs[k]["layout"]) for k in fold}
                for fold in (held, calibration, training)]
        if any(seen[i] & seen[j] for i in range(3) for j in range(i + 1, 3)):
            raise RuntimeError("Layout escaped its fold")
        heads = [fit(episodes, training, i) for i in range(len(CHANNELS))]
        np.savez(args.output / f"fold-{index}-heads.npz",
                 **{f"{name}_{part}": value for name, head in zip(CHANNELS, heads)
                    for part, value in zip(("coeff", "bias"), head[:2])})
        fold_predictions = {}
        for key in held + calibration:
            fold_predictions[key], duration = predict(episodes[key], heads)
            if key in held:
                latency.append(duration)
        fixed = calibrate({key: refs[key] for key in calibration}, fold_predictions)
        for key in held:
            row = predictions[key] = fold_predictions[key]
            results[key] = score_case(refs[key], row, fixed)
            effect = {"id": key}
            for name in CHANNELS:
                effect[f"{name}_points"] = sorted([[o, o, score] for o, _, score in row[f"{name}_points"]])
            decision[key] = score_case(refs[key], effect, fixed)
        notes.append({"fold": index, "held_ids": held, "calibration_ids": calibration, "fit_ids": training,
                      "durations": {name: head[2] for name, head in zip(CHANNELS, heads)}, "thresholds": fixed})
        print(f"{args.variant}: fold {index + 1}/5, held {len(held)}, calibration {len(calibration)}, fit {len(training)}", flush=True)
    validate(refs, predictions)
    with (args.output / "predictions.jsonl").open("x", encoding="utf-8") as output:
        for key in sorted(predictions):
            output.write(json.dumps(predictions[key], separators=(",", ":"), allow_nan=False) + "\n")
    report = {"variant": args.variant, "effect_timing_policy": "real replay arrival for selection and observation-only counterfactual",
              "reference_sha256": sha(args.references), "layout_sha256": sha(args.layouts),
              "feature_run_sha256": sha(args.features / "summary.json"), "feature_job": run["job"],
              "predictions_sha256": sha(args.output / "predictions.jsonl"), "folds": notes,
              "result": summarize(refs, results), "if_available_at_observation": summarize(refs, decision),
              "subgroups": subgroups(refs, results), "cases": results, "cpu_readout_ms_p50": float(np.median(latency)),
              "cpu_readout_ms_p95": float(np.quantile(latency, .95)),
              "wall_seconds": (perf_counter_ns() - started) / 1_000_000_000}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"variant": args.variant, "summary": report["result"], "subgroups": report["subgroups"]}, indent=2))


if __name__ == "__main__":
    main()

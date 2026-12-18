#!/usr/bin/env python3
"""Fit DINO heads with visible hard negatives and fold-isolated archive support-loss labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate_streams import persistent, predicted_intervention
from stage import sha
from train_dino import (CHANNELS, Episode, calibrate, features_of, load_episodes, partition, predict,
                        read_reference, score_case, subgroups, summarize, validate)

VARIANTS = ("hard-v2", "hard-motion-v2", "hard-archive-v2")
HARD_DISPOSITIONS = {"near_miss", "recovered_disturbance"}


def group(ref):
    return ref["selector"], ref["layout"]


def accepted_archive_labels(ref, observation):
    labels = np.full((len(observation), 2), -1, dtype=np.int8)
    if ref["target"] == "negative" and ref["impact"] == "quiet":
        labels[:, 1] = 0
    elif ref["target"] == "positive" and ref["consequential"]["kind"] == "persistent_unrecovered":
        event = ref["consequential"]
        labels[observation < event["start_step"] - 8, 1] = 0
        labels[observation >= event["confirmed_step"], 1] = 1
    return labels


def read_archive(root, references, motion):
    receipt = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if {row["id"] for row in receipt["files"]} != references.keys():
        raise ValueError("Encoded archive differs from accepted proxy subset")
    episodes = {}
    for key, ref in references.items():
        with np.load(root / f"{key}.npz", allow_pickle=False) as data:
            observation = data["observed"]
            if (int(data["steps"]) != ref["steps"] or not np.all((observation <= data["packets"]) & (data["packets"] < data["requests"]))
                    or np.any(np.diff(observation) <= 0)):
                raise ValueError(f"Archive timebase mismatch {key}")
            x = read_features(data["features"], observation, motion)
            episodes[key] = Episode(key, observation, data["requests"], data["latencies_ms"][:, 2],
                                    x, accepted_archive_labels(ref, observation))
    return episodes


def read_features(frames, observation, motion):
    frames = frames.astype(np.float32)
    linear = features_of(frames, observation, "head-state")
    if not motion:
        return linear
    features = [linear]
    visual = frames[:, 1]
    for gap in (10, 25, 50):
        prior = np.maximum(0, np.searchsorted(observation, observation - gap, side="right") - 1)
        features.append(1.0 - np.einsum("npd,npd->np", visual, visual[prior]))
        if gap == 25:
            features.append(visual[:, 0] - visual[prior, 0])
    return np.ascontiguousarray(np.column_stack(features), dtype=np.float32)


def support_weights(ref, episode):
    weights = np.ones(len(episode.observed), dtype=np.float32)
    for risk in ref["label_risks"]:
        if risk["disposition"] not in HARD_DISPOSITIONS or risk["start"] is None or risk["end"] is None:
            continue
        start, end = risk["start"][0], risk["end"][1]
        segment = (episode.observed >= start - 5) & (episode.observed <= end + 12)
        weights[segment] = 8.0
    return weights


def class_masses(collection, channel, ref_map, fit_ids, policy):
    episodes, labels, weights, class_counts, used = [], [], [], np.zeros(2, dtype=int), []
    for key in fit_ids:
        episode = collection[key]
        target = episode.targets[:, channel]
        mask = target >= 0
        y = target[mask]
        if not len(y):
            continue
        w = support_weights(ref_map[key], episode)[mask] if policy == "human" else np.ones(len(y), dtype=np.float32)
        w[y == 1] = 1
        per_class = np.bincount(y, weights=w, minlength=2)
        weights.append(w / per_class[y])
        episodes.append(episode.features[mask])
        labels.append(y)
        class_counts += per_class > 0
        used.append(key)
    if not labels or (class_counts == 0).any():
        raise ValueError(f"Missing {policy} examples of a {CHANNELS[channel]} class")
    return np.concatenate(episodes), np.concatenate(labels), np.concatenate(weights), class_counts, used


def fit(humans, href, human_ids, channel, archives, aref, archive_ids):
    h_x, h_y, h_w, h_count, h_ids = class_masses(humans, channel, href, human_ids, "human")
    if channel == 1 and archive_ids:
        a_x, a_y, a_w, a_count, a_ids = class_masses(archives, channel, aref, archive_ids, "archive")
        x, y = np.concatenate((h_x, a_x)), np.concatenate((h_y, a_y))
        w = np.concatenate((h_w * .72 / h_count[h_y], a_w * .28 / a_count[a_y])) * len(y) / 2.0
    else:
        x, y, w = h_x, h_y, h_w * len(h_y) / (2.0 * h_count[h_y])
        a_count, a_ids = np.zeros(2, dtype=int), []
    scaler = StandardScaler().fit(x, sample_weight=w)
    x = scaler.transform(x, copy=False)
    model = LogisticRegression(C=.018, max_iter=160, tol=1e-4)
    model.fit(x, y, sample_weight=w)
    coefficient = np.asarray(model.coef_[0] / scaler.scale_, dtype=np.float32)
    intercept = np.float32(model.intercept_[0] - scaler.mean_ @ coefficient)
    notes = {"human_labeled_class_episodes": h_count.tolist(), "human_ids": h_ids,
             "archive_labeled_class_episodes": a_count.tolist(), "archive_ids": a_ids,
             "optimizer_iterations": int(model.n_iter_[0]), "archive_class_mass": .28 if a_ids else 0.0}
    return coefficient, intercept, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--archive", nargs=2, metavar=("FEATURES", "REFERENCES"), type=Path)
    parser.add_argument("--cal-folds", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if bool(args.archive) != (args.variant == "hard-archive-v2"):
        parser.error("Select both archive features and references for hard-archive-v2")
    start = perf_counter_ns()
    references = read_reference(args.references, args.layouts)
    folds = partition(references)
    episode_data, run = load_episodes(args.features, references, "head-state")
    motion = args.variant == "hard-motion-v2"
    if motion:
        for key, episode in episode_data.items():
            with np.load(args.features / f"{key}.npz", allow_pickle=False) as data:
                episode.features = read_features(data["features"], episode.observed, motion)
    archive_data, archive_refs = {}, {}
    if args.archive:
        archive_data_path, archive_ref_path = args.archive
        archive_refs = read_reference(archive_ref_path, args.layouts)
        archive_data = read_archive(archive_data_path, archive_refs, motion)
    args.output.mkdir(parents=True, exist_ok=False)
    matrices = {"raw": {}, "persist-loss": {}}
    held_results = {name: {} for name in matrices}
    folds_report, head_latencies = [], []
    for index, held in enumerate(folds):
        cal = sorted(key for offset in range(1, args.cal_folds + 1) for key in folds[(index + offset) % len(folds)])
        training = sorted(set(references) - set(held) - set(cal))
        excluded = {group(references[key]) for key in held + cal}
        if any(group(references[key]) in excluded for key in training):
            raise RuntimeError("Grouped held/cal split intersects human training")
        archive_training = [key for key, row in archive_refs.items() if group(row) not in excluded]
        heads = [fit(episode_data, references, training, channel, archive_data, archive_refs, archive_training)
                 for channel in range(len(CHANNELS))]
        np.savez(args.output / f"fold-{index}-heads.npz", **{f"{name}_{part}": value
                 for name, head in zip(CHANNELS, heads) for part, value in zip(("coef", "bias"), head[:2])})
        raw = {}
        for key in held + cal:
            raw[key], readout_latency = predict(episode_data[key], heads)
            if key in held:
                head_latencies.append(readout_latency)
        derived = {key: {**row, "loss_points": persistent(row["loss_points"], 2, 12)} for key, row in raw.items()}
        cal_refs = {key: references[key] for key in cal}
        report = {"fold": index, "held_ids": held, "calibration_ids": cal, "training_ids": training,
                  "excluded_groups": sorted(excluded), "archive_training_ids": archive_training,
                  "training_labels": {channel: head[2] for channel, head in zip(CHANNELS, heads)}}
        for name, pred in (("raw", raw), ("persist-loss", derived)):
            report[name] = fixed = calibrate(cal_refs, pred)
            matrices[name].update({key: pred[key] for key in held})
            held_results[name].update({key: score_case(references[key], pred[key], fixed) for key in held})
        folds_report.append(report)
        print(f"{args.variant} fold {index + 1}/5: {len(training)} human train, {len(archive_training)} archive train, {len(cal)} human calibration", flush=True)
    outputs = {}
    for name, matrix in matrices.items():
        validate(references, matrix)
        path = args.output / f"{name}-predictions.jsonl"
        with path.open("x", encoding="utf-8") as file:
            for _, row in sorted(matrix.items()):
                file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        outcomes = held_results[name]
        outputs[name] = {"sha256": sha(path), "result": summarize(references, outcomes), "subgroups": subgroups(references, outcomes),
                         "planned_e": predicted_intervention(references, outcomes), "outcomes": outcomes}
    report = {"variant": args.variant, "references_sha256": sha(args.references), "layouts_sha256": sha(args.layouts),
              "feature_job": run["job"], "features_sha256": sha(args.features / "summary.json"), "folds": folds_report,
              "method_outputs": outputs, "classification_latency_ms_p95": float(np.quantile(head_latencies, .95)),
              "wall_seconds": (perf_counter_ns() - start) / 1_000_000_000}
    if args.archive:
        report["archive_references_sha256"] = sha(args.archive[1])
        report["archive_feature_summary_sha256"] = sha(args.archive[0] / "summary.json")
    with (args.output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print({name: {"false_alarms": item["result"]["joint_false_alarm"],
                  **{ch: item["result"][ch]["recall"] for ch in CHANNELS}} for name, item in outputs.items()})


if __name__ == "__main__":
    main()

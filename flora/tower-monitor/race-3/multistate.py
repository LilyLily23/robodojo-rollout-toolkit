#!/usr/bin/env python3
"""Separate reversible disturbance from imminent threat and displaced support."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate_streams import persistent, predicted_intervention
from stage import sha
from train_dense_head import load as load_dense
from train_dino import CHANNELS, Episode, calibrate, load_episodes, partition, read_reference, read_rows, score_case, subgroups, summarize, validate

CLASSES = ("supported", "reversible_disturbance", "imminent_threat", "confirmed_loss")


def targets(ref, obs):
    state = np.full(len(obs), -1, dtype=np.int8)
    if not ref["coverage_verified"] or ref["target"] == "unknown":
        return state
    boundary = ref["loss_step_bounds"]
    if ref["target"] == "negative":
        state[:] = 0
    elif boundary:
        state[obs < boundary[0] - 5] = 0
    else:
        return state
    for risk in ref["label_risks"]:
        if risk["disposition"] in ("near_miss", "recovered_disturbance") and risk["start"] and risk["end"]:
            state[(state == 0) & (obs >= risk["start"][0]) & (obs <= risk["end"][1])] = 1
    threat = ref["threat_window"]
    if threat:
        state[(threat[0] <= obs) & (obs < threat[1])] = 2
    if boundary:
        state[obs >= boundary[1]] = 3
    return state


def fit(episodes, refs, identifiers):
    xs, ys, weights = [], [], []
    counts = np.zeros(len(CLASSES), dtype=int)
    for key in identifiers:
        episode = episodes[key]
        labels = targets(refs[key], episode.observed)
        valid = labels >= 0
        y = labels[valid]
        if len(y):
            sizes = np.bincount(y, minlength=len(CLASSES))
            counts += sizes > 0
            xs.append(episode.features[valid])
            ys.append(y)
            weights.append(1 / sizes[y])
    if np.any(counts <= 0):
        raise ValueError("Need one fit sample for every visual state")
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
    w *= len(y) / (len(CLASSES) * counts[y])
    scaler = StandardScaler().fit(x, sample_weight=w)
    model = LogisticRegression(C=.012, max_iter=180, tol=1e-4).fit(scaler.transform(x), y, sample_weight=w)
    coeff = (model.coef_ / scaler.scale_).astype(np.float32)
    bias = (model.intercept_ - coeff @ scaler.mean_).astype(np.float32)
    return coeff, bias, counts.tolist()


def load_qwen(root, refs, mode):
    receipt = json.loads((root / "summary.json").read_text())
    predictions = read_rows(root / f"{mode}-predictions.jsonl")
    validate(refs, predictions)
    if not receipt["packet_causal"] or sha(root / f"{mode}-predictions.jsonl") != receipt["predictions_sha256"][mode]:
        raise ValueError("Unexpected multimodal backbone input")
    by_id = {row["id"]: row for row in receipt["episodes"]}
    episodes, available = {}, {}
    for key, ref in refs.items():
        feature_path = Path(receipt["hidden_files"][key])
        if sha(feature_path) != by_id[key]["hidden_sha256"] or by_id[key]["end_step"] != ref["steps"]:
            raise ValueError(f"Multimodal features did not originate from the approved prefix for {key}")
        with np.load(feature_path, allow_pickle=False) as content:
            x = content[mode].astype(np.float32)
        points = np.asarray(predictions[key]["threat_points"])
        if len(points) != len(x) or len(x) <= 0 or np.any(np.diff(points[:, 0]) <= 0):
            raise ValueError(f"No exact feature/readout alignment for {key}")
        obs = points[:, 0].astype(np.int32)
        ready = available[key] = points[:, 1]
        episodes[key] = Episode(key, obs, obs, np.zeros_like(ready), x, np.full((len(obs), 2), -1))
    return episodes, available, receipt


def score(episode, availability, head):
    coef, bias, _ = head
    start = perf_counter_ns()
    n = min(30, len(episode.features))
    for image in episode.features[:n]:
        softmax(coef @ image + bias)
    cpu_ms = (perf_counter_ns() - start) / (n * 1_000_000)
    probs = softmax(episode.features @ coef.T + bias, axis=1)
    ready = availability + cpu_ms * .025
    result = {"id": episode.id}
    order = np.argsort(ready, kind="stable")
    for channel, cls in zip(CHANNELS, (2, 3)):
        result[f"{channel}_points"] = [[int(episode.observed[i]), float(ready[i]), float(probs[i, cls])] for i in order]
    return result, cpu_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input-mode", choices=("head-state", "dense-full", "dense-crop", "dense-crop-motion", "qwen-head", "qwen-three"),
                        default="head-state")
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    if args.input_mode == "head-state":
        episodes, receipt = load_episodes(args.features, refs, "head-state")
        available = {key: item.requested + item.encoder_ms.astype(np.float64) * .025 for key, item in episodes.items()}
    elif args.input_mode.startswith("qwen-"):
        episodes, available, receipt = load_qwen(args.features, refs, args.input_mode[5:])
    else:
        variant = {"dense-full": "full-head", "dense-crop": "structure-crop", "dense-crop-motion": "crop-motion"}[args.input_mode]
        episodes, available, receipt = load_dense(args.features, refs, variant)
    stride = receipt.get("stride_steps", receipt.get("stride"))
    allowed_gap = max(12, 2 * stride)
    options = {"raw": (1, .10), "persist-loss-3": (3, .10), "conservative": (1, .05), "conservative-persist-3": (3, .05)}
    pred_files = {name: {} for name in options}
    cases = {name: {} for name in options}
    notes, costs = [], []
    args.output.mkdir(parents=True, exist_ok=False)
    folds = partition(refs)
    for i, held in enumerate(folds):
        cal = folds[(i + 1) % len(folds)]
        train = sorted(set(refs) - set(cal) - set(held))
        coef, bias, label_counts = head = fit(episodes, refs, train)
        np.savez(args.output / f"fold-{i}-multi-state-head.npz", coef=coef, bias=bias)
        scored = {}
        for key in held + cal:
            scored[key], cost = score(episodes[key], available[key], head)
            if key in held:
                costs.append(cost)
        more = {key: {**p, "loss_points": persistent(p["loss_points"], 3, allowed_gap)} for key, p in scored.items()}
        cal_ref = {key: refs[key] for key in cal}
        calibrations = {}
        for name, (length, budget) in options.items():
            data = scored if length == 1 else more
            fixed = calibrations[name] = calibrate(cal_ref, data, budget=budget)
            for key in held:
                pred_files[name][key] = data[key]
                cases[name][key] = score_case(refs[key], data[key], fixed)
        notes.append({"fold": i, "fit_ids": train, "cal_ids": cal, "held_ids": held, "classes_fit_episode_counts": label_counts,
                      "thresholds": calibrations})
        print(f"Four defined visual states: {args.input_mode} fold {i+1}/5", flush=True)
    output = {}
    for name in options:
        validate(refs, pred_files[name])
        file = args.output / f"{name}-predictions.jsonl"
        with file.open("x", encoding="utf-8") as stream:
            for key in sorted(pred_files[name]):
                stream.write(json.dumps(pred_files[name][key], separators=(",", ":"), allow_nan=False) + "\n")
        output[name] = {"summary": summarize(refs, cases[name]), "predictions_sha256": sha(file),
                        "subgroups": subgroups(refs, cases[name]), "planned_e": predicted_intervention(refs, cases[name])}
    record = {"architecture": "linear multinomial on causal visual representation", "input_mode": args.input_mode, "classes": CLASSES,
              "persistence_gap_steps": allowed_gap, "input_job": receipt["job"],
              "reference_sha256": sha(args.references), "layout_sha256": sha(args.layouts),
              "input_feature_sha256": sha(args.features / "summary.json"), "folds": notes,
              "algorithms": output, "cpu_readout_ms_p95": float(np.quantile(costs, .95))}
    (args.output / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({name: [out["summary"][ch]["recall"]["numerator"] for ch in CHANNELS] + [out["summary"]["joint_false_alarm"]["numerator"]]
           for name, out in output.items()})


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fit a causal crop-motion threat head with whole-episode negative peak penalties."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit
from torch import nn

from evaluate_streams import persistent, predicted_intervention
from stage import sha
from temporal_support import Temporal, load_rows, predict as predict_temporal
from train_dense_head import load
from train_dino import calibrate, partition, read_reference, score_case, subgroups, summarize, validate

BUDGETS = (.05, .1)


def target_pools(episode, ref):
    labels = episode.targets[:, 0]
    positive = labels == 1
    clean = labels == 0
    early = clean.copy()
    if ref["threat_window"]:
        early &= episode.observed < ref["threat_window"][0]
    hard = np.zeros(len(labels), dtype=bool)
    for risk in ref["label_risks"]:
        if risk["disposition"] in ("near_miss", "recovered_disturbance") and risk["start"] and risk["end"]:
            hard |= (episode.observed >= risk["start"][0] - 5) & (episode.observed <= risk["end"][1] + 12)
    return positive, clean, early, hard & clean


def mean_or_zero(tensors, default):
    return torch.stack(tensors).mean() if tensors else default


def fit(episodes, references, train, dimension, seed, epochs):
    eligible = {key: target_pools(episodes[key], references[key]) for key in train}
    ids = [key for key in train if any(eligible[key][1])]
    pooled = np.concatenate([episodes[key].features[eligible[key][0] | eligible[key][1]] for key in ids])
    mean = pooled.mean(axis=0, dtype=np.float64).astype(np.float32)
    deviation = np.maximum(pooled.std(axis=0, dtype=np.float64).astype(np.float32), .003)
    normalized = {key: torch.from_numpy((episodes[key].features - mean) / deviation) for key in ids}
    masks = {key: tuple(torch.from_numpy(m) for m in eligible[key]) for key in ids}
    torch.manual_seed(seed)
    network = nn.Sequential(nn.Linear(dimension, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(.12), nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(network.parameters(), lr=.00125, weight_decay=.015)
    rng = np.random.default_rng(seed)
    loss_history = []
    for _ in range(epochs):
        total = []
        network.train()
        for group in np.array_split(rng.permutation(ids), (len(ids) + 9) // 10):
            sizes = [len(normalized[key]) for key in group]
            outputs = network(torch.cat([normalized[key] for key in group])).flatten().split(sizes)
            penalty = torch.zeros(())
            negative_peaks, positive_peaks, chronology, marginal, hard_modes = [], [], [], [], []
            for key, logit in zip(group, outputs, strict=True):
                pos, neg, early, hard = masks[key]
                negative = logit[neg]
                if len(negative):
                    peak = torch.topk(negative, min(4, len(negative))).values.mean()
                    negative_peaks.append(F.softplus(peak + .70))
                    marginal.append(F.softplus(negative).mean())
                if hard.any():
                    hard_modes.append(F.softplus(logit[hard]).mean())
                if pos.any():
                    affirmative = logit[pos]
                    peak_pos = torch.topk(affirmative, min(2, len(affirmative))).values.mean()
                    positive_peaks.append(F.softplus(.80 - peak_pos) + .35 * F.softplus(-affirmative).mean())
                    if early.any():
                        before = torch.topk(logit[early], min(4, int(early.sum()))).values.mean()
                        chronology.append(F.softplus(.50 + before - peak_pos))
            loss = (.95 * mean_or_zero(negative_peaks, penalty) + 1.20 * mean_or_zero(positive_peaks, penalty)
                    + .30 * mean_or_zero(chronology, penalty) + .15 * mean_or_zero(marginal, penalty)
                    + .20 * mean_or_zero(hard_modes, penalty))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 4.0)
            optimizer.step()
            total.append(float(loss.detach()))
        loss_history.append(float(np.mean(total)))
    return network.eval(), mean, deviation, loss_history


def score(network, mean, deviation, episode, available, cost_ms):
    matrix = (episode.features - mean) / deviation
    with torch.inference_mode():
        logits = network(torch.from_numpy(matrix)).flatten().numpy()
    timing = available + cost_ms * .025
    return [[int(o), float(t), float(p)] for o, t, p in zip(episode.observed, timing, expit(logits), strict=True)]


def measure(network, mean, deviation, episode):
    from time import perf_counter_ns

    costs = []
    with torch.inference_mode():
        for row in episode.features[:30]:
            start = perf_counter_ns()
            network(torch.from_numpy((row - mean) / deviation)[None])
            costs.append((perf_counter_ns() - start) / 1_000_000)
    return float(np.median(costs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("temporal", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Choose a positive training epoch count")
    refs = read_reference(args.references, args.layouts)
    episodes, available, measured = load(args.features, refs, "crop-motion")
    series, _ = load_rows(args.features, refs, False, dense=True)
    loss_info = json.loads((args.temporal / "summary.json").read_text())
    if loss_info["references_sha256"] != sha(args.references) or not loss_info["dense_full_head"]:
        raise ValueError("Use the prior same-fold temporal loss fits")
    args.output.mkdir(parents=True, exist_ok=False)
    folds = partition(refs)
    results, points, fold_reports = {p: {} for p in BUDGETS}, {}, []
    readout_ms = []
    for index, held in enumerate(folds):
        cal = folds[(index + 1) % len(folds)]
        train = sorted(set(refs) - set(held) - set(cal))
        if set(held) != set(loss_info["folds"][index]["held"]) or set(cal) != set(loss_info["folds"][index]["calibration"]):
            raise ValueError("Temporal loss fit is not isolated from the evaluation layouts")
        net, mu, sigma, curve = fit(episodes, refs, train, episodes[held[0]].features.shape[-1], 500211 + index, args.epochs)
        trained = args.output / f"fold-{index}-event-threat.pt"
        torch.save({"state": net.state_dict(), "mu": torch.from_numpy(mu), "sigma": torch.from_numpy(sigma)}, trained)
        tc = Temporal(series[held[0]]["feature"].shape[-1])
        fixed = args.temporal / f"fold-{index}-readout.pt"
        tc.load_state_dict(torch.load(fixed, weights_only=True))
        tc.eval()
        predictions = {}
        for key in held + cal:
            latency = measure(net, mu, sigma, episodes[key])
            loss, _ = predict_temporal(tc, key, series[key], "cpu")
            predictions[key] = {"id": key, "threat_points": score(net, mu, sigma, episodes[key], available[key], latency),
                                "loss_points": persistent(loss["loss_points"], 2, 17)}
            if key in held:
                readout_ms.append(latency)
        points.update({key: predictions[key] for key in held})
        calibration = {}
        for rate in BUDGETS:
            thresholds = calibration[str(rate)] = calibrate({key: refs[key] for key in cal}, predictions, budget=rate)
            results[rate].update({key: score_case(refs[key], predictions[key], thresholds) for key in held})
        fold_reports.append({"held": held, "calibration": cal, "training": train, "weighted_loss": curve,
                             "heads_sha256": {"risk": sha(trained), "loss": sha(fixed)}, "thresholds": calibration})
        print(f"Episode peak fit {index + 1}/5, cost {curve[-1]:.3f}", flush=True)
    validate(refs, points)
    predictions_path = args.output / "predictions.jsonl"
    with predictions_path.open("x", encoding="utf-8") as file:
        for _, point in sorted(points.items()):
            file.write(json.dumps(point, allow_nan=False, separators=(",", ":")) + "\n")
    result = {str(rate): {"summary": summarize(refs, outcome), "planned_e": predicted_intervention(refs, outcome),
                          "subgroups": subgroups(refs, outcome)} for rate, outcome in results.items()}
    payload = {"experiment": "episode-level negative-peak and earlier-than-risk penalties, two highest positive points",
               "references_sha256": sha(args.references), "layout_sha256": sha(args.layouts), "feature_job": measured["job"],
               "source_features_sha256": sha(args.features / "summary.json"), "predictions_sha256": sha(predictions_path),
               "fit_epochs": args.epochs, "fit_readout_ms_p95": float(np.quantile(readout_ms, .95)), "folds": fold_reports, "results": result}
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print({rate: [item["summary"][ch]["recall"]["numerator"] for ch in ("threat", "loss")] +
           [item["summary"]["joint_false_alarm"]["numerator"]] for rate, item in result.items()})


if __name__ == "__main__":
    main()

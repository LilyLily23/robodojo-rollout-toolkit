#!/usr/bin/env python3
"""Check separate image readouts for board sweeps and localized gripper or part contact."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit

from evaluate_streams import persistent, predicted_intervention
from ohem_threat import fit as mine
from refine_head import fit as linear
from stage import sha
from temporal_support import Temporal, load_rows, predict as temporal_predict
from train_dense_head import load, score_episode
from train_dino import calibrate, partition, read_reference, score_case, subgroups, summarize, validate

BOARD = "carried_board_sweep"


def select_labels(samples, refs, board):
    subsets = {}
    for key, episode in samples.items():
        targets = episode.targets.copy()
        ref = refs[key]
        if (ref["mechanism"] == BOARD) != board:
            targets[targets[:, 0] == 1, 0] = 0
        active_mechanisms = [r for r in ref["label_risks"] if (r["mechanism"] == BOARD) == board]
        subsets[key] = replace(episode, targets=targets)
        refs[key] = {**ref, "label_risks": active_mechanisms}
    return subsets


def training_scale(head, samples, keys):
    peaks = [float(np.max(samples[key].features[samples[key].targets[:, 0] == 0] @ head[0] + head[1]))
             for key in keys if np.any(samples[key].targets[:, 0] == 0)]
    return float(np.median(peaks)), max(float(np.quantile(peaks, .75) - np.quantile(peaks, .25)), .6)


def all_models(boards, contacts, board_refs, contact_refs, fit_ids):
    fitted = []
    for group, relevant in ((boards, board_refs), (contacts, contact_refs)):
        original = linear(group, relevant, fit_ids, 0, {}, {}, [])
        head = mine(group, relevant, fit_ids, original)
        fitted.append((head, training_scale(head, group, fit_ids)))
    return fitted


def predict(key, columns, readiness, fitted):
    points, costs = [], []
    for episodes, (head, (center, spread)) in zip(columns, fitted, strict=True):
        row, cost = score_episode(episodes[key], readiness[key], (head, head))
        costs.append(cost)
        values = np.asarray(row["threat_points"], dtype=np.float64)
        logits = logit(np.clip(values[:, 2], 1e-7, 1 - 1e-7))
        values[:, 2] = (logits - center) / spread
        points.append(values)
    obs = points[0][:, 0]
    if not np.array_equal(obs, points[1][:, 0]):
        raise ValueError("Independent threat models must share an observation stream")
    ready = readiness[key] + sum(costs) * .025
    scores = expit(np.max([p[:, 2] for p in points], axis=0))
    return [[int(o), float(a), float(s)] for o, a, s in zip(obs, ready, scores, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("dino", "references", "layouts", "temporal", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    board_refs, contact_refs = refs.copy(), refs.copy()
    base, readiness, run = load(args.dino, refs, "crop-motion")
    boards, contacts = select_labels(base, board_refs, True), select_labels(base, contact_refs, False)
    time_data, _ = load_rows(args.dino, refs, False, dense=True)
    recorded_loss = json.loads((args.temporal / "summary.json").read_text())
    if recorded_loss["references_sha256"] != sha(args.references) or not recorded_loss["dense_full_head"]:
        raise ValueError("Expected the same labeled source and causal loss folds")
    args.output.mkdir(parents=True, exist_ok=False)
    folds = partition(refs)
    results, point_sets, notes = {str(p): {} for p in (.05, .1)}, {}, []
    for i, hold in enumerate(folds):
        cal = folds[(i + 1) % len(folds)]
        train = sorted(set(refs) - set(cal) - set(hold))
        if set(hold) != set(recorded_loss["folds"][i]["held"]) or set(cal) != set(recorded_loss["folds"][i]["calibration"]):
            raise ValueError("Candidate heads and loss do not use matching held layouts")
        heads = all_models(boards, contacts, board_refs, contact_refs, train)
        saved = args.output / f"fold-{i}-mechanisms.npz"
        np.savez(saved, **{f"{j}_{name}": value for j, (head, norm) in enumerate(heads)
                           for name, value in zip(("coef", "bias", "cal_normalization"), (*head[:2], norm), strict=True)})
        loss_path = args.temporal / f"fold-{i}-readout.pt"
        loss_head = Temporal(2048)
        loss_head.load_state_dict(torch.load(loss_path, weights_only=True))
        loss_head.eval()
        predictions = {}
        for key in hold + cal:
            loss, _ = temporal_predict(loss_head, key, time_data[key], "cpu")
            predictions[key] = {"id": key, "threat_points": predict(key, (boards, contacts), readiness, heads),
                                "loss_points": persistent(loss["loss_points"], 2, 17)}
        thresholds = {}
        for budget, target in results.items():
            fixed = thresholds[budget] = calibrate({key: refs[key] for key in cal}, predictions, budget=float(budget))
            target.update({key: score_case(refs[key], predictions[key], fixed) for key in hold})
        point_sets.update({key: predictions[key] for key in hold})
        notes.append({"held": hold, "calibration": cal, "training": train, "fit_sha256": sha(saved), "loss_sha256": sha(loss_path),
                      "train_negative_peak_normalization": [norm for _, norm in heads], "thresholds": thresholds})
        print(f"Separate mechanism head fold {i+1}/5", flush=True)
    validate(refs, point_sets)
    path = args.output / "predictions.jsonl"
    with path.open("x", encoding="utf-8") as file:
        for _, row in sorted(point_sets.items()):
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    report = {"scope": "development only", "feature_run": run["job"], "feature_sha256": sha(args.dino / "summary.json"),
              "references_sha256": sha(args.references), "layouts_sha256": sha(args.layouts), "predictions_sha256": sha(path),
              "mechanisms": ["carried board sweep", "gripper, arm or carried small-piece contact"], "folds": notes,
              "results": {budget: {"summary": summarize(refs, value), "subgroups": subgroups(refs, value),
                                   "planned_e": predicted_intervention(refs, value)} for budget, value in results.items()}}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({b: [v["summary"][ch]["recall"]["numerator"] for ch in ("threat", "loss")] + [v["summary"]["joint_false_alarm"]["numerator"]]
           for b, v in report["results"].items()})


if __name__ == "__main__":
    main()

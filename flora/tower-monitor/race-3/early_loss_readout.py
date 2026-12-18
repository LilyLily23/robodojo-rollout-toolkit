#!/usr/bin/env python3
"""Test whether denser sampling and early-confirmation supervision reduce structural loss delay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_streams import persistent
from multistate import CLASSES, targets
from stage import sha
from temporal_support import Temporal, batch, optimize, predict, set_weights
from train_dense_head import dense_features
from train_dino import calibrate, partition, read_reference, score_case, subgroups, summarize, validate

SETTINGS = ((10, False), (10, True), (5, False), (5, True))


def load_features(root, references):
    receipt = json.loads((root / "summary.json").read_text())
    rows = {row["id"]: row for row in receipt["files"]}
    if not receipt["packet_causal"] or rows.keys() != references.keys():
        raise ValueError("The study only accepts the complete reviewed prefix extraction")
    features = {stride: {} for stride in (5, 10)}
    for key, row in rows.items():
        path = root / f"{key}.npz"
        if sha(path) != row["sha256"]:
            raise ValueError(f"Changed audited visual feature {key}")
        ref = references[key]
        with np.load(path, allow_pickle=False) as data:
            obs, request, packet, arrival = (data[field] for field in ("observed", "requests", "packets", "available"))
            if not np.all((obs <= packet) & (packet < request) & (request <= arrival)) or ref["steps"] != int(data["steps"]):
                raise ValueError(f"Invalid prefix inputs for {key}")
            for stride, entries in features.items():
                ticks = np.arange(stride, ref["steps"] + 1, stride)
                indices = np.searchsorted(request, ticks, side="right") - 1
                choose = (indices >= 0) & (indices > np.r_[-1, indices[:-1]])
                index = indices[choose]
                steps = obs[index]
                state = dense_features({"features": data["features"][index], "observed": steps}, "full-head")
                ready = np.maximum(ticks[choose], arrival[index])
                entries[key] = {"obs": steps, "ready": ready, "feature": state,
                                "target": targets(ref, steps), "archive": False}
    return features


def train_early(rows, refs, ids, fold):
    seed = 77100 + fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Temporal(rows[ids[0]]["feature"].shape[-1])
    optim = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.006)
    weights, counts = set_weights(rows, ids, len(CLASSES), 1.0)
    for key in ids:
        if not refs[key]["loss_step_bounds"]:
            continue
        entry = rows[key]
        where = entry["target"] == 3
        initial = entry["obs"][where] - refs[key]["loss_step_bounds"][1]
        impact = np.where(initial <= 35, 8.0, np.where(initial <= 90, 3.0, 1.0))
        if len(initial):
            weights[key][where] *= impact / impact.mean()
    useful = np.asarray([key for key in ids if np.any(weights[key] > 0)])
    batches = (len(useful) + 11) // 12
    loss_history = []
    for _ in range(14):
        epoch = 0.0
        model.train()
        for keys in np.array_split(rng.permutation(useful), batches):
            x, y, w = batch(rows, keys, weights, "cpu")
            error = F.cross_entropy(model(x).transpose(1, 2), y, ignore_index=-1, reduction="none")
            loss = (error * w).sum()
            optim.zero_grad(set_to_none=True)
            (loss * batches).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optim.step()
            epoch += float(loss.detach())
        loss_history.append(epoch)
    return model.eval(), {"human_labeled_episodes_per_class": counts, "training_objective": loss_history}


def study(output, refs, rows, stride, early):
    settled, folds = {}, partition(refs)
    names = {f"{budget}-{p}": (budget, p) for budget in (.05, .10) for p in (1, 2)}
    cases, files = {name: {} for name in names}, {name: {} for name in names}
    for i, held in enumerate(folds):
        calibration = folds[(i + 1) % len(folds)]
        training = sorted(set(refs) - set(held) - set(calibration))
        model, notes = train_early(rows, refs, training, i) if early else optimize(rows, training, [], "cpu", 14, i)
        model_path = output / f"fold-{i}.pt"
        torch.save(model.state_dict(), model_path)
        measurements = {}
        for key in held + calibration:
            row, ms = predict(model, key, rows[key], "cpu")
            measurements[key] = ({**row, "threat_points": []}, ms)
        thresholds = {}
        for name, (budget, repeats) in names.items():
            adjusted = {key: {**row, "loss_points": persistent(row["loss_points"], repeats, stride + 7)}
                        if repeats > 1 else row for key, (row, _) in measurements.items()}
            cuts = thresholds[name] = calibrate({key: refs[key] for key in calibration}, adjusted, budget=budget)
            cases[name].update({key: score_case(refs[key], adjusted[key], cuts) for key in held})
            files[name].update({key: adjusted[key] for key in held})
        settled[i] = {"held": held, "calibration": calibration, "training": training, "model_sha256": sha(model_path),
                      "fit": notes, "thresholds": thresholds,
                      "held_readout_ms_p95": float(np.quantile([measurements[key][1] for key in held], .95))}
        print(f"Loss cadence {stride} early={early} fold {i+1}/5", flush=True)
    report = {}
    for name in names:
        file = output / f"{name}-predictions.jsonl"
        validate(refs, files[name])
        with file.open("x", encoding="utf-8") as handle:
            for key in sorted(refs):
                handle.write(json.dumps(files[name][key], allow_nan=False, separators=(",", ":")) + "\n")
        summary = summarize(refs, cases[name])
        report[name] = {"summary": summary, "subgroups": subgroups(refs, cases[name]), "predictions_sha256": sha(file),
                        "confirmed_within_25_control_steps": sum(row["loss"]["outcome"] == "confirmed" and
                                                                 row["loss"]["time_from_window_boundary"] <= 25 for row in cases[name].values())}
    return {"folds": settled, "variants": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("embeddings", "references", "layouts", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    refs = read_reference(args.references, args.layouts)
    encoded = load_features(args.embeddings, refs)
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"refs_sha256": sha(args.references), "layout_sha256": sha(args.layouts),
              "features_sha256": sha(args.embeddings / "summary.json"),
              "study": "loss-only, fitting three folds and independently calibrating one before each held fold", "settings": {}}
    for stride, early in SETTINGS:
        name = f"stride-{stride}-{'early' if early else 'uniform'}"
        folder = args.output / name
        folder.mkdir()
        result["settings"][name] = study(folder, refs, encoded[stride], stride, early)
        counts = result["settings"][name]["variants"]["0.05-2"]
        print(name, counts["summary"]["loss"]["recall"], counts["summary"]["joint_false_alarm"],
              counts["summary"]["loss"]["median_lead_or_delay_steps"], flush=True)
    (args.output / "summary.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

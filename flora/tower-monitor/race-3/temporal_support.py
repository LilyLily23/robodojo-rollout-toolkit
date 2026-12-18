#!/usr/bin/env python3
"""Train a small causal temporal model on DINOv2 and approved support annotations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from evaluate_streams import persistent, predicted_intervention
from multistate import CLASSES, targets
from refine_head import accepted_archive_labels, group
from stage import sha
from train_dense_head import dense_features
from train_dino import CHANNELS, calibrate, features_of, partition, read_reference, score_case, subgroups, summarize, validate

GRID = 10
DILATIONS = (1, 2, 4)
HISTORY = 1 + 2 * sum(DILATIONS)


class Temporal(nn.Module):
    def __init__(self, width, hidden=64):
        super().__init__()
        self.project = nn.Linear(width, hidden)
        self.blocks = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, dilation=lag) for lag in DILATIONS])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in DILATIONS])
        self.dropout = nn.Dropout(.12)
        self.readout = nn.Linear(hidden, len(CLASSES))

    def forward(self, inputs):
        x = self.project(inputs)
        for block, norm, step in zip(self.blocks, self.norms, DILATIONS, strict=True):
            temporal = block(F.pad(x.transpose(1, 2), (step * 2, 0))).transpose(1, 2)
            x = norm(x + self.dropout(F.gelu(temporal)))
        return self.readout(x)


def dense_series(data):
    req, obs = data["requests"], data["observed"]
    ticks = np.arange(GRID, int(data["steps"]) + 1, GRID)
    positions = np.searchsorted(req, ticks, side="right") - 1
    chosen = (positions >= 0) & (positions > np.r_[-1, positions[:-1]])
    index = positions[chosen]
    values = dense_features({"features": data["features"][index], "observed": obs[index]}, "full-head")
    return obs[index], np.maximum(ticks[chosen], data["available"][index]), values


def load_rows(root, refs, archive, dense=False):
    receipt = json.loads((root / "summary.json").read_text())
    if {row["id"] for row in receipt["files"]} != refs.keys() or GRID % receipt["stride_steps"] != 0:
        raise ValueError("The causal encoding's manifest/grid does not match the training rows")
    episodes = {}
    for key, ref in refs.items():
        with np.load(root / f"{key}.npz", allow_pickle=False) as files:
            select = files["requests"] % GRID == 0
            request = files["requests"][select]
            obs = files["observed"][select]
            pkt = files["packets"][select]
            if not len(obs) or not np.all((obs <= pkt) & (pkt < request)) or int(files["steps"]) != ref["steps"]:
                raise ValueError(f"Invalid input acquisition in {key}")
            if dense:
                obs, ready, values = dense_series(files)
            else:
                values = features_of(files["features"][select].astype(np.float32), obs, "head-state")
                ready = request + files["latencies_ms"][select, 2].astype(np.float64) * .025
            state = accepted_archive_labels(ref, obs)[:, 1] if archive else targets(ref, obs)
            episodes[key] = {"obs": obs, "ready": ready, "feature": values, "target": state, "archive": archive}
    return episodes, receipt


def set_weights(episodes, ids, num_classes, mass):
    counts = {key: np.bincount(episodes[key]["target"][episodes[key]["target"] >= 0], minlength=num_classes) for key in ids}
    episodes_labeled = np.sum([values > 0 for values in counts.values()], axis=0)
    if not np.all(episodes_labeled > 0):
        raise ValueError("Every training class needs at least one distinct episode")
    weights = {}
    for key, counts_by_class in counts.items():
        labels = episodes[key]["target"]
        valid = labels >= 0
        w = np.zeros(len(labels), dtype=np.float32)
        w[valid] = mass / (num_classes * episodes_labeled[labels[valid]] * counts_by_class[labels[valid]])
        weights[key] = w
    return weights, episodes_labeled.tolist()


def batch(rows, ids, weights, device):
    width = rows[ids[0]]["feature"].shape[-1]
    length = max(len(rows[key]["target"]) for key in ids)
    matrix = np.zeros((len(ids), length, width), dtype=np.float32)
    label = np.full((len(ids), length), -1, dtype=np.int64)
    weight = np.zeros(label.shape, dtype=np.float32)
    for index, key in enumerate(ids):
        row = rows[key]
        n = len(row["target"])
        matrix[index, :n] = row["feature"] * 16.0
        label[index, :n] = row["target"]
        weight[index, :n] = weights[key]
    return tuple(torch.from_numpy(t).to(device) for t in (matrix, label, weight))


def optimize(episodes, human, archive, device, epochs, fold):
    seed = 77100 + fold
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    model = Temporal(episodes[human[0]]["feature"].shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.006)
    weights, human_counts = set_weights(episodes, human, len(CLASSES), .78 if archive else 1.0)
    archive_counts = []
    if archive:
        a_weight, archive_counts = set_weights(episodes, archive, 2, .22)
        weights.update(a_weight)
    ids = np.asarray([key for key in (*human, *archive) if np.any(weights[key] > 0)])
    n_batches = (len(ids) + 11) // 12
    losses = []
    for _ in range(epochs):
        order = generator.permutation(ids)
        total = 0.0
        model.train()
        for keys in np.array_split(order, n_batches):
            x, y, weight = batch(episodes, keys, weights, device)
            logits = model(x)
            is_weak = torch.tensor([episodes[key]["archive"] for key in keys], device=device)
            weak_labels = y[is_weak]
            loss = logits.new_zeros(())
            if len(keys) > len(weak_labels):
                clean = F.cross_entropy(logits[~is_weak].transpose(1, 2), y[~is_weak], reduction="none", ignore_index=-1)
                loss = (clean * weight[~is_weak]).sum()
            if len(weak_labels):
                weak_logits = logits[is_weak]
                p = weak_logits[..., 3] - torch.logsumexp(weak_logits[..., :3], dim=-1)
                weak = F.binary_cross_entropy_with_logits(p, weak_labels.clamp_min(0).float(), reduction="none")
                loss = loss + (weak * weight[is_weak]).sum()
            optimizer.zero_grad(set_to_none=True)
            (loss * n_batches).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            total += float(loss.detach())
        losses.append(total)
    return model.eval(), {"human_labeled_episodes_per_class": human_counts, "archive_labeled_episodes_by_loss": archive_counts,
                          "weighted_training_loss": losses, "fit_episode_count": len(ids)}


def predict(model, key, row, device):
    x = torch.from_numpy(row["feature"] * 16.0).to(device)
    with torch.inference_mode():
        scores = model(x[None]).softmax(-1)[0].cpu().numpy()
        # The causal readout receives at most HISTORY embeddings per request.
        model(x[None, :HISTORY])[:, -1].cpu()
        once = []
        for index in np.linspace(0, len(x) - 1, min(5, len(x))).astype(int):
            start = perf_counter_ns()
            y = model(x[None, max(0, index - HISTORY + 1):index + 1]).softmax(-1)[0, -1].cpu().numpy()
            once.append((perf_counter_ns() - start) / 1_000_000)
            if not np.allclose(scores[index], y, atol=1e-5, rtol=1e-5):
                raise RuntimeError(f"Future suffix changed predictions for {key}/{index}")
    ms = float(np.median(once))
    times = row["ready"] + ms * .025
    order = np.argsort(times, kind="stable")
    prediction = {"id": key}
    for field, k in zip(CHANNELS, (2, 3)):
        prediction[f"{field}_points"] = [[int(row["obs"][i]), float(times[i]), float(scores[i, k])] for i in order]
    return prediction, ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", nargs=2, type=Path, metavar=("FEATURES", "REFERENCES"))
    parser.add_argument("--dense-full-head", action="store_true")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.epochs <= 0 or (args.device == "cuda" and torch.cuda.device_count() != 1):
        parser.error("Choose a positive epoch budget and exactly one assigned GPU if using CUDA")
    started = perf_counter_ns()
    refs = read_reference(args.references, args.layouts)
    humans, human_run = load_rows(args.features, refs, False, dense=args.dense_full_head)
    archive_refs, archive_data = {}, {}
    if args.archive:
        archive_refs = read_reference(args.archive[1], args.layouts)
        archive_data, archive_run = load_rows(args.archive[0], archive_refs, True)
    if humans.keys() & archive_data.keys():
        raise ValueError("Archive and human episodes overlap")
    data = {**humans, **archive_data}
    args.output.mkdir(parents=True, exist_ok=False)
    specs = {"raw": (1, .1), "persist-2": (2, .1), "conservative": (1, .05)}
    all_cases = {name: {} for name in specs}
    all_points = {name: {} for name in specs}
    folds = partition(refs)
    details, costs = [], []
    for index, held in enumerate(folds):
        cal = folds[(index + 1) % len(folds)]
        exclude = {group(refs[key]) for key in held + cal}
        train = sorted(set(refs) - set(held) - set(cal))
        weak = [key for key, r in archive_refs.items() if group(r) not in exclude]
        model, notes = optimize(data, train, weak, args.device, args.epochs, index)
        torch.save(model.cpu().state_dict(), args.output / f"fold-{index}-readout.pt")
        model.to(args.device)
        predictions, cal_refs = {}, {key: refs[key] for key in cal}
        for key in held + cal:
            predictions[key], cost = predict(model, key, humans[key], args.device)
            if key in held:
                costs.append(cost)
        persistent_loss = {key: {**row, "loss_points": persistent(row["loss_points"], 2, 17)} for key, row in predictions.items()}
        thresholds = {}
        for name, (length, budget) in specs.items():
            points = persistent_loss if length > 1 else predictions
            fixed = thresholds[name] = calibrate(cal_refs, points, budget=budget)
            for key in held:
                all_points[name][key] = points[key]
                all_cases[name][key] = score_case(refs[key], points[key], fixed)
        details.append({"fold": index, "held": held, "calibration": cal, "human_train": train,
                        "archive_train": weak, "training": notes, "thresholds": thresholds})
        print(f"Causal temporal fold {index+1}/5, weak episodes={len(weak)}, final loss={notes['weighted_training_loss'][-1]:.4f}", flush=True)
    methods = {}
    for name, points in all_points.items():
        validate(refs, points)
        path = args.output / f"{name}-predictions.jsonl"
        with path.open("x", encoding="utf-8") as file:
            for _, row in sorted(points.items()):
                file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        cases = all_cases[name]
        methods[name] = {"summary": summarize(refs, cases), "planned_e": predicted_intervention(refs, cases),
                         "subgroups": subgroups(refs, cases), "predictions_sha256": sha(path)}
    report = {"model": "DINOv2 four-state causal temporal support", "dilations": DILATIONS, "stride_steps": GRID, "left_context_points": HISTORY-1,
              "epochs": args.epochs, "device": args.device, "dense_full_head": args.dense_full_head,
              "encoder_job": human_run["job"], "archive_job": archive_run["job"] if args.archive else None,
              "references_sha256": sha(args.references), "layout_sha256": sha(args.layouts), "human_features_sha256": sha(args.features / "summary.json"),
              "archive_features_sha256": sha(args.archive[0] / "summary.json") if args.archive else None,
              "folds": details, "methods": methods, "readout_ms_p95": float(np.quantile(costs, .95)),
              "wall_seconds": (perf_counter_ns() - started) / 1_000_000_000}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({name: [out["summary"][ch]["recall"]["numerator"] for ch in CHANNELS] + [out["summary"]["joint_false_alarm"]["numerator"]]
           for name, out in methods.items()})


if __name__ == "__main__":
    main()

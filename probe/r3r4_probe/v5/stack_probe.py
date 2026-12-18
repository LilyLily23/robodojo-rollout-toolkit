"""Fit a second-stage probe on nested, out-of-fold first-stage logits."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from probe_train import HEADS, TASKS, Trial, Windows, fit, infer, open_data, save_scores, score_summary, stable_prob, targets, write_json
from onset_select import read


def row_features(probabilities, last, average, maximum, count, step, task):
    """The current row and causal history of each first-stage head."""
    shape = probabilities.shape[:-2]
    clock = np.broadcast_to(np.asarray(step)[..., None] / 1000., (*shape, 1))
    n = np.broadcast_to(np.asarray(count)[..., None] / 20., (*shape, 1))
    onehot = np.broadcast_to(np.eye(len(TASKS), dtype=np.float32)[task], (*shape, len(TASKS)))
    inputs = [clock, n, onehot, probabilities.mean(-2), probabilities.std(-2)]
    for block in (probabilities, probabilities - last, probabilities - average, maximum):
        inputs.append(block.reshape(*shape, -1))
    return np.concatenate(inputs, axis=-1).astype(np.float32)


def input_matrix(logits, data, ids):
    p = stable_prob(np.stack(logits, axis=-2))
    n, time = p.shape[:2]
    c = np.arange(1, time + 1, dtype=np.float32)[None, :, None, None]
    runs = np.cumsum(p, axis=1) / c
    max_so_far = np.maximum.accumulate(p, axis=1)
    prev = np.concatenate((p[:, :1], p[:, :-1]), axis=1)
    clocks = np.zeros((n, time), dtype=np.float32)
    for i, row in enumerate(data.subset(ids)):
        clocks[i, :len(row["clocks"])] = row["clocks"]
    return row_features(p, prev, runs, max_so_far, c[0, :, 0, 0], clocks, data.task[ids, None].numpy())


def pad(data, paths, split, ids):
    out = []
    order = data.subset(ids)
    for path in paths:
        candidate = {r["id"]: np.asarray(r["logits"], dtype=np.float32) for r in read(path.parent / f"{split}-{path.stem}.gz")}
        logits = np.zeros((len(ids), data.T, len(HEADS)), dtype=np.float32)
        for i, row in enumerate(order):
            values = candidate[row["id"]]
            logits[i, :len(values)] = values
        out.append(logits)
    return out


def fit_stack(x, label, weights, weak, clean, name):
    out = []
    for k in range(len(HEADS)):
        w = weights[:, :, k].copy() + .25 * weak
        w[clean] *= 1.30
        use = w > 0.
        y = label[:, :, k][use]
        w = w[use]
        w *= np.where(y > .5, min(23., w[y == 0].sum() / max(1., w[y == 1].sum())), 1.)
        if name == "stack_linear":
            model = LogisticRegression(C=.22, max_iter=160)
        else:
            model = HistGradientBoostingClassifier(max_iter=58, learning_rate=.06, min_samples_leaf=52,
                                                   max_leaf_nodes=9, l2_regularization=6., early_stopping=False,
                                                   random_state=1626)
        out.append(model.fit(x[use], y, sample_weight=w))
    return out


def logits(models, x):
    return np.stack([model.decision_function(x.reshape(-1, x.shape[-1])) for model in models], -1).reshape(*x.shape[:2], -1).astype(np.float32)


def run(args):
    data = open_data(args)
    sup = targets(data)
    hard, weights, _, weak, _ = [x.numpy() for x in sup]
    trials = []
    for path in args.models:
        blob = torch.load(path, map_location="cpu", weights_only=True)
        trials.append(Trial(**blob["trial"]))
    args.out.mkdir(parents=True, exist_ok=False)
    names = ("stack_linear", "stack_tree")
    trace = {name: {} for name in names}
    cache = {name: [] for name in names}
    for outer in range(3):
        train, dev = data.folds(outer)
        held = [k for k in range(3) if k != outer]
        staged = []
        for child in trials:
            result = np.zeros((len(train), data.T, len(HEADS)), dtype=np.float32)
            groups = np.asarray([r["fold"] for r in data.subset(train)])
            for part in held:
                test = groups == part
                model, _, _, _ = fit(data, sup, child, train[~test], None, f"nested{outer}-{part}", 781, args.epochs)
                x, _ = data.input(child.bank, train[~test], f"nested{outer}-{part}")
                result[test] = infer(model, child, x, data, train[test])
            staged.append(result)
        x = input_matrix(staged, data, train)
        ev = input_matrix(pad(data, args.models, "oof", dev), data, dev)
        clean = Windows(data.subset(train), data.T).clean
        for name in names:
            models = fit_stack(x, hard[train], weights[train], weak[train], clean, name)
            pred = logits(models, ev)
            cache[name].append(pred)
            trace[name][str(outer)] = score_summary(Windows(data.subset(dev), data.T), pred)
            print(name, outer, trace[name][str(outer)], flush=True)
        write_json(args.out / "search.json", trace)
    train = np.concatenate([data.folds(fold)[1] for fold in range(3)])
    cal = data.members["calibration"]
    x = input_matrix(pad(data, args.models, "oof", train), data, train)
    ev = input_matrix(pad(data, args.models, "cal", cal), data, cal)
    clean = Windows(data.subset(train), data.T).clean
    children = [p.read_bytes() for p in args.models]
    for name in names:
        models = fit_stack(x, hard[train], weights[train], weak[train], clean, name)
        save_scores(args.out / f"cal-{name}.gz", data.subset(cal), logits(models, ev))
        save_scores(args.out / f"oof-{name}.gz", data.subset(train), np.concatenate(cache[name]))
        torch.save({"kind": "stack", "heads": HEADS, "models": models,
                    "children": children, "names": [p.stem for p in args.models]}, args.out / f"{name}.pt")
    write_json(args.out / "frozen-models.json", {"materialized": names})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "layers", "tokens", "assignment", "annotations", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args)

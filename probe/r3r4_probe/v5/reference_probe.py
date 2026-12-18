"""Probe whether a hidden-state transition resembles annotated transitions or clean progress."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from probe_train import HEADS, BANKS, open_data, save_scores, score_summary, targets, Windows, write_json


BANKS.update({
    "memory_visual": ("v12", "v9", "plan", "history"),
    "memory_early": ("v5", "v9", "v12"),
    "memory_expert": ("v12", "a5", "a9", "a13", "tok_stats", "plan", "history"),
})


def l2_norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-4)


def representation(x):
    previous = np.concatenate((x[:, :1], x[:, :-1]), axis=1)
    unit = l2_norm(x)
    change = l2_norm(x - previous)
    origin = l2_norm(x - x[:, :1])
    return np.concatenate((.79 * unit, .48 * change, .38 * origin), axis=-1)


def reference(x, fit, valid, hard, mass, weak, groups, clocks, tasks):
    v = valid[fit]
    return {"value": x[fit][v], "hard": hard[fit][v], "known": mass[fit][v] > 0.,
            "weak": weak[fit][v], "group": np.broadcast_to(groups[fit, None], v.shape)[v],
            "time": clocks[fit][v] / 50., "task": np.broadcast_to(tasks[fit, None], v.shape)[v]}


def summary(scores):
    high = np.partition(scores, -8, axis=1)[:, -8:]
    return np.stack((high.max(1), high.mean(1), high.min(1)), axis=-1)


def query_features(x, step, task, ref, group):
    output = []
    for tag in np.unique(task):
        selected = np.flatnonzero(task == tag)
        ids = ref["task"] == tag
        hidden = ref["value"][ids]
        hard, known = ref["hard"][ids], ref["known"][ids]
        weak = ref["weak"][ids]
        for part in np.array_split(selected, (len(selected) + 119) // 120):
            delta = np.abs(step[part, None] / 50. - ref["time"][ids])
            allowed = group[part, None] != ref["group"][ids]
            score = x[part] @ hidden.T
            same = score - .039 * delta
            flex = score - .014 * delta
            columns = [step[part, None].astype(np.float32) / 1000., np.tile(np.eye(6, dtype=np.float32)[tag], (len(part), 1))]
            for value in (same, flex):
                for k in (0, 1, 2, 3, 4):
                    positive = np.where(allowed & (hard[:, k] > .5), value, -2.)
                    negative = np.where(allowed & known[:, k] & (hard[:, k] < .5), value, -2.)
                    normal = np.where(allowed & weak, value, -2.)
                    p, n, clean = summary(positive), summary(negative), summary(normal)
                    columns.extend((p, n, clean, p - n, p - clean))
                nearest = np.argmax(np.where(allowed, value, -2.), axis=1)
                columns.append((step[part] / 50. - ref["time"][ids][nearest])[:, None])
            output.append((part, np.concatenate(columns, axis=1).astype(np.float32)))
    features = np.empty((len(x), output[0][1].shape[1]), dtype=np.float32)
    for selected, rows in output:
        features[selected] = rows
    return features


def calculate(data, x, ids, ref, valid, groups, clocks, tasks):
    mask = valid[ids]
    case = query_features(x[ids][mask], clocks[ids][mask], np.broadcast_to(tasks[ids, None], mask.shape)[mask],
                          ref, np.broadcast_to(groups[ids, None], mask.shape)[mask])
    out = np.zeros((len(ids), data.T, case.shape[-1]), dtype=np.float32)
    out[mask] = case
    return out


def fit_models(x, y, mass, weak, cfg):
    models = []
    for k in range(len(HEADS)):
        w = mass[..., k] + cfg[2] * weak
        use = w > 0.
        target = y[..., k][use]
        weights = w[use]
        weights = weights * np.where(target > .5, min(20., weights[target == 0].sum() / weights[target == 1].sum()), 1.)
        if cfg[1] == "boost":
            model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15, min_samples_leaf=38, l2_regularization=3.,
                                                   learning_rate=.065, early_stopping=False, random_state=8821)
        else:
            model = LogisticRegression(C=.55, max_iter=180)
        models.append(model.fit(x[use], target, sample_weight=weights))
    return models


def infer(models, x):
    flat = x.reshape(-1, x.shape[-1])
    return np.stack([m.decision_function(flat) for m in models], axis=-1).reshape(*x.shape[:2], len(HEADS)).astype(np.float32)


def main(args):
    data = open_data(args)
    hard, mass, _, weak, _ = (v.numpy() for v in targets(data))
    clocks = np.zeros((data.n_recent, data.T), dtype=np.float32)
    for i, row in enumerate(data.rows[:data.n_recent]):
        clocks[i, :len(row["clocks"])] = row["clocks"]
    valid = np.arange(data.T)[None, :] < data.lengths[:data.n_recent, None]
    tasks = data.task[:data.n_recent].numpy()
    keys = [(r["task"], r["selector"], r["layout"]) for r in data.rows[:data.n_recent]]
    vocab = {key: i for i, key in enumerate(sorted(set(keys)))}
    groups = np.array([vocab[key] for key in keys], dtype=np.int32)
    config = [("memory_visual", "boost", .23), ("memory_visual", "linear", .35),
              ("memory_early", "boost", .23), ("memory_expert", "boost", .28)]
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    oof = {}

    def inputs(bank, fit, partition):
        raw, specs = data.input(bank, fit, partition)
        vector = representation(raw.numpy())
        refs = reference(vector, fit, valid, hard, mass, weak, groups, clocks, tasks)
        mixed = calculate(data, vector, fit, refs, valid, groups, clocks, tasks)
        return vector, mixed, refs, specs

    for fold in range(3):
        fit_ids, dev_ids = data.folds(fold)
        for bank in dict.fromkeys(row[0] for row in config):
            vector, x, refs, _ = inputs(bank, fit_ids, f"f{fold}")
            y = calculate(data, vector, dev_ids, refs, valid, groups, clocks, tasks)
            for cfg in [r for r in config if r[0] == bank]:
                name = f"{cfg[0]}-{cfg[1]}"
                models = fit_models(x, hard[fit_ids], mass[fit_ids], weak[fit_ids], cfg)
                scores = infer(models, y)
                report = score_summary(Windows(data.subset(dev_ids), data.T), scores)
                oof.setdefault(name, []).append(scores)
                results.setdefault(name, {})[str(fold)] = report
                print(name, fold, report, flush=True)
        write_json(args.out / "search.json", results)

    names = []
    fit_ids, cal = data.members["fit"], data.members["calibration"]
    dev = np.concatenate([data.folds(fold)[1] for fold in range(3)])
    for bank in dict.fromkeys(row[0] for row in config):
        vector, x, refs, specs = inputs(bank, fit_ids, "full")
        y = calculate(data, vector, cal, refs, valid, groups, clocks, tasks)
        for cfg in [r for r in config if r[0] == bank]:
            name = f"{cfg[0]}-{cfg[1]}"
            models = fit_models(x, hard[fit_ids], mass[fit_ids], weak[fit_ids], cfg)
            names.append(name)
            save_scores(args.out / f"oof-{name}.gz", data.subset(dev), np.concatenate(oof[name]))
            save_scores(args.out / f"cal-{name}.gz", data.subset(cal), infer(models, y))
            torch.save({"kind": "reference", "heads": HEADS, "models": models, "features": specs, "reference": refs},
                       args.out / f"{name}.pt")
    write_json(args.out / "frozen-models.json", {"materialized": names})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "layers", "tokens", "assignment", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    main(args)

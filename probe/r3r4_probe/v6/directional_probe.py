"""Compare a shallow probe on matched latent discrimination directions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from train_probe import (HEADS, TASKS, Trial, Windows, attach_chunks, attach_flows, FLOW, MODAL,
                         judge, old_interval, open_base, save_scores, targets, write_json)


def vectorize(raw, phase, task, first, last):
    d = np.concatenate((raw, raw - last, raw - first), axis=-1)
    clock = np.asarray(phase[..., 0], dtype=np.float32)
    q = np.rint(clock * 24).astype(int).clip(0, 22)
    task = np.broadcast_to(task, q.shape)
    return d, q, task


def normalizers(vector, query, task, clean, weak):
    n = len(TASKS)
    cols = vector.shape[-1]
    med = np.zeros((n, 23, cols), np.float32)
    size = np.ones_like(med)
    relax = clean.astype(np.float32) + .31 * weak
    for tag in range(n):
        rows = task[:, 0] == tag
        view = vector[rows]
        weight = relax[rows]
        base = (view * weight[..., None]).sum((0, 1)) / max(1., weight.sum())
        for q in range(23):
            w = weight * np.clip(1. - np.abs(query[rows] - q) / 2.45, 0., 1.)
            den = w.sum()
            center = (8 * base + (view * w[..., None]).sum((0, 1))) / (8 + den)
            spread = ((view - center) ** 2 * w[..., None]).sum((0, 1))
            med[tag, q] = center
            size[tag, q] = np.sqrt((spread + 11) / (den + 11)).clip(.3, 4.)
    return med, size


def directions(residual, target, weight, clean, near_positive):
    cols = residual.shape[-1]
    vectors = []
    strength = np.r_[1., 1.4, 1.15, .72, .68]
    for j in range(len(HEADS)):
        pos = target[..., j] > .99
        maximum = weight[..., j] * pos
        evidence = (residual * maximum[..., None]).sum((0, 1)) / max(1., maximum.sum())
        ordinary = residual[clean].mean(0)
        direction = evidence - .55 * ordinary
        vectors.append(strength[j] * direction / max(.01, np.linalg.norm(direction)))
        # A separate direction from difficult negatives adjacent to the label window.
        use = clean & near_positive
        hard = residual[use].mean(0) if use.any() else ordinary
        direction = evidence - hard
        vectors.append(direction / max(.01, np.linalg.norm(direction)))
    generator = np.random.default_rng(23881)
    noise = generator.choice([-1., 1.], size=(cols, 24)).astype(np.float32) / np.float32(cols ** .5)
    return np.c_[np.asarray(vectors, dtype=np.float32).T, noise]


def view_features(source, query, task, parameters):
    med, scale, global_, by_task = parameters
    raw = (source - med[task, query]) / scale[task, query]
    x = np.clip(raw, -7., 7.)
    shared = x @ global_
    local = np.empty((*x.shape[:-1], by_task.shape[-1]), dtype=np.float32)
    for tag in np.unique(task):
        mask = task == tag
        local[mask] = x[mask] @ by_task[tag]
    buckets = np.array_split(x, 6, axis=-1)
    strength = np.stack([np.sqrt(np.mean(v*v, axis=-1)) for v in buckets], axis=-1)
    step = (query / 20.).astype(np.float32)[..., None]
    return np.concatenate((shared, local, strength, step, np.eye(len(TASKS), dtype=np.float32)[task]), axis=-1)


def project_rows(x, data, ids):
    raw = x[ids].numpy()
    phase = data.phase[ids].numpy()
    task = data.task[ids].numpy()[:, None]
    last = np.concatenate((raw[:, :1], raw[:, :-1]), axis=1)
    return vectorize(raw, phase, task, raw[:, :1], last)


def learn(x, data, ids, labels, config):
    source, query, task = project_rows(x, data, ids)
    target, weight, close, weak, _ = (t[ids].numpy() for t in labels)
    clean = Windows(data.subset(ids), data.T).clean
    center, scale = normalizers(source, query, task, clean, weak)
    difference = np.clip((source - center[task, query]) / scale[task, query], -7., 7.)
    global_ = directions(difference, target, weight, clean, close)
    local = []
    for tag in range(len(TASKS)):
        idx = task[:, 0] == tag
        direction = directions(difference[idx], target[idx], weight[idx], clean[idx], close[idx])
        local.append(.68 * direction[:, :10] + .32 * global_[:, :10])
    params = center, scale, global_, np.stack(local)
    value = view_features(source, query, task, params)
    models = []
    for k in range(len(HEADS)):
        mass = weight[..., k] + config[3] * weak
        allowed = mass > 0.
        y = target[..., k][allowed]
        w = mass[allowed].copy()
        w *= np.where(y > .99, min(24., w[y == 0].sum() / max(1., w[y > .99].sum())), 1.)
        w[clean[allowed]] *= 1.30
        if config[2] == "tree":
            model = HistGradientBoostingClassifier(max_iter=86, max_leaf_nodes=13, min_samples_leaf=28,
                                                   learning_rate=.065, l2_regularization=5., early_stopping=False,
                                                   random_state=7481)
        else:
            model = LogisticRegression(C=.29, max_iter=170)
        models.append(model.fit(value[allowed], y, sample_weight=w))
    return params, models


def model_logits(models, values):
    flat = values.reshape(-1, values.shape[-1])
    return np.stack([m.decision_function(flat) for m in models], axis=-1).reshape(*values.shape[:-1], len(HEADS)).astype(np.float32)


def predict(x, data, ids, parameters, models):
    source, query, task = project_rows(x, data, ids)
    return model_logits(models, view_features(source, query, task, parameters))


def run(args):
    data = open_base(args)
    attach_chunks(data, args.cache)
    attach_flows(data, set(FLOW) | set(MODAL))
    packet = targets(data)
    candidates = [("v6-dir-core-linear", "core", "linear", .17), ("v6-dir-core-tree", "core", "tree", .21),
                  ("v6-dir-early-tree", "early", "tree", .23), ("v6-dir-flow-tree", "flow_early", "tree", .22),
                  ("v6-dir-middle-tree", "middle", "tree", .22)]
    args.out.mkdir(parents=True, exist_ok=False)
    reports = {}
    partitions = [data.folds(k) for k in range(3)]
    tests = []
    for tr, ids in partitions:
        m = Windows(data.subset(ids), data.T)
        s, threshold = old_interval(args.v3, "oof", m)
        tests.append((m, s > threshold))
    dev_rows = data.subset(np.concatenate([dev for _, dev in partitions]))
    for config in candidates:
        name = config[0]
        trial = Trial(name, config[1])
        scores = []
        reports[name] = {}
        for k, (tr, ids) in enumerate(partitions):
            x, _ = data.input(trial.bank, tr, f"fold{k}")
            params, models = learn(x, data, tr, packet, config)
            p = predict(x, data, ids, params, models)
            scores.append(p)
            best = judge(tests[k][0], p, tests[k][1])
            reports[name][str(k)] = {"best": best}
            print(name, k, best["objective"], best["rates"], flush=True)
        fit, cal = data.members["fit"], data.members["calibration"]
        x, specs = data.input(trial.bank, fit, "full")
        params, models = learn(x, data, fit, packet, config)
        out = predict(x, data, cal, params, models)
        save_scores(args.out / f"oof-{name}.gz", dev_rows, np.concatenate(scores))
        save_scores(args.out / f"cal-{name}.gz", data.subset(cal), out)
        torch.save({"schema": "rd-probe-v6-directions", "heads": HEADS, "features": specs, "parameters": params, "models": models}, args.out / f"{name}.pt")
        write_json(args.out / "search.json", reports)
    write_json(args.out / "frozen-models.json", {"materialized": [c[0] for c in candidates]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "layers", "assignment", "v3", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--tokens", type=Path)
    torch.set_num_threads(2)
    run(parser.parse_args())

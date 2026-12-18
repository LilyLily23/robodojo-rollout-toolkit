"""Train causal risk and state readouts on separately labelled policy queries."""

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

HORIZON = 50
HIDDEN_DIM = 1024
SLOTS = np.arange(HORIZON)


def activity(chunk):
    delta = np.diff(chunk, prepend=chunk[:1], axis=0)
    return np.column_stack((np.linalg.norm(delta[:, :6], axis=1), np.linalg.norm(delta[:, 6:12], axis=1),
                            np.abs(delta[:, 12:14])))


def action_features(chunk, previous):
    motion = activity(chunk)
    boundary = np.zeros(14) if previous is None else chunk[0] - previous[-1]
    return np.r_[chunk[0, 12:], chunk[-1, 12:], chunk[-1, :12] - chunk[0, :12],
                 motion.reshape(5, 10, 4).sum(axis=1).ravel(), motion.max(axis=0), boundary]


def feature_row(mode, hidden, chunk, previous_hidden, previous_chunk):
    if mode == "hidden":
        return hidden
    if mode == "action":
        return action_features(chunk, previous_chunk)
    difference = np.zeros_like(hidden) if previous_hidden is None else hidden - previous_hidden
    if mode == "transition":
        return np.r_[hidden, difference]
    if mode != "fused":
        raise ValueError(f"Unknown features {mode}")
    return np.r_[hidden, difference, action_features(chunk, previous_chunk)]


def training_features(episode, mode):
    return np.stack([feature_row(mode, h, act, episode.hidden[i - 1] if i else None,
                                 episode.chunks[i - 1] if i else None)
                     for i, (h, act) in enumerate(zip(episode.hidden, episode.chunks, strict=True))])


def label_queries(episode, target, channel, supervision):
    q = episode.query
    y = np.full(len(q), -1, dtype=np.int8)
    event = target.event(channel)
    if channel == "terminal":
        if event.kind in ("negative", "positive"):
            y[q >= episode.steps - HORIZON] = int(event.kind == "positive")
        return y
    if event.kind == "negative":
        y[:] = 0
    if event.kind != "positive":
        return y
    if channel == "confirm":
        lo, hi = event.anchor
        y[q < lo] = 0
        y[(q >= hi) & (q < hi + 2 * HORIZON)] = 1
        return y
    window = event.window
    if target.loss is not None:
        damage_lo, damage_hi = target.loss
        y[q >= damage_hi] = 0
        if supervision == "chunk":
            y[q + episode.executed < damage_lo - HORIZON] = 0
            y[(q < damage_lo) & (damage_hi <= q + episode.executed)] = 1
            return y
    if window is not None:
        left, right = window
        y[q + episode.executed < left] = 0
        if supervision in ("chunk", "overlap"):
            y[(q <= right) & (left <= q + episode.executed - 1)] = 1
        else:
            y[(left <= q) & (q <= right)] = 1
    return y


def equal_group_weights(rows):
    groups = Counter((row[0].layout_key, row[1].source) for row in rows)
    source_layouts = Counter(tag for _, tag in groups)
    weight = np.array([(1.0 if target.source == "visual" else .35) / source_layouts[target.source]
                       / groups[episode.layout_key, target.source] for episode, target, _ in rows])
    return weight / weight.sum()


def training_rows(episodes, targets, designs, channel, supervision, hard_negatives):
    episodes = [ep for ep in episodes if designs.get(ep.id) is not None]
    masks = {ep.id: label_queries(ep, targets[ep.id], channel, supervision) for ep in episodes}
    all_x, all_y, all_w = [], [], []
    stats = {}
    for label in (0, 1):
        rows = [(ep, targets[ep.id], masks[ep.id] == label) for ep in episodes if label in masks[ep.id]]
        if not rows:
            raise InsufficientData(f"{channel}/{supervision} has zero label-{label} queries")
        hard_count = 0
        for (ep, target, ix), weight in zip(rows, equal_group_weights(rows), strict=True):
            qs = ep.query[ix]
            importance = np.ones(len(qs))
            if hard_negatives and label == 0:
                nearby = np.zeros(len(qs), dtype=bool)
                for start, end in target.hard_windows:
                    nearby |= (qs <= end) & (start <= qs + ep.executed[ix])
                importance[nearby] = 4.
                hard_count += int(nearby.sum())
            all_x.append(designs[ep.id][ix])
            all_y.extend([label] * len(qs))
            all_w.extend((.5 * weight * importance / importance.sum()).tolist())
        stats[str(label)] = {"episodes": len(rows), "layouts": len({ep.layout_key for ep, _, _ in rows}),
                             "queries": sum(int(ix.sum()) for _, _, ix in rows), "boosted_queries": hard_count,
                             "by_source": dict(Counter(target.source for _, target, _ in rows))}
    return np.concatenate(all_x).astype(np.float64), np.array(all_y), np.array(all_w), masks, stats


class InsufficientData(ValueError):
    pass


def fit_binary(episodes, targets, designs, channel, *, features, supervision, contrast=False,
               hard_negatives=False, negative_peak=False, l2=.04):
    x, y, weight, masks, stats = training_rows(episodes, targets, designs, channel, supervision, hard_negatives)
    center = np.average(x, axis=0, weights=weight)
    scale = np.maximum(np.sqrt(np.average(np.square(x - center), axis=0, weights=weight)), 1e-6)
    if features in ("transition", "fused"):
        scale[HIDDEN_DIM:2 * HIDDEN_DIM] *= 1.4
    if features == "fused":
        scale[2 * HIDDEN_DIM:] *= np.sqrt((len(scale) - 2 * HIDDEN_DIM) / HIDDEN_DIM)
    z = np.clip((x - center) / scale, -8., 8.)
    differences, pairs = [], []
    if contrast:
        for ep in episodes:
            target = targets[ep.id]
            if ep.id not in masks or target.event("confirm").anchor is None:
                continue
            mask = masks[ep.id]
            before = np.flatnonzero((mask == 0) & (ep.query < target.event("confirm").anchor[0]))[-2:]
            after = np.flatnonzero(mask == 1)[:2]
            if not len(before) or not len(after):
                continue
            points = np.clip((designs[ep.id] - center) / scale, -8., 8.)
            differences.append(points[after].mean(axis=0) - points[before].mean(axis=0))
            pairs.append((ep, target, None))
    contrast_x = np.array(differences) if differences else np.empty((0, z.shape[1]))
    contrast_weight = equal_group_weights(pairs) * .35 if pairs else np.empty(0)
    negative_lengths = np.array([int((mask == 0).sum()) for mask in masks.values() if 0 in mask])
    negative_ends = np.cumsum(negative_lengths)
    negative_starts = np.r_[0, negative_ends[:-1]]
    negatives = slice(0, negative_ends[-1])
    if negative_peak:
        peak_weights = .5 * np.add.reduceat(weight[negatives], negative_starts)
        weight[negatives] *= .5
    temperature = 4.

    def objective(theta):
        coef, bias = theta[:-1], theta[-1]
        logit = z @ coef + bias
        error = weight * (expit(logit) - y)
        value = weight @ (np.logaddexp(0, logit) - y * logit) + .5 * l2 * (coef @ coef)
        if negative_peak:
            # Replace half of the negative point loss with a smooth per-trajectory maximum.
            logits = temperature * logit[negatives]
            maxima = np.maximum.reduceat(logits, negative_starts)
            exponent = np.exp(logits - np.repeat(maxima, negative_lengths))
            mass = np.add.reduceat(exponent, negative_starts)
            bag = (maxima + np.log(mass / negative_lengths)) / temperature
            value += peak_weights @ np.logaddexp(0, bag)
            error[negatives] += np.repeat(peak_weights * expit(bag) / mass, negative_lengths) * exponent
        gradient = z.T @ error + l2 * coef
        if len(contrast_x):
            delta = contrast_x @ coef
            value += contrast_weight @ np.logaddexp(0, -delta)
            gradient -= contrast_x.T @ (contrast_weight * expit(-delta))
        return float(value), np.r_[gradient, error.sum()]

    solved = minimize(objective, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B",
                      options={"maxiter": 600, "ftol": 1e-11})
    if not solved.success or not np.isfinite(solved.x).all():
        raise RuntimeError(f"{channel}/{features} optimization failed: {solved.message}")
    return {"family": "logit", "features": features, "supervision": supervision,
            "center": center.tolist(), "scale": scale.tolist(), "coef": solved.x[:-1].tolist(),
            "intercept": float(solved.x[-1]), "l2": l2, "stats": stats, "hard_negatives": hard_negatives,
            "negative_peak_temperature": temperature if negative_peak else None,
            "contrast_pairs": len(pairs), "contrast_layouts": len({ep.layout_key for ep, _, _ in pairs})}


def fit_success_pca(episodes, targets):
    anchors = [ep for ep in episodes if ep.hidden is not None and targets[ep.id].success
               and targets[ep.id].event("confirm").kind == "negative"]
    if not anchors:
        raise InsufficientData("No known successful PCA references")
    x = np.concatenate([ep.hidden for ep in anchors]).astype(np.float64)
    center = x.mean(axis=0)
    z = x - center
    _, basis = np.linalg.eigh(z.T @ z / len(z))
    rank = min(8, len(z) - 1)
    return {"family": "pca", "features": "hidden", "center": center.tolist(), "basis": basis[:, -rank:].T.tolist(),
            "rank": rank, "reference_episodes": len(anchors), "reference_queries": len(z)}


def scorer(model):
    center = np.asarray(model["center"])
    if model["family"] == "pca":
        basis = np.asarray(model["basis"])

        def residual(h, chunk, previous_hidden, previous_chunk):
            z = h - center
            return float(np.linalg.norm(z - (basis @ z) @ basis))

        return residual
    scale, coef = np.asarray(model["scale"]), np.asarray(model["coef"])
    intercept = model["intercept"]
    mode = model["features"]

    def logistic(h, chunk, previous_hidden, previous_chunk):
        x = feature_row(mode, h, chunk, previous_hidden, previous_chunk)
        z = np.clip((x - center) / scale, -8., 8.)
        return float(expit(z @ coef + intercept))

    return logistic


def slot_features(chunk):
    motion = activity(chunk)
    normalized = motion / np.maximum(motion.max(axis=0), 1e-8)
    smoothed = np.column_stack([np.convolve(column, np.ones(7) / 7, mode="same") for column in normalized.T])
    cumulative = np.cumsum(motion, axis=0) / np.maximum(motion.sum(axis=0), 1e-8)
    rel = SLOTS / (HORIZON - 1)
    return np.column_stack((rel, rel**2, smoothed, cumulative, rel[:, None] * smoothed))


def fit_dispatch(episodes, targets):
    examples, data, windows, valid = [], [], [], []
    for ep in episodes:
        target = targets[ep.id]
        event = target.event("warn")
        if ep.hidden is None or event.window is None:
            continue
        left, right = event.window
        if right - left >= 1:
            # Reserve one control tick so a following command can still land in the window.
            right -= 1
        for q, length, chunk in zip(ep.query, ep.executed, ep.chunks, strict=True):
            if target.loss is not None and q >= target.loss[0]:
                continue
            live = SLOTS < length
            wanted = live & (left <= q + SLOTS) & (q + SLOTS <= right)
            if wanted.any():
                examples.append((ep, target, None))
                data.append(slot_features(chunk))
                windows.append(wanted)
                valid.append(live)
    if not examples:
        return {}
    counts = Counter(ep.id for ep, _, _ in examples)
    unique = list({ep.id: (ep, target, None) for ep, target, _ in examples}.values())
    by_id = {ep.id: weight for (ep, _, _), weight in zip(unique, equal_group_weights(unique), strict=True)}
    weights = np.array([by_id[ep.id] / counts[ep.id] for ep, _, _ in examples])
    x, allowed, window = np.array(data), np.array(valid), np.array(windows)
    center = np.array([SLOTS[included].mean() for included in window])
    fixed = int(np.rint(weights @ center))
    l2 = .05

    def objective(coef):
        logit = x @ coef
        all_slots = np.where(allowed, logit, -np.inf)
        true_slots = np.where(window, logit, -np.inf)
        normal = logsumexp(all_slots, axis=1)
        correct = logsumexp(true_slots, axis=1)
        differences = np.exp(all_slots - normal[:, None]) - np.exp(true_slots - correct[:, None])
        gradient = np.einsum("nt,ntk,n->k", differences, x, weights) + l2 * coef
        return float(weights @ (normal - correct) + .5 * l2 * (coef @ coef)), gradient

    solved = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B")
    if not solved.success or not np.isfinite(solved.x).all():
        raise RuntimeError(f"Dispatch optimization failed: {solved.message}")
    stats = {"episodes": len(unique), "visual_episodes": sum(t.source == "visual" for _, t, _ in unique),
             "segments": len(examples), "layouts": len({ep.layout_key for ep, _, _ in unique})}
    return {"fixed": {"method": "fixed", "offset": fixed, "fit": stats},
            "slot": {"method": "slot", "coef": solved.x.tolist(), "fit": stats}}


def dispatch(model, chunk):
    if model is None:
        return 0
    if model["method"] == "fixed":
        return model["offset"]
    logit = slot_features(chunk) @ np.asarray(model["coef"])
    return int(np.argmax(np.convolve(np.exp(logit - logit.max()), np.ones(5), mode="same")))

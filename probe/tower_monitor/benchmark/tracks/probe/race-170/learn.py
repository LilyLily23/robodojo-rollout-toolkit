"""Causal readouts and within-chunk dispatch models for the probe race."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import median

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from data import HORIZON, VISUAL, hard_kind, require
from capture_data import HIDDEN_DIM, loss_interval
from models import build_readout, fit_logreg, fit_phase_pca, positive_queries

SLOTS = np.arange(HORIZON)
SEED = 170


@dataclass(frozen=True)
class Spec:
    family: str
    features: str = "hidden"
    supervision: str = "next-chunk"
    design: str = "layout"


SPECS = {
    "existing-logreg": Spec("existing"),
    "visual-logreg": Spec("existing", design="visual"),
    "strict-window-logreg": Spec("existing", supervision="window"),
    "bridge-pca": Spec("pca"),
    "phase-pca": Spec("phase-pca"),
    "layout-logreg": Spec("logit"),
    "hard-logreg": Spec("logit", design="hard"),
    "hard-window-logreg": Spec("logit", supervision="chunk-window", design="hard"),
    "hard-action-logreg": Spec("logit", features="action", design="hard"),
    "hard-joint-logreg": Spec("logit", features="joint", design="hard"),
    "tug-pre": Spec("lstm", supervision="onset_pre", design="step"),
    "tug-onset": Spec("lstm", supervision="onset", design="step"),
    "tug-next": Spec("lstm", design="step"),
}


def activity(chunk):
    delta = np.diff(chunk, axis=0, prepend=chunk[:1])
    return np.column_stack((np.linalg.norm(delta[:, :6], axis=1), np.linalg.norm(delta[:, 6:12], axis=1),
                            np.abs(delta[:, 12:14])))


def action_descriptor(chunk, previous=None):
    motion = activity(chunk)
    # The boundary is adjacent commands, not a comparison of overlapping predictions.
    gap = np.zeros(14) if previous is None else chunk[0] - previous[-1]
    return np.r_[chunk[0, 12:], chunk[-1, 12:], chunk[-1, :12] - chunk[0, :12],
                 motion.reshape(5, HORIZON // 5, 4).sum(axis=1).ravel(), np.abs(gap)]


def descriptor(hidden, chunk, previous_hidden, previous_chunk, mode):
    if mode == "hidden":
        return hidden
    action = action_descriptor(chunk, previous_chunk)
    if mode == "action":
        return action
    delta = np.zeros_like(hidden) if previous_hidden is None else hidden - previous_hidden
    return np.r_[hidden, delta, action]


def episode_features(cap, signals, mode):
    chunks = signals.chunks
    return np.stack([descriptor(hidden, chunk, cap.hidden[i - 1] if i else None, chunks[i - 1] if i else None, mode)
                     for i, (hidden, chunk) in enumerate(zip(cap.hidden, chunks, strict=True))])


def onset_step(ref):
    bounds = ref.get("first_disturbance_bounds")
    return bounds[0] if bounds is not None else ref["loss_step"]


def episode_targets(cap, ref, spec):
    q = cap.query_step
    y = np.full(len(q), -1, dtype=int)
    if ref["target"] == "negative":
        y[:] = 0
    if ref["target"] != "positive":
        return y
    supervision = spec.supervision
    if supervision in ("onset_pre", "onset", "onset_post", "onset_traj"):
        onset = onset_step(ref)
        if supervision == "onset_pre":
            y[q <= onset] = 1
        elif supervision == "onset_traj":
            y[:] = 1
        else:
            # 2.4 s at the tower control rate of 25 Hz.
            y[q < onset - 60] = 0
            y[q >= onset - 60] = 1
            if supervision == "onset":
                y[q > onset] = -1
        return y
    if spec.design == "hard":
        # Keep the last full chunk before the risk buffer out of the negative set.
        loss, _ = loss_interval(ref)
        safe_until = min(loss - HORIZON, ref.get("risk_confirmed_by_step", loss))
        y[q + cap.executed_count <= safe_until] = 0
    if supervision == "chunk-window":
        win = ref["window"]
        covers = (q <= win[1]) & (q + cap.executed_count - 1 >= win[0]) if win else np.zeros(len(q), dtype=bool)
        y[covers | positive_queries(cap, ref, "next-chunk")] = 1
    else:
        y[positive_queries(cap, ref, supervision)] = 1
    return y


def standardize(x, weights=None):
    center = np.average(x, axis=0, weights=weights)
    spread = np.sqrt(np.average((x - center)**2, axis=0, weights=weights))
    return center, np.maximum(spread, 1e-6)


def hard_matches(captures, signals, masks):
    action, episode, layout, pools = [], [], [], []
    for i, (cap, y) in enumerate(zip(captures, masks, strict=True)):
        keep = y >= 0
        action.append(episode_features(cap, signals[cap.id], "action")[keep])
        episode.extend([i] * int(keep.sum()))
        layout.extend([cap.selector * 100 + cap.layout] * int(keep.sum()))
        pools.extend(y[keep])
    action = np.concatenate(action)
    episode, layout, pools = map(np.asarray, (episode, layout, pools))
    center, scale = standardize(action)
    z = np.clip((action - center) / scale, -5.0, 5.0)
    neg = np.flatnonzero(pools == 0)
    pos = np.flatnonzero(pools == 1)
    require(len(neg) and len(pos), "Need both classes for action-matched mining")
    n_sq = np.square(z[neg]).sum(axis=1)
    bumps = np.zeros(len(z))
    same_layout = 0
    for p in pos:
        distance = n_sq + np.square(z[p]).sum() - 2 * (z[neg] @ z[p])
        distance[episode[neg] == episode[p]] = np.inf
        sibling = (layout[neg] == layout[p]) & np.isfinite(distance)
        if sibling.any():
            bumps[neg[int(np.argmin(np.where(sibling, distance, np.inf)))]] += 1
            same_layout += 1
        # Select one cross-layout and one same-layout match when both exist.
        other = (layout[neg] != layout[p]) & np.isfinite(distance)
        if other.any():
            bumps[neg[int(np.argmin(np.where(other, distance, np.inf)))]] += 1
    match = np.split(bumps, np.cumsum([int((y >= 0).sum()) for y in masks[:-1]]))
    return match, {"positive_queries": len(pos), "same_layout_matches": same_layout,
                   "distinct_matched_negative_queries": int((bumps > 0).sum())}


def weights_for(captures, refs, masks, signals, design):
    if design == "step":
        counts = {label: sum(int((y == label).sum()) for y in masks) for label in (0, 1)}
        require(all(counts.values()), "Need both supervised classes")
        return [np.where(y == 0, .5 / counts[0], np.where(y == 1, .5 / counts[1], 0.)) for y in masks], {}
    members = defaultdict(Counter)
    for cap, mask in zip(captures, masks, strict=True):
        for label in (0, 1):
            if label in mask:
                members[(refs[cap.id]["label_source"], label)][cap.layout_key] += 1
    matches, fit = hard_matches(captures, signals, masks) if design == "hard" else ([None] * len(captures), {})
    weights = []
    for cap, y, mined in zip(captures, masks, matches, strict=True):
        ref = refs[cap.id]
        source = ref["label_source"]
        w = np.zeros(len(y))
        priority = np.ones(len(y))
        if mined is not None:
            priority[y >= 0] += np.minimum(mined, 3)
        for step in ref.get("transient_proxy_excursion_steps", []) if design == "hard" else []:
            priority[(cap.query_step < step) & (step <= cap.query_step + cap.executed_count)] *= 3
        for label in (0, 1):
            present = y == label
            if not present.any():
                continue
            groups = members[(source, label)]
            both_sources = sum(key[1] == label for key in members) == 2
            mass = .55 if source == VISUAL else .45
            episode_mass = mass / len(groups) / groups[cap.layout_key] if both_sources else 1 / len(groups) / groups[cap.layout_key]
            if design == "hard" and label == 0:
                if ref["target"] == "positive":
                    episode_mass *= .3
                if hard_kind(ref) in ("near_miss", "recovered_disturbance", "transient_geometry_proxy"):
                    episode_mass *= 2
                if source != VISUAL and not ref.get("committed_support", True):
                    episode_mass *= .5
            w[present] = episode_mass * priority[present] / priority[present].sum()
        weights.append(w)
    for label in (0, 1):
        total = sum(w[y == label].sum() for w, y in zip(weights, masks, strict=True))
        require(total > 0, "Need both supervised classes")
        for w, y in zip(weights, masks, strict=True):
            w[y == label] *= .5 / total
    return weights, fit


def supervised(captures, refs, signals, spec):
    masks = [episode_targets(cap, refs[cap.id], spec) for cap in captures]
    weights, fit = weights_for(captures, refs, masks, signals, spec.design)
    strata = defaultdict(lambda: {"episodes": 0, "queries": 0, "weight": 0.0})
    for cap, y, w in zip(captures, masks, weights, strict=True):
        ref = refs[cap.id]
        for label in (0, 1):
            selected = y == label
            if selected.any():
                kind = hard_kind(ref) if ref["target"] == "negative" else ref["target"]
                cell = strata[f"{ref['label_source']}/{label}/{kind}"]
                cell["episodes"] += 1
                cell["queries"] += int(selected.sum())
                cell["weight"] += float(w[selected].sum())
    return masks, weights, {**fit, "groups": dict(strata)}


def fit_logit(captures, refs, signals, spec):
    masks, weights, statistics = supervised(captures, refs, signals, spec)
    x = np.concatenate([episode_features(cap, signals[cap.id], spec.features)[y >= 0]
                        for cap, y in zip(captures, masks, strict=True)])
    w = np.concatenate([part[y >= 0] for part, y in zip(weights, masks, strict=True)])
    y = np.concatenate([part[part >= 0] for part in masks])
    center, scale = standardize(x, w)
    # Keep the motion block and latent differences visible in the penalized fit.
    if spec.features == "joint":
        scale[HIDDEN_DIM:2 * HIDDEN_DIM] *= 2
        scale[2 * HIDDEN_DIM:] *= np.sqrt((len(scale) - 2 * HIDDEN_DIM) / HIDDEN_DIM)
    z = (x - center) / scale
    l2 = .08 if spec.features == "joint" else .02

    def objective(theta):
        logits = z @ theta[:-1] + theta[-1]
        error = w * (expit(logits) - y)
        gradient = np.r_[z.T @ error + l2 * theta[:-1], error.sum()]
        value = w @ (np.logaddexp(0, logits) - y * logits) + .5 * l2 * (theta[:-1] @ theta[:-1])
        return float(value), gradient

    solved = minimize(objective, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B",
                      options={"maxiter": 600, "ftol": 1e-11, "gtol": 1e-7})
    require(solved.success and np.isfinite(solved.x).all(), f"Logit did not converge: {solved.message}")
    return {"family": "logit", "features": spec.features, "center": center, "scale": scale,
            "coef": solved.x[:-1], "intercept": float(solved.x[-1]), "fit": statistics | {"l2": l2}}


def fit_pca(captures, refs, phases, family):
    good = [cap for cap in captures if refs[cap.id]["target"] == "negative" and refs[cap.id]["success"]]
    require(good, "No successful, negative PCA references")
    if family == "phase-pca":
        supported = [cap for cap in good if cap.id in phases]
        by_episode = {cap.id: phases[cap.id] for cap in supported}
        return {"family": "old", "readout": fit_phase_pca(supported, refs, by_episode, "r05-train-prefix", rank=8)}
    x = np.concatenate([cap.hidden for cap in good]).astype(np.float64)
    center = x.mean(axis=0)
    centered = x - center
    _, vectors = np.linalg.eigh(centered.T @ centered / len(x))
    return {"family": "pca", "center": center, "basis": vectors[:, -8:].T,
            "fit": {"rank": 8, "success_episodes": len(good), "queries": len(x),
                    "layouts": len({cap.layout_key for cap in good})}}


def make_lstm():
    import torch
    from torch import nn

    class ScoreProbe(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.LSTM(HIDDEN_DIM, 256, num_layers=1, batch_first=True)
            self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, x, state=None):
            encoded, updated = self.encoder(x, state)
            return self.head(encoded).squeeze(-1), updated

    return torch, ScoreProbe()


def fit_lstm(captures, refs, signals, spec, epochs, threads):
    import torch

    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    _, network = make_lstm()
    eligible = [cap for cap in captures if refs[cap.id]["target"] != "unknown"]
    masks, weights, fit = supervised(eligible, refs, signals, spec)
    x = np.concatenate([cap.hidden[y >= 0] for cap, y in zip(eligible, masks, strict=True)])
    center, scale = (v.astype(np.float32) for v in standardize(x.astype(np.float64)))
    maximum = max(len(cap.query_step) for cap in eligible)
    shape = (len(eligible), maximum)
    x = torch.zeros((*shape, HIDDEN_DIM), dtype=torch.float32)
    y = torch.zeros(shape, dtype=torch.float32)
    w = torch.zeros(shape, dtype=torch.float32)
    for i, (cap, labels, weight) in enumerate(zip(eligible, masks, weights, strict=True)):
        length = len(labels)
        x[i, :length] = torch.from_numpy((cap.hidden - center) / scale)
        y[i, :length] = torch.from_numpy(labels.clip(min=0).astype(np.float32))
        w[i, :length] = torch.from_numpy(weight.astype(np.float32))
    optimizer = torch.optim.Adam(network.parameters(), lr=3e-4)
    batch_size, losses = 32, []
    for _ in range(epochs):
        total = 0.0
        for batch in torch.randperm(len(eligible)).split(batch_size):
            optimizer.zero_grad()
            logits, _ = network(x[batch])
            terms = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[batch], reduction="none")
            value = (terms * w[batch]).sum()
            (value * (len(eligible) / len(batch))).backward()
            optimizer.step()
            total += value.item()
        losses.append(total)
    return {"family": "lstm", "center": center, "scale": scale,
            "state": {name: value.detach().numpy().copy() for name, value in network.state_dict().items()},
            "fit": fit | {"epochs": epochs, "batch_size": batch_size, "threads": threads, "lr": 3e-4,
                          "seed": SEED, "weighted_bce": losses, "torch_version": str(torch.__version__)}}


def fit_method(name, captures, refs, phases, signals, epochs, threads):
    spec = SPECS[name]
    if spec.family == "existing":
        source = [cap for cap in captures if refs[cap.id]["label_source"] == VISUAL] if spec.design == "visual" else captures
        model = {"family": "old", "readout": fit_logreg(source, refs, spec.supervision)}
    elif spec.family in ("pca", "phase-pca"):
        model = fit_pca(captures, refs, phases, spec.family)
    elif spec.family == "lstm":
        model = fit_lstm(captures, refs, signals, spec, epochs, threads)
    else:
        model = fit_logit(captures, refs, signals, spec)
    return model | {"training_variant": spec.__dict__}


def readout_factory(model):
    family = model["family"]
    if family == "old":
        readout = build_readout(model["readout"])
        return lambda: lambda hidden, chunk: readout(hidden)[0]
    center = np.asarray(model["center"])
    if family == "pca":
        basis = np.asarray(model["basis"])

        def residual(hidden, chunk):
            z = hidden - center
            return float(np.linalg.norm(z - (basis @ z) @ basis))

        return lambda: residual
    scale = np.asarray(model["scale"])
    if family == "logit":
        coef, intercept = np.asarray(model["coef"]), model["intercept"]
        mode = model["features"]

        def start():
            prev_hidden, prev_chunk = None, None

            def logistic(hidden, chunk):
                nonlocal prev_hidden, prev_chunk
                x = descriptor(hidden, chunk, prev_hidden, prev_chunk, mode)
                prev_hidden, prev_chunk = hidden, chunk
                return float(expit(((x - center) / scale) @ coef + intercept))

            return logistic

        return start
    require(family == "lstm", f"Invalid readout family {family}")
    torch, network = make_lstm()
    torch.set_num_threads(model["fit"]["threads"])
    network.load_state_dict({key: torch.from_numpy(value) for key, value in model["state"].items()})
    network.eval()

    def start():
        state = None

        def recurrent(hidden, chunk):
            nonlocal state
            with torch.inference_mode():
                x = torch.from_numpy(((hidden - center) / scale).astype(np.float32))[None, None]
                logits, state = network(x, state)
                return logits.sigmoid().item()

        return recurrent

    return start


def slot_features(chunk):
    motion = activity(chunk)
    relative = motion / np.maximum(motion.max(axis=0), 1e-8)
    smooth = np.column_stack([np.convolve(column, np.ones(7) / 7, mode="same") for column in relative.T])
    progress = np.cumsum(motion, axis=0) / np.maximum(motion.sum(axis=0), 1e-8)
    slot = SLOTS / (HORIZON - 1)
    return np.column_stack((slot, slot**2, smooth, progress, smooth * slot[:, None]))


def fit_dispatch(captures, refs, signals):
    from serial_budget import fit_offset

    offsets = []
    design, masks, source, layout = [], [], [], []
    for cap in captures:
        ref = refs[cap.id]
        if ref["target"] != "positive":
            continue
        selected = positive_queries(cap, ref, "next-chunk")
        offsets.extend((ref["loss_step"] - cap.query_step[selected]).tolist())
        if ref["window"] is None:
            continue
        left, right = ref["window"]
        for q, length, chunk in zip(cap.query_step, cap.executed_count, signals[cap.id].chunks, strict=True):
            valid = SLOTS < length
            target = (left <= q + SLOTS) & (q + SLOTS <= right) & valid
            if not target.any():
                continue
            design.append(slot_features(chunk))
            masks.append((valid, target))
            source.append(ref["label_source"])
            layout.append(cap.layout_key)
    require(len(offsets) >= 2, "Need at least two training events for serial dispatch")
    base = int(median(offsets))
    result = {"fixed": {"method": "fixed", "offset": max(0, base - 5), "loss_offset": base},
              "motion": {"method": "motion", **fit_offset(captures, refs, base)}}
    if len(design) < 2:
        return result
    groups = Counter(zip(source, layout, strict=True))
    group_count = Counter(tag for tag, _ in groups)
    w = np.array([(.6 if tag == VISUAL else .4) / group_count[tag] / groups[(tag, key)]
                  for tag, key in zip(source, layout, strict=True)])
    w /= w.sum()
    x = np.array(design)
    valid, target = np.moveaxis(np.array(masks), 1, 0)
    l2 = .05

    def objective(coef):
        logits = x @ coef
        over_valid = np.where(valid, logits, -np.inf)
        over_target = np.where(target, logits, -np.inf)
        total, inside = logsumexp(over_valid, axis=1), logsumexp(over_target, axis=1)
        difference = np.exp(over_valid - total[:, None]) - np.exp(over_target - inside[:, None])
        gradient = np.einsum("nt,ntk,n->k", difference, x, w) + l2 * coef
        return float(w @ (total - inside) + .5 * l2 * (coef @ coef)), gradient

    optimum = minimize(objective, np.zeros(x.shape[-1]), method="L-BFGS-B", jac=True)
    require(optimum.success and np.isfinite(optimum.x).all(), f"Dispatch fit failed: {optimum.message}")
    result["slot"] = {"method": "slot", "coef": optimum.x, "l2": l2, "training_segments": len(x),
                      "visual_segments": source.count(VISUAL), "training_layouts": len(set(layout)),
                      "objective": float(optimum.fun)}
    return result


def dispatch_slot(model, chunk):
    if model["method"] == "fixed":
        return model["offset"], model["loss_offset"]
    if model["method"] == "motion":
        magnitude = activity(chunk)
        mass = magnitude.sum(axis=0)
        times = np.divide((SLOTS + 1) @ magnitude, mass, where=mass > 1e-9,
                          out=np.full(4, (2 + HORIZON) / 2))
        z = (times - model["center"]) / model["scale"]
        expected = int(np.rint(model["base_offset"] + z @ model["coef"]).clip(1, HORIZON))
        return max(0, expected - 5), expected
    require(model["method"] == "slot", "Unknown dispatch model")
    logits = slot_features(chunk) @ np.asarray(model["coef"])
    # Smooth the learned scores by a short symmetric window of already planned actions.
    return int(np.argmax(np.convolve(np.exp(logits - logits.max()), np.ones(5), mode="same"))), None

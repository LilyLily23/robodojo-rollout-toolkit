#!/usr/bin/env python3
"""Train an inexpensive causal telemetry gate for requesting additional policy observations."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from opportunities import (BENCHMARK, HERE, REFERENCES, SEED, TRAIN, WHITE_LIST, action_proposal,
                           allowlist, fixed_grid, open_inputs, partition, read_jsonl, registered_inputs,
                           require, sha256_file, write_json)
from captures import ARCHIVE, archive_rows, checked_file

RESTORATION = BENCHMARK / "race3" / "evidence" / "archive-train-restoration.jsonl"
BUDGETS = (0.25, 0.5, 1.0)
MODEL_SEED = 17003
DURATIONS = (0, 5, 25)


def robot_features(traj, variant):
    """A row is after an issued action. All windows are left-looking and omit absolute time."""
    expected = ("left", "right")
    joints = np.column_stack([traj[f"state_{n}_arm_joint_state"] for n in expected])
    commands = np.column_stack([traj[f"action_{n}_arm_joint_state"] for n in expected])
    ee = np.column_stack([traj[f"ee_{n}_arm_joint_state"][:, :3] for n in expected])
    grip = np.column_stack([traj[f"action_{n}_ee_joint_state"] for n in expected])

    def lag(x, n):
        return x - x[np.maximum(np.arange(len(x)) - n, 0)]

    error = joints - commands
    cols = [error, lag(error, 3), lag(joints, 1), lag(joints, 5), lag(commands, 3),
            lag(ee, 1), lag(ee, 5), grip, lag(grip, 3), lag(grip, 8)]
    for n in (1, 4, 12):
        x = lag(joints, n).reshape(len(joints), 2, 6)
        cols.append(np.linalg.norm(x, axis=2))
    if variant == "posture":
        cols += [joints, ee, ee[:, :3] - ee[:, 3:]]
    return np.column_stack(cols).astype(np.float32)


def eligible(ep, ref):
    if ref["target"] == "unknown":
        return np.empty(0, np.int64), np.empty(0, np.int64)
    step = np.arange(1, ep.steps)
    window = ref["threat_window"]
    if ref["target"] == "negative" or window is None:
        return np.empty(0, np.int64), step
    first, stop = window
    positive = step[(max(1, first-2) <= step) & (step < stop)]
    negative = step[(step < first - 15) | (stop + 25 < step)]
    return positive, negative


def labels_and_weights(episodes, refs, features, positives_only_for_profile=False):
    rng = np.random.default_rng(MODEL_SEED)
    pools = {0: [], 1: []}
    for ep in episodes:
        ref = refs[ep.id]
        if positives_only_for_profile and ref["reference_source"] != "visual":
            continue
        yes, no = eligible(ep, ref)
        for label, steps in ((0, no), (1, yes)):
            if len(steps):
                if label == 0:
                    steps = np.sort(rng.choice(steps, min(100, len(steps)), replace=False))
                pools[label].append((ep, ref["reference_source"], steps))
    require(all(len(pools[cls]) for cls in (0, 1)), "Need positive and negative telemetry targets")
    arrays, labels, weights = [], [], []
    for label, rows in pools.items():
        grouped = Counter((ep.layout_key, source) for ep, source, _ in rows)
        sources = Counter(source for _, source in grouped)
        masses = np.array([(1.0 if source == "visual" else .45) / sources[source] / grouped[ep.layout_key, source]
                          for ep, source, _ in rows])
        masses /= masses.sum()
        for (ep, _, steps), mass in zip(rows, masses, strict=True):
            arrays.append(features[ep.id][steps - 1])
            labels.extend([label] * len(steps))
            weights.extend([.5 * mass / len(steps)] * len(steps))
    return np.concatenate(arrays).astype(np.float64), np.asarray(labels), np.asarray(weights)


def fit(episodes, refs, features, variant, visual_only):
    x, y, weights = labels_and_weights(episodes, refs, features, visual_only)
    center = np.average(x, weights=weights, axis=0)
    scale = np.maximum(np.sqrt(np.average(np.square(x - center), weights=weights, axis=0)), 1e-6)
    z = np.clip((x - center) / scale, -7.5, 7.5)
    alpha = .08

    def objective(p):
        pred = z @ p[:-1] + p[-1]
        weighted = weights * (expit(pred) - y)
        val = weights @ (np.logaddexp(0, pred) - pred * y) + .5 * alpha * (p[:-1] @ p[:-1])
        return float(val), np.r_[z.T @ weighted + alpha * p[:-1], weighted.sum()]

    result = minimize(objective, np.zeros(z.shape[1] + 1), method="L-BFGS-B", jac=True,
                      options={"maxiter": 550, "ftol": 1e-10})
    require(result.success and np.isfinite(result.x).all(), f"Telemetry target optimization failed: {result.message}")
    return {"features": variant, "center": center.tolist(), "scale": scale.tolist(), "coef": result.x[:-1].tolist(),
            "intercept": float(result.x[-1]), "fit_pos": int(y.sum()), "fit_neg": int((1-y).sum()),
            "fit_eps": len(episodes), "alpha": alpha, "seed": MODEL_SEED}


def risk(model, raw):
    z = np.clip((raw - model["center"]) / model["scale"], -7.5, 7.5)
    return expit(z @ model["coef"] + model["intercept"])


def propose(ep, scores, threshold, silence=10, reserve=4):
    schedule = ep.query.tolist()
    for i, q in enumerate(ep.query):
        # Causal first passage and at most one extra query per original drive chunk.
        stop = min(ep.steps, int(q) + 50) - reserve
        window = scores[q + silence - 1:stop - 1]
        if stop <= q + silence:
            continue
        hits = np.flatnonzero(window > threshold)
        if len(hits):
            schedule.append(int(q + silence + hits[0]))
    return sorted(schedule)


def calibration(scores, episodes, budget):
    maxima = []
    for ep in episodes:
        for q in ep.query:
            # Only spans that could have emitted an extra observation count in the opportunity budget.
            stop = min(ep.steps, int(q) + 50) - 4
            if stop > q + 10:
                maxima.append(float(scores[ep.id][q+9:stop-1].max()))
    return float(np.quantile(maxima, 1-budget))


def run_episode(ep, ref, queries, latency):
    window = ref["threat_window"]
    q50 = ep.query.tolist()
    observed = min((q for q in queries if window and window[0] <= q and q + latency < window[1]), default=None)
    earliest = min((q for q in queries if ref["loss_window"] and ref["loss_window"][0] <= q), default=None)
    false = sum(q not in q50 for q in queries) if ref["target"] == "negative" else None
    return {"id": ep.id, "selector": ep.selector, "layout": ep.layout, "round": ep.round,
            "target": ref["target"], "terminal_failure": ref["terminal_failure"], "actual_q50": len(q50),
            "extra_queries": [q for q in queries if q not in q50], "window_observation": observed,
            "window_observed": observed is not None, "eligible_window": window is not None,
            "extra_queries_on_negative": false, "loss_confirmation_opportunity": earliest,
            "loss_opportunity_delay": None if earliest is None else earliest - ref["loss_window"][0]}


def summarize(rows):
    includes = {"all": rows, "quiet_or_recovered": [row for row in rows if row["target"] == "negative"],
                "terminal_passes": [row for row in rows if row["terminal_failure"] is False]}
    out = {}
    for name, values in includes.items():
        window = [r for r in values if r["eligible_window"]]
        confirmations = [r["loss_opportunity_delay"] for r in values if r["loss_opportunity_delay"] is not None]
        out[name] = {"episodes": len(values), "layouts": len({(r["selector"], r["layout"]) for r in values}),
                     "original_queries": sum(r["actual_q50"] for r in values),
                     "extra_queries": sum(len(r["extra_queries"]) for r in values),
                     "episodes_with_extra_queries": sum(bool(r["extra_queries"]) for r in values),
                     "window_coverage": {"numerator": sum(r["window_observed"] for r in window), "denominator": len(window)},
                     "post_loss_opportunities": len(confirmations),
                     "median_post_loss_observation_delay": float(np.median(confirmations)) if confirmations else None}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    require(HERE in a.output_dir.resolve().parents, "Output must stay inside probe race-3")
    started = perf_counter()
    allowed = allowlist(WHITE_LIST)
    reviewed = registered_inputs(TRAIN, allowed)
    refs = read_jsonl(REFERENCES)
    require(refs.keys() == reviewed.keys() and all(r["coverage_verified"] and r["split"] == "train" and
            (r["selector"], r["layout"]) in allowed for r in refs.values()), "Unexpected reviewed train inventory")
    refs = {key: r | {"reference_source": "visual"} for key, r in refs.items()}
    data = {k: v for k, v in reviewed.items() if v["signals"]["policy_hidden"]}
    visual = open_inputs(data, TRAIN.parent)
    held = partition(visual)
    tested = [ep for ep in visual if ep.layout_key in held]
    available = [ep for ep in visual if ep.layout_key not in held]
    ranked = sorted({ep.layout_key for ep in available}, key=lambda k: sha256(f"{SEED}/gate-cal/{k}".encode()).digest())
    cal_keys = {next(ep.layout_key for ep in available if ep.layout_key == key) for key in ranked[:5]}
    calibration_episodes = [ep for ep in available if ep.layout_key in cal_keys]
    train_visual = [ep for ep in available if ep.layout_key not in cal_keys]
    assert not (held & cal_keys)
    allowed_for_fit = allowed - held - cal_keys
    archive = archive_rows(ARCHIVE, allowed, reviewed)
    proxy = read_jsonl(RESTORATION)
    require(all(r["split"] == "train" and (r["selector"], r["layout"]) in allowed for r in proxy.values()), "Unexpected proxy layouts")
    unreviewed = {key: v for key, v in archive.items() if (v["selector"], v["layout"]) in allowed_for_fit and key in proxy}
    weak = open_inputs(unreviewed, ARCHIVE.parent)
    for ep in weak:
        row = proxy[ep.id]
        require(row["steps"] == ep.steps and row["policy_seed"] == ep.capture.audit["policy_seed"] and
                row["receipt_sha256"] == sha256_file(ep.capture.folder / "acceptance.json"), "Proxy trace identity disagrees")
    refs |= {ep.id: proxy[ep.id] for ep in weak}
    train = train_visual + weak
    data_sha = {}
    base_chunk_peak = float(np.quantile([action_proposal(chunk)[0] for ep in train_visual for chunk in ep.chunks], .75))
    a.output_dir.mkdir()
    names, outcomes = {}, {}
    for variant in ("relative", "posture"):
        data_matrix = {}
        for ep in train + calibration_episodes + tested:
            traj_path = checked_file(ep.capture.folder, ep.capture.receipt, "traj.npz")
            with np.load(traj_path, allow_pickle=False) as traj:
                data_matrix[ep.id] = robot_features(traj, variant)
            data_sha[ep.id] = ep.capture.receipt["files"]["traj.npz"]["sha256"]
        for visual_only in (True, False):
            name = f"{variant}-{'visual' if visual_only else 'weak-plus-visual'}"
            model = fit(train_visual if visual_only else train, refs, data_matrix, variant, visual_only)
            scores = {ep.id: risk(model, data_matrix[ep.id]) for ep in calibration_episodes + tested}
            thresholds = {str(budget): calibration(scores, calibration_episodes, budget) for budget in BUDGETS}
            path = a.output_dir / f"{name}.model.json"
            write_json(path, model | {"thresholds": thresholds})
            names[name] = {"model": str(path), "sha256": sha256_file(path), "training": {k: model[k] for k in ('fit_eps','fit_pos','fit_neg')}}
            outcomes[name] = {budget: {str(lat): [run_episode(ep, refs[ep.id], propose(ep, scores[ep.id], threshold), lat)
                         for ep in tested] for lat in DURATIONS} for budget, threshold in thresholds.items()}
        print(f"{variant} fitted across {len(train)} usable layouts/episodes; elapsed {perf_counter()-started:.1f} s", flush=True)
    baselines = {"q50": lambda ep: ep.query.tolist(), "shadow-q10": lambda ep: fixed_grid(ep, 10, True),
                 "shadow-q25": lambda ep: fixed_grid(ep, 25, True)}

    def chunk_motion(ep):
        q = ep.query.tolist()
        for start, chunk in zip(ep.query, ep.chunks, strict=True):
            risk_score, slot = action_proposal(chunk)
            if risk_score > base_chunk_peak and start + slot < ep.steps:
                q.append(int(start + slot))
        return sorted(q)

    baselines["shadow-chunk-motion"] = chunk_motion
    outcomes |= {name: {"baseline": {str(lat): [run_episode(ep, refs[ep.id], schedule(ep), lat) for ep in tested]
                                    for lat in DURATIONS}} for name, schedule in baselines.items()}
    metrics = {name: {budget: {d: summarize(rows) for d, rows in res.items()} for budget, res in cuts.items()}
               for name, cuts in outcomes.items()}
    for name, cuts in metrics.items():
        for budget, table in cuts.items():
            print(f"{name}/{budget} {table['0']['all']['window_coverage']} +RPC {table['0']['all']['extra_queries']} "
                  f"and success +RPC {table['0']['terminal_passes']['extra_queries']}")
    write_json(a.output_dir / "report.json", {"hypothesis": "low-cost causal telemetry can allocate real shadow queries",
        "timing_units": "nominal control steps; all outcomes are observation-clock opportunities",
        "source_sha256": {str(path): sha256_file(path) for path in (TRAIN, REFERENCES, WHITE_LIST, ARCHIVE, RESTORATION, Path(__file__))},
        "fit_layouts": sorted({ep.layout_key for ep in train}), "calibration_layouts": sorted(cal_keys), "held_layouts": sorted(held),
        "fit_ids": sorted(ep.id for ep in train), "train_visual_episodes": len(train_visual), "archive_proxy_episodes": len(weak),
        "readout_seed": MODEL_SEED, "models": names, "outcomes": outcomes, "metrics": metrics, "traj_sha256": data_sha,
        "elapsed_s": perf_counter()-started})


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Train-only, layout-held-out comparison of within-chunk dispatch times."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from capture_data import (BENCHMARK, HORIZON, SPLITS, checked_file, load_captures, load_targets,
                          loss_interval, read_jsonl, require, sha256_file, write_json, write_jsonl)
from models import fit_logreg, positive_queries, predict_rows
from run import freeze_model

sys.path.insert(0, str(BENCHMARK))
sys.path.insert(0, str(BENCHMARK.parent))
from monitor import BLOCK_NAMES, FAR, NEAR, first_loss, tower_state
from score import outcome, validate_row

DEFAULT = BENCHMARK / "development" / "serial-budget-01"
BUDGET = 0.10


def proxy_reference(cap):
    path = checked_file(cap.folder, cap.receipt, "objstate.npz")
    with np.load(path, allow_pickle=False) as source:
        require(np.array_equal(source["step_idx"], np.arange(1, cap.steps + 1))
                and json.loads(str(source["rigid_names"])) == BLOCK_NAMES, f"{cap.id}: unaligned objstate")
        state = [source[name] for name in ("rigid_pos", "rigid_quat", "rigid_linvel", "rigid_angvel")]
    loss = first_loss(tower_state(*state))
    step = loss["step"] if loss else None
    return {"id": cap.id, "split": cap.split, "round": cap.round, "selector": cap.selector, "layout": cap.layout,
            "steps": cap.steps, "target": "positive" if loss else "negative", "loss_step": step,
            "window": [max(0, step - FAR), step - NEAR] if step is not None and step >= NEAR else None,
            "policy_query_steps": cap.query_step.tolist(), "proxy_confirmation_step": loss["confirmed"] if loss else None}


def motion_times(cap):
    # q's planned commands are all available with the same RPC as q's hidden.
    path = checked_file(cap.folder, cap.receipt, "record/chunks.npz")
    with np.load(path, allow_pickle=False) as source:
        delta = np.diff(source["chunks"], axis=1)
    activity = np.stack([np.linalg.norm(delta[..., :6], axis=-1), np.linalg.norm(delta[..., 6:12], axis=-1),
                         np.abs(delta[..., 12]), np.abs(delta[..., 13])], axis=-1)
    steps = np.arange(2, HORIZON + 1, dtype=np.float64)
    mass = activity.sum(axis=1)
    return np.divide(np.einsum("qtc,t->qc", activity, steps), mass, where=mass > 1e-9,
                     out=np.full_like(mass, steps.mean()))


def fit_offset(captures, references, base):
    data, offsets = [], []
    for cap in captures:
        ref = references[cap.id]
        if ref["target"] == "positive":
            selected = positive_queries(cap, ref, "next-chunk")
            data.extend(motion_times(cap)[selected])
            offsets.extend(ref["loss_step"] - cap.query_step[selected])
    x = np.asarray(data)
    require(len(x) >= 2, "Need weak chunk events to fit offset")
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    z = (x - center) / scale
    coef = np.linalg.solve(z.T @ z + len(z) * np.eye(z.shape[1]), z.T @ (np.asarray(offsets) - base))
    return {"version": "action-motion-centroid-ridge/v1", "penalty": 1.0,
            "fields": ["left_arm", "right_arm", "left_gripper", "right_gripper"], "events": len(x),
            "center": center.tolist(), "scale": scale.tolist(), "coef": coef.tolist(), "base_offset": base}


def next_offsets(model, cap):
    x = (motion_times(cap) - model["center"]) / model["scale"]
    return np.rint(model["base_offset"] + x @ model["coef"]).clip(1, HORIZON).astype(int).tolist()


def counts(captures, refs):
    return {"episodes": len(captures), "layouts": len({cap.layout_key for cap in captures}),
            "queries": sum(len(cap.query_step) for cap in captures),
            "by_target": {kind: {"episodes": sum(refs[cap.id]["target"] == kind for cap in captures),
                                 "layouts": len({cap.layout_key for cap in captures if refs[cap.id]["target"] == kind})}
                          for kind in ("positive", "negative", "unknown")}}


def layout_order(key):
    return hashlib.sha256(f"tower-probe-serial-budget-01/{key[0]}/{key[1]}".encode()).digest()


def forecast(points, offsets):
    plans = []
    for (q, ready, _), offset in zip(points, offsets, strict=True):
        due = q + offset - NEAR
        plans.append({"query_step": q, "risk_ready_step": ready, "predicted_loss_step": q + offset,
                      "dispatch_step": due if ready <= due < q + HORIZON else None})
    return plans


def metrics(captures, refs, predictions, threshold, splits):
    result = counts(captures, refs)
    details = {}
    for cap in captures:
        key = cap.id
        ref, row = refs[key], predictions[key]
        points = row["points"]
        validate_row(ref, points, splits)
        alarm_idx = next((i for i, point in enumerate(points) if point[1] <= cap.steps and point[2] > threshold), None)
        ready = points[alarm_idx][1] if alarm_idx is not None else None
        window = ref["window"]

        def in_window(time):
            return window is not None and time is not None and window[0] <= time <= window[1]

        detail = {"selector": cap.selector, "layout": cap.layout, "target": ref["target"],
                  "window": window, "loss_step": ref["loss_step"], "first_risk_ready": ready,
                  "query_window_covered": any(in_window(q) for q, _, _ in points),
                  "direct_outcome": outcome(ref, ready)}
        if ref["target"] == "positive":
            event_idx = next(iter(np.flatnonzero(positive_queries(cap, ref, "next-chunk"))), None)
        else:
            event_idx = None
        for mode in ("fixed", "motion"):
            plans = row[f"{mode}_forecasts"]
            # The replay suppresses a plan after episode termination. In the controller this is an end event.
            possible = [item["dispatch_step"] if item["dispatch_step"] is not None and item["dispatch_step"] < cap.steps
                        else None for item in plans]
            due = possible[alarm_idx] if alarm_idx is not None else None
            command = due + 1 if due is not None else None
            error = None
            if event_idx is not None:
                estimate = plans[event_idx]["predicted_loss_step"]
                lo, hi = loss_interval(ref)
                error = {"to_lower_bound": abs(estimate - lo), "to_loss_interval": max(lo - estimate, estimate - hi, 0)}
            detail[mode] = {"candidate_window_covered": any(in_window(time) for time in possible),
                            "dispatch_step": due, "first_possible_command": command,
                            "dispatch_outcome": outcome(ref, due), "command_in_window": in_window(command),
                            "loss_time_error_steps": error}
        details[key] = detail
    rows = list(details.values())
    windows = [row for row in rows if row["window"] is not None]
    result["positive_windows"] = {"episodes": len(windows), "layouts": len({(r["selector"], r["layout"]) for r in windows}),
                                  "query_covered": sum(r["query_window_covered"] for r in windows)}
    result["direct_outcomes"] = dict(Counter(r["direct_outcome"] for r in rows))
    for mode in ("fixed", "motion"):
        plans = [row[mode] for row in rows]
        errors = [p["loss_time_error_steps"] for p in plans if p["loss_time_error_steps"] is not None]
        result[mode] = {"unthresholded_window_covered": sum(p["candidate_window_covered"] for p in plans),
                        "dispatch_outcomes": dict(Counter(p["dispatch_outcome"] for p in plans)),
                        "command_in_window": sum(p["command_in_window"] for p in plans),
                        "offset_error_events": len(errors),
                        "offset_mae_vs_lower_bound": float(np.mean([e["to_lower_bound"] for e in errors])) if errors else None,
                        "offset_mae_to_interval": float(np.mean([e["to_loss_interval"] for e in errors])) if errors else None}
    result["cases"] = details
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT / "train-inputs.jsonl")
    parser.add_argument("--visual", type=Path, default=DEFAULT / "visual-train-references.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    captures = load_captures(args.manifest, train_only=True)
    visual_index = read_jsonl(args.visual)
    visual_caps = [cap for cap in captures if cap.id in visual_index]
    visual = load_targets(args.visual, visual_caps)
    held_keys = {cap.layout_key for cap in visual_caps}  # Hold even the unresolved visual cases' layouts.
    other_keys = sorted({cap.layout_key for cap in captures} - held_keys, key=layout_order)
    threshold_keys = set(other_keys[::4])
    fit_caps = [cap for cap in captures if cap.layout_key not in held_keys | threshold_keys]
    threshold_caps = [cap for cap in captures if cap.layout_key in threshold_keys]
    held_caps = [cap for cap in captures if cap.layout_key in held_keys]
    require(fit_caps and threshold_caps and held_caps, "Need disjoint fit, threshold and visual layout sets")

    weak_fit = {cap.id: proxy_reference(cap) for cap in fit_caps}
    risk_model = fit_logreg(fit_caps, weak_fit)
    offset_model = fit_offset(fit_caps, weak_fit, risk_model["forecast_offset_steps"])
    args.output_dir.mkdir()
    fit_path = args.output_dir / "weak-fit-inputs.jsonl"
    weak_path = args.output_dir / "r05-fit-references.jsonl"
    write_jsonl(fit_path, ({"id": cap.id, "split": cap.split, "round": cap.round, "selector": cap.selector,
                            "layout": cap.layout, "folder": str(cap.folder)} for cap in fit_caps))
    write_jsonl(weak_path, weak_fit.values())
    risk_model = freeze_model(risk_model, fit_caps, fit_path, weak_path, "r05-first-loss-proxy/v1", smoke=True)
    risk_model["evidence"] = "train-layout-heldout-weak-proxy"
    risk_path = args.output_dir / "logreg.model.json"
    write_json(risk_path, risk_model)
    write_json(args.output_dir / "motion-offset.model.json", offset_model)

    weak_threshold = {cap.id: proxy_reference(cap) for cap in threshold_caps}
    threshold_rows = predict_rows(risk_model, threshold_caps)
    maxima = sorted(max(point[2] for point in row["points"]) for row in threshold_rows
                    if weak_threshold[row["id"]]["target"] == "negative")
    require(bool(maxima), "Need proxy-negative threshold layouts")
    cutoff = maxima[len(maxima) - int(BUDGET * len(maxima)) - 1]
    caps = {cap.id: cap for cap in held_caps}
    predictions = {}
    for row in predict_rows(risk_model, held_caps):
        points = row["points"]
        row.update(evidence=risk_model["evidence"], model_sha256=sha256_file(risk_path),
                   fixed_forecasts=forecast(points, [offset_model["base_offset"]] * len(points)),
                   motion_forecasts=forecast(points, next_offsets(offset_model, caps[row["id"]])))
        predictions[row["id"]] = row
    weak_held = {cap.id: proxy_reference(cap) for cap in held_caps}
    splits = json.loads(SPLITS.read_text())["selectors"]
    write_jsonl(args.output_dir / "heldout-predictions.jsonl", predictions.values())
    report = {"evidence": "train-layout-heldout-development-only", "manifest_sha256": sha256_file(args.manifest),
              "visual_references_sha256": sha256_file(args.visual), "r05_source_sha256": sha256_file(BENCHMARK.parent / "monitor.py"),
              "heldout_layouts": sorted(held_keys), "proxy_fit": counts(fit_caps, weak_fit), "fit_queries": risk_model["fit"],
              "proxy_threshold": {**counts(threshold_caps, weak_threshold), "layout_keys": sorted(threshold_keys),
                                  "maximum_score_budget": BUDGET, "cutoff": cutoff},
              "timing": {"risk": "q after synchronous RPC, using q hidden", "dispatch": "q+offset-5 after scoring",
                         "command": "nominal dispatch+1", "e2e_latency_ms": None},
              "fixed_offset_steps": offset_model["base_offset"],
              "heldout_r05_proxy": metrics(held_caps, weak_held, predictions, cutoff, splits),
              "heldout_visual": metrics(visual_caps, visual, predictions, cutoff, splits),
              "visual_proxy_target_pairs": dict(Counter(f'{visual[key]["target"]}/{weak_held[key]["target"]}' for key in visual))}
    write_json(args.output_dir / "report.json", report)
    print(f"{len(captures)} real train captures, {len(held_keys)} held-out layouts -> {args.output_dir}")


if __name__ == "__main__":
    main()

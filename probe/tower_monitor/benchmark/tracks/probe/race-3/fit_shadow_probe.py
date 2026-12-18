#!/usr/bin/env python3
"""Refit cadence-transferable probes on isolated round-three development layouts."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from dense_gate import RESTORATION
from opportunities import (BENCHMARK, HERE, REFERENCES, TRAIN, WHITE_LIST, allowlist, open_inputs,
                           read_jsonl, registered_inputs, require, sha256_file, write_json)
from captures import ARCHIVE, Event, Target, archive_rows, review_targets
from experiment import choose_folds
from readout import InsufficientData, fit_binary, training_features
from replay_probe import points_digest, replay_all

sys.path.insert(0, str(BENCHMARK / "race2"))
from metrics import calibrate, score_case, summarize, validate

ROUTES = {
    "current-hidden": ("hidden", "chunk", "hidden", False, False),
    "hidden-peak": ("hidden", "chunk", "hidden", True, False),
    "current-change": ("hidden", "window", "transition", True, True),
    "motion-only": ("action", "overlap", "action", True, False),
}


def archive_target(row):
    kind = row["target"]
    interval = tuple(row["loss_step_bounds"]) if row["loss_step_bounds"] else None
    risk = row["threat_window"]
    threaten = Event(kind, (risk[0], risk[1] - 1)) if risk else Event(kind)
    confirmed = Event(kind, tuple(row["loss_window"]), interval) if row["loss_window"] else Event(kind)
    return Target(row["id"], kind, "proxy", row["terminal_failure"] is False, threaten, confirmed,
                  Event("negative" if row["terminal_failure"] is False else "positive"), interval)


def narrow_confirmation(ep, target):
    # Training only. Hold later post-loss queries out by shortening the episode training prefix.
    # Prediction uses complete episodes and retains the evaluation definition.
    if target.confirm.anchor is None:
        return ep
    limit = target.confirm.anchor[1] + 50
    n = int(np.searchsorted(ep.query, limit, side="left"))
    return replace(ep, query=ep.query[:n], executed=ep.executed[:n], hidden=ep.hidden[:n], chunks=ep.chunks[:n])


def fit_one(route, episodes, targets, designs, front):
    warning_features, warning_labels, state_features, peak, contrast = ROUTES[route]
    warning = fit_binary(episodes, targets, designs[warning_features], "warn", features=warning_features,
                         supervision=warning_labels, hard_negatives=True, negative_peak=peak)
    if front:
        data = [narrow_confirmation(ep, targets[ep.id]) for ep in episodes if ep.hidden is not None]
        arrays = {ep.id: designs[state_features][ep.id][:len(ep.query)] for ep in data}
    else:
        data, arrays = episodes, designs[state_features]
    confirmation = fit_binary(data, targets, arrays, "confirm", features=state_features, supervision="post-loss",
                              contrast=contrast, hard_negatives=True, negative_peak=peak)
    return warning, confirmation


def case_summary(refs, cases):
    tuned = summarize(refs, cases)
    positives = [cases[key] for key, row in refs.items() if row["loss_window"] is not None]
    for delay in (25, 50, 100):
        tuned[f"loss_confirmed_by_{delay}_after_upper"] = {"numerator": sum(row["loss"]["outcome"] == "confirmed" and
            row["loss"]["time_from_window_boundary"] <= delay for row in positives), "denominator": len(positives)}
    return tuned


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    require(HERE in a.output_dir.resolve().parents, "Outputs must stay inside race-3")
    started = perf_counter()
    new_allowed = allowlist(WHITE_LIST)
    visual_rows = registered_inputs(TRAIN, new_allowed)
    visual = open_inputs(visual_rows, TRAIN.parent)
    target = review_targets(REFERENCES, visual, new_allowed)
    refs = read_jsonl(REFERENCES)
    require(refs.keys() == visual_rows.keys(), "Unexpected visual data inventory")
    true_visual = [ep for ep in visual if ep.hidden is not None]
    modes = archive_rows(ARCHIVE, new_allowed, visual_rows)
    weak_refs = read_jsonl(RESTORATION)
    valid = set(modes) & set(weak_refs)
    require(all(row["split"] == "train" and (row["selector"], row["layout"]) in new_allowed for row in weak_refs.values()),
            "Restoration audit references outside scope")
    weak = open_inputs({i: modes[i] for i in sorted(valid)}, ARCHIVE.parent)
    for ep in weak:
        row = weak_refs[ep.id]
        require(row["steps"] == ep.steps and row["policy_seed"] == ep.capture.audit["policy_seed"] and
                row["receipt_sha256"] == sha256_file(ep.capture.folder / "acceptance.json"), f"{ep.id}: invalid archive reference")
        target[ep.id] = archive_target(row)
    episodes = true_visual + weak
    designs = {features: {ep.id: training_features(ep, features) for ep in episodes}
               for features in ("hidden", "action", "transition")}
    a.output_dir.mkdir()
    splits = choose_folds(visual, refs)
    route_results, predictions, folds = {}, {}, []
    for i, plan in enumerate(splits):
        exclude = plan["test_keys"] | plan["cal_keys"]
        fit_episodes = [ep for ep in episodes if ep.layout_key not in exclude]
        calib, test = ({ep.id: refs[ep.id] for ep in plan[scope] if ep.hidden is not None} for scope in ("cal", "test"))
        calib_all = {ep.id: refs[ep.id] for ep in plan["cal"]}
        fold = {"fold": i, "fit_layouts": sorted({ep.layout_key for ep in fit_episodes}), "cal_layouts": sorted(plan["cal_keys"]),
                "test_layouts": sorted(plan["test_keys"]), "cal_ids": sorted(calib_all), "test_ids": sorted(test), "models": {}}
        for name in ROUTES:
            for front in (False, True):
                key = f"{name}__{'front50' if front else 'front100'}"
                warn, loss = fit_one(name, fit_episodes, target, designs, front)
                rows = replay_all(plan["test"] + plan["cal"], warn, loss, None, None)
                valid_rows = {ep.id: refs[ep.id] for ep in plan["test"] + plan["cal"]}
                validate(valid_rows, rows)
                cuts = calibrate(calib_all, rows)
                cases = {k: score_case(ref, rows[k], cuts) for k, ref in test.items()}
                route_results.setdefault(key, {}).update(cases)
                predictions.setdefault(key, {}).update({k: rows[k] for k in test})
                model_path = a.output_dir / f"fold{i}-{key}.json"
                write_json(model_path, {"schema": "tower-race3-shadow-probe/v1", "threat": warn, "loss": loss,
                                         "route": key, "calibration": cuts, "no_future_feature": True})
                fold["models"][key] = {"path": str(model_path), "sha256": sha256_file(model_path),
                                       "calibration": cuts,
                                       "visual_cal_negatives_with_modality": sum(r["target"] == "negative" for r in calib.values())}
        folds.append(fold)
        print(f"fold {i}: {len(fit_episodes)} training captures, {len(calib)} same-RPC calibration, {len(test)} same-RPC tests; {perf_counter()-started:.1f}s", flush=True)
    evaluated = {ep.id: refs[ep.id] for ep in true_visual}
    summaries = {name: case_summary(evaluated, cases) for name, cases in route_results.items()}
    for name, summary in summaries.items():
        print(name, summary["threat"]["recall"], summary["loss"]["recall"], summary["loss_confirmed_by_50_after_upper"],
              summary["joint_false_alarm"], flush=True)
    write_json(a.output_dir / "report.json", {"hypothesis": "A shorter post-loss training window can reduce confirmation delay",
        "inputs_sha256": {str(path): sha256_file(path) for path in (TRAIN, REFERENCES, WHITE_LIST, ARCHIVE, RESTORATION, Path(__file__))},
        "fit_scope": "race-2 train layout whitelist, OOF, no warm-start", "archive_episodes": len(weak), "target_episodes": evaluated,
        "folds": folds, "summaries": summaries, "cases": route_results, "score_sha256": {name: points_digest(p) for name,p in predictions.items()},
        "runtime_s": perf_counter()-started})


if __name__ == "__main__":
    main()

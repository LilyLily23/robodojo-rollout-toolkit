#!/usr/bin/env python3
"""Check terminal calibration transfer from archive to manually reviewed layouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from stage import sha
from train_dino import read_reference, read_rows
from train_terminal import evaluate, known, score, terminal_point, threshold_options, totals, visual_row


def cutoff(points, rate):
    allowance = int(rate * len(points))
    return threshold_options(points, allowance)[-1][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("human_features", type=Path)
    parser.add_argument("human_refs", type=Path)
    parser.add_argument("archive_features", type=Path)
    parser.add_argument("archive_refs", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = json.loads((args.run / "summary.json").read_text())
    if (sha(args.human_refs) != run["human_references_sha256"] or sha(args.archive_refs) != run["archive_references_sha256"]
            or sha(args.human_features / "summary.json") != run["human_pixels_sha256"]
            or sha(args.archive_features / "summary.json") != run["archive_pixels_sha256"]):
        raise ValueError("Terminal calibration disagrees with fitted model data and layouts")
    humans = known(read_reference(args.human_refs, args.layouts))
    archives = known(read_reference(args.archive_refs, args.layouts))
    refs = {**humans, **archives}
    original = read_rows(args.run / "end-predictions.jsonl")
    variants = ("pooled-budget-10", "pooled-budget-05", "pooled-budget-00", "source-guard-05", "source-guard-00")
    by_name = {variant: {} for variant in variants}
    calibrations = []
    for fold in run["folds"]:
        fold_id = fold["fold"]
        with np.load(args.run / f"fold-{fold_id}-terminal-head.npz", allow_pickle=False) as heads:
            coef, bias = heads["coef"], heads["bias"]
        passed = {}
        for key in fold["calibration_success_ids"]:
            ref = refs[key]
            root = args.human_features if key in humans else args.archive_features
            row = visual_row(root / f"{key}.npz", ref, endpoint_only=True,
                             dense=key in humans and run.get("dense_human_full_head", False))
            predicted = terminal_point(ref, score(row, coef, bias))
            if predicted is not None:
                passed[key] = predicted[2]
        human_only = {key: value for key, value in passed.items() if key in humans}
        archive_only = {key: value for key, value in passed.items() if key in archives}
        cutoffs = {name: cutoff(passed, rate) for name, rate in zip(variants[:3], (.10, .05, .0))}
        for name, rate in zip(variants[3:], (.05, 0.)):
            candidates = [value for source in (human_only, archive_only) if (value := cutoff(source, rate)) is not None]
            cutoffs[name] = max(candidates, default=None)
        calibrations.append({"fold": fold_id, "successful_human": len(human_only), "successful_archive": len(archive_only), "thresholds": cutoffs})
        for key in fold["held_human"]:
            if key not in humans:
                continue
            measured = terminal_point(refs[key], original[key])
            for name, threshold in cutoffs.items():
                by_name[name][key] = evaluate(refs[key], measured, threshold)
    result = {name: totals(cases) for name, cases in by_name.items()}
    report = {"scope": "accepted human development folds only", "input_report_sha256": sha(args.run / "summary.json"),
              "calibration": calibrations, "summary": result}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    for method, counts in result.items():
        print(method, counts)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproduce the real six-train-canary developer smoke on CPU."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from capture_data import (BENCHMARK, SPLITS, checked_file, load_captures, read_jsonl, require,
                          sha256_file, write_json, write_jsonl)
from models import LOGREG, PHASE_PCA, positive_queries

sys.path.insert(0, str(BENCHMARK))
sys.path.insert(0, str(BENCHMARK.parent))
sys.path.insert(0, str(BENCHMARK / "labels" / "internal"))
from score import score_targets, validate_row
from monitor import BLOCK_NAMES, first_loss, tower_state
from build_references import episode_reference, validate as validate_label
from prepare_corpus import blind_id
from sheets import capture_steps

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = BENCHMARK / "development" / "train-canary-inputs.jsonl"
LABELS = BENCHMARK / "labels" / "reviews" / "formal"
LABEL_SCHEMA = BENCHMARK / "labels" / "contract" / "label.schema.json"
STAGE_SOURCE = "train-r05-committed-board-prefix/v1"
LABEL_SOURCE = "tower-video-v1-single-review-train-canary"


def check_canary_list(captures):
    plan_path = BENCHMARK / "collection" / "plans" / "canary.tsv"
    with plan_path.open(newline="") as source:
        plan = {(int(row["round"]), int(row["selector"]), int(row["layout"])): int(row["policy_seed"])
                for row in csv.DictReader(source, delimiter="\t") if row["split"] == "train"}
    seen = {(cap.round, cap.selector, cap.layout): cap.audit["policy_seed"] for cap in captures}
    require(len(plan) == 6 and seen == plan, "Expected exactly the six published train canaries")
    for cap in captures:
        require(cap.id == blind_id((cap.round, cap.selector, cap.layout)), f"{cap.id}: wrong train annotation ID")


def audit_timeline(cap, manifest_row, base):
    path = (base / manifest_row["timeline_csv"]).resolve(strict=True)
    require(path.name == "timeline.csv" and path.parent.name == cap.id, f"{cap.id}: timeline identity differs")
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    expected = list(capture_steps(cap.steps, cap.query_step.tolist()))
    observed = [(int(row["control_step"]), row["capture"]) for row in rows]
    require(observed == expected and [int(row["frame"]) for row in rows] == list(range(len(expected))),
            f"{cap.id}: video frame mapping differs from query/control clock")
    videos = cap.receipt["decoded_frames"]
    require(len(videos) == 3 and set(videos.values()) == {len(expected)}, f"{cap.id}: three views disagree with timeline")
    for name in videos:
        checked_file(cap.folder, cap.receipt, name)
    return path.parent, {index: step for index, (step, _) in enumerate(expected)}, len(rows)


def stage(active):
    if active[7]:
        return "short_board_committed"
    if active[0]:
        return "long_board_committed"
    return "before_long_board"


def stage_supervision(cap):
    path = checked_file(cap.folder, cap.receipt, "objstate.npz")
    with np.load(path, allow_pickle=False) as source:
        require(np.array_equal(source["step_idx"], np.arange(1, cap.steps + 1))
                and json.loads(str(source["rigid_names"])) == BLOCK_NAMES,
                f"{cap.id}: simulator truth does not align with control steps")
        state = [source[name] for name in ("rigid_pos", "rigid_quat", "rigid_linvel", "rigid_angvel")]
    structure = tower_state(*state)
    stages = [[0, "before_long_board"]]
    for q in cap.query_step[1:].tolist():
        prefix_active = tower_state(*(part[:q] for part in state))[0][-1]
        require(np.array_equal(prefix_active, structure[0][q - 1]), f"{cap.id}: phase at {q} used future state")
        stages.append([q, stage(prefix_active)])
    return {"id": cap.id, "source": STAGE_SOURCE, "points": stages}, first_loss(structure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    captures = load_captures(args.manifest, train_only=True)
    check_canary_list(captures)
    manifest_rows = read_jsonl(args.manifest)
    schema = json.loads(LABEL_SCHEMA.read_text())
    args.output_dir.mkdir()
    references, phase_rows, evidence = {}, {}, {}
    for cap in captures:
        folder, steps_by_frame, frames = audit_timeline(cap, manifest_rows[cap.id], args.manifest.parent)
        label_path = LABELS / f"{cap.id}.json"
        validate_label(label_path, folder, schema)
        label = json.loads(label_path.read_text())
        case = {"id": cap.id, "round": cap.round, "selector": cap.selector, "layout": cap.layout, "split": cap.split,
                "source": {"steps": cap.steps, "verdict": cap.receipt["verdict"], "query_timing": "recorded_query_step",
                           "query_steps": cap.query_step.tolist()}}
        target = references[cap.id] = episode_reference(case, label, steps_by_frame)
        phases, proxy_loss = stage_supervision(cap)
        phase_rows[cap.id] = phases
        q = cap.query_step
        has_loss = target["target"] == "positive"
        evidence[cap.id] = {
            "round": cap.round, "selector": cap.selector, "layout": cap.layout,
            "policy_seed": cap.audit["policy_seed"], "queries": len(q), "query_step": q.tolist(),
            "steps": cap.steps, "terminal_executed_count": int(cap.executed_count[-1]), "frames_per_view": frames,
            "recorded_auxiliary_samples": cap.audit["sample_k"], "verdict": cap.receipt["verdict"],
            "hidden_shape": list(cap.hidden.shape), "hidden_dtype": str(cap.hidden.dtype),
            "capture_uuid": cap.audit["episode_id"],
            "target": target["target"], "loss_step_bounds": target["loss_step_bounds"],
            "risk_confirmed_by_step": target.get("risk_confirmed_by_step"), "window": target["window"],
            "direct_queries_in_window": q[positive_queries(cap, target, "window")].tolist() if has_loss else None,
            "next_chunk_positive_queries": q[positive_queries(cap, target, "next-chunk")].tolist() if has_loss else None,
            "risk_dispositions": [item["disposition"] for item in label["risks"]],
            "r05_proxy_loss_step": None if proxy_loss is None else proxy_loss["step"],
            "phase_query_counts": dict(Counter(name for _, name in phases["points"])),
            "label_sha256": sha256_file(label_path), "timeline_sha256": sha256_file(folder / "timeline.csv"),
        }
    targets_path = args.output_dir / "train-references.jsonl"
    phases_path = args.output_dir / "train-phase-supervision.jsonl"
    write_jsonl(targets_path, references.values())
    write_jsonl(phases_path, phase_rows.values())

    runner = [sys.executable, "-B", str(HERE / "run.py")]
    manifest_arg = ["--manifest", str(args.manifest)]
    splits = json.loads(SPLITS.read_text())["selectors"]
    methods = {}
    for name, opts, version in (("logreg", [], LOGREG), ("phase-pca", ["--phases", str(phases_path)], PHASE_PCA)):
        model_path = args.output_dir / f"{name}.model.json"
        score_path = args.output_dir / f"{name}.predictions.jsonl"
        subprocess.run([*runner, "fit", *manifest_arg, "--method", name, "--targets", str(targets_path),
                        "--label-source", LABEL_SOURCE, *opts, "--smoke", "--output", str(model_path)], check=True)
        subprocess.run([*runner, "predict", *manifest_arg, "--model", str(model_path),
                        "--output", str(score_path)], check=True)
        scores = read_jsonl(score_path)
        require(scores.keys() == references.keys(), "Scorer IDs differ")
        for cap in captures:
            points = scores[cap.id]["points"]
            validate_row(references[cap.id], points, splits)
            require([step for step, _, _ in points] == cap.query_step.tolist()
                    and all(step == ready for step, ready, _ in points), f"{cap.id}: scores differ from sync clock")
        try:
            score_targets(references, scores, splits, budget=0.10)
        except ValueError as exc:
            require(str(exc) == "Calibration has no adjudicated negatives", str(exc))
        else:
            raise ValueError("Train-only smoke unexpectedly calibrated a threshold")
        model = json.loads(model_path.read_text())
        values = [score for row in scores.values() for _, _, score in row["points"]]
        methods[name] = {"version": version, "rows": len(scores), "points": len(values),
                         "score_range": [min(values), max(values)], "model_sha256": sha256_file(model_path),
                         "prediction_sha256": sha256_file(score_path),
                         "cpu_score_us_p95_per_episode": {key: row["cpu_score_us_p95"] for key, row in scores.items()}}
        if version == LOGREG:
            methods[name]["fit"] = model["fit"]
            methods[name]["forecast_offset_steps"] = model["forecast_offset_steps"]
            subprocess.run([*runner, "forecast", *manifest_arg, "--model", str(model_path),
                            "--output", str(args.output_dir / "scheduled-forecast.jsonl")], check=True)
        else:
            methods[name]["stages"] = {stage: {key: value for key, value in data.items() if key not in {"center", "basis"}}
                                      for stage, data in model["stages"].items()}
            methods[name]["route_agreement_in_sample"] = {
                "numerator": sum(pred == true for key, row in scores.items() for pred, true in
                                 zip(row["routed_phases"], phase_rows[key]["points"], strict=True)),
                "denominator": sum(len(row["points"]) for row in phase_rows.values()),
            }
    forecast_path = args.output_dir / "scheduled-forecast.jsonl"
    forecasts = read_jsonl(forecast_path)
    require(forecasts.keys() == references.keys(), "Forecast IDs differ")
    forecasts_in_window = {}
    for cap in captures:
        forecasts_here = forecasts[cap.id]["forecasts"]
        require([item["query_step"] for item in forecasts_here] == cap.query_step.tolist(), "Missing query forecasts")
        for item in forecasts_here:
            q, ready, due = (item[key] for key in ("query_step", "risk_available_step", "candidate_dispatch_step"))
            require(q == ready and ready <= due < q + 50, f"{cap.id}: invalid separate readiness and dispatch steps")
        if (window := references[cap.id]["window"]) is not None:
            forecasts_in_window[cap.id] = [item["candidate_dispatch_step"] for item in forecasts_here
                                          if window[0] <= item["candidate_dispatch_step"] <= window[1]]
    report = {
        "evidence": "real-train-canary-smoke-single-review-in-sample", "label_source": LABEL_SOURCE,
        "calibration_threshold": None, "blind_scoring": False, "scorer_validation": "validate_row passed for both methods",
        "scorer_calibration": "Calibration has no adjudicated negatives", "captures": len(captures),
        "queries": sum(len(cap.query_step) for cap in captures), "layouts": len({cap.layout_key for cap in captures}),
        "scorer_source_sha256": sha256_file(BENCHMARK / "score.py"),
        "outcomes": dict(Counter(row["target"] for row in references.values())),
        "episodes": evidence, "methods": methods,
        "scheduled_forecast": {"sha256": sha256_file(forecast_path), "risk_threshold": None,
                               "candidate_dispatch_steps_in_window": forecasts_in_window},
    }
    write_json(args.output_dir / "smoke-report.json", report)
    print(f"{len(captures)} real train captures, {report['queries']} score points per method. {args.output_dir}")


if __name__ == "__main__":
    main()

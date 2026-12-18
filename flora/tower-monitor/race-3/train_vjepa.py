#!/usr/bin/env python3
"""Supervise short V-JEPA 2 prefix embeddings on held layouts with frozen annotations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from evaluate_streams import persistent, predicted_intervention
from multistate import targets
from ohem_threat import fit as mine
from refine_head import fit as linear
from stage import sha
from temporal_support import optimize, predict as temporal_predict
from train_dense_head import score_episode
from train_dino import CHANNELS, Episode, calibrate, model_labels, partition, read_reference, score_case, subgroups, summarize, validate


def load_features(args, refs):
    report = json.loads((args.embeddings / "summary.json").read_text())
    metadata = {row["id"]: row for row in report["files"]}
    audited = json.loads(args.packet_audit.read_text())
    if (metadata.keys() != refs.keys() or not report["packet_causal"] or report["max_requests"] is not None
            or audited["manifest_sha256"] != report["input_manifest_sha256"]
            or audited["embeddings_sha256"] != sha(args.embeddings / "summary.json")
            or audited["packet_causal_verified"]["episodes"] != len(refs)):
        raise ValueError("The complete approved labeled development set and prefix audit must agree")
    view = report["views"].index(args.view)
    samples, available, temporal = {}, {}, {}
    for key, ref in refs.items():
        path = args.embeddings / f"{key}.npz"
        if sha(path) != metadata[key]["sha256"]:
            raise ValueError(f"Changed V-JEPA feature states for {key}")
        with np.load(path, allow_pickle=False) as results:
            obs, req, ready = (results[field] for field in ("observed", "requests", "available"))
            if int(results["steps"]) != ref["steps"]:
                raise ValueError(f"Different reference length for {key}")
            full = results["features"][:, view].astype(np.float32)
            x = np.ascontiguousarray(full.reshape(len(obs), -1))
            state = np.ascontiguousarray(full[:, :2].reshape(len(obs), -1))
            samples[key] = Episode(key, obs, req, results["latencies_ms"][:, 1], x, model_labels(ref, obs))
            available[key] = ready
            temporal[key] = {"obs": obs, "ready": ready, "feature": state, "target": targets(ref, obs), "archive": False}
    return samples, available, temporal, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("embeddings", "packet_audit", "references", "layouts", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--view", choices=("full-head", "structure-crop"), default="full-head")
    args = parser.parse_args()
    torch.set_num_threads(2)
    started = perf_counter_ns()
    refs = read_reference(args.references, args.layouts)
    samples, arrival, temporal, extraction = load_features(args, refs)
    args.output.mkdir(parents=True, exist_ok=False)
    folds = partition(refs)
    tests = {"raw": (.10, 1), "persist2": (.10, 2), "conservative_persist2": (.05, 2)}
    results, hashed_predictions = {key: {} for key in tests}, {key: {} for key in tests}
    timings, details = [], []
    for i, held in enumerate(folds):
        cal = folds[(i + 1) % len(folds)]
        fit_ids = sorted(set(refs) - set(held) - set(cal))
        first = linear(samples, refs, fit_ids, 0, {}, {}, [])
        threat = mine(samples, refs, fit_ids, first)
        loss, info = optimize(temporal, fit_ids, [], "cpu", 14, i)
        risk_path, loss_path = args.output / f"fold-{i}-risk.npz", args.output / f"fold-{i}-loss.pt"
        np.savez(risk_path, coefficient=threat[0], bias=threat[1])
        torch.save(loss.state_dict(), loss_path)
        predictions = {}
        for key in held + cal:
            risk, bm = score_episode(samples[key], arrival[key], (threat, threat))
            state, tm = temporal_predict(loss, key, temporal[key], "cpu")
            risk["loss_points"] = state["loss_points"]
            predictions[key] = risk
            if key in held:
                timings.append((bm, tm))
        fixed = {}
        for name, (budget, repetitions) in tests.items():
            streams = {key: {**row, "loss_points": persistent(row["loss_points"], repetitions, extraction["stride_steps"] + 7)}
                       for key, row in predictions.items()} if repetitions > 1 else predictions
            cuts = fixed[name] = calibrate({key: refs[key] for key in cal}, streams, budget=budget)
            results[name].update({key: score_case(refs[key], streams[key], cuts) for key in held})
            hashed_predictions[name].update({key: streams[key] for key in held})
        details.append({"held": held, "calibration": cal, "training": fit_ids, "threat_sha256": sha(risk_path),
                        "loss_sha256": sha(loss_path), "loss_fit": info, "calibration_thresholds": fixed})
        print(f"V-JEPA 2 {args.view} fold {i+1}/5", flush=True)
    report = {"mode": args.view, "features_from": extraction["job"], "feature_sha256": sha(args.embeddings / "summary.json"),
              "input_manifest_sha256": extraction["input_manifest_sha256"], "packet_audit_sha256": sha(args.packet_audit),
              "references_sha256": sha(args.references), "layouts_sha256": sha(args.layouts),
              "causal_independent_check": "110 packet cutoffs plus every source frame of every selected visual tubelet",
              "readout_ms_p95_threat_loss": np.quantile(timings, .95, axis=0).tolist(), "folds": details, "results": {},
              "wall_seconds": (perf_counter_ns() - started) / 1_000_000_000}
    for name, scores in results.items():
        predictions = hashed_predictions[name]
        validate(refs, predictions)
        path = args.output / f"{name}-predictions.jsonl"
        with path.open("x", encoding="utf-8") as file:
            for key in sorted(predictions):
                file.write(json.dumps(predictions[key], separators=(",", ":"), allow_nan=False) + "\n")
        report["results"][name] = {"predictions_sha256": sha(path), "summary": summarize(refs, scores),
                                   "subgroups": subgroups(refs, scores), "planned_e": predicted_intervention(refs, scores)}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({name: [item["summary"][channel]["recall"]["numerator"] for channel in CHANNELS]
                 + [item["summary"]["joint_false_alarm"]["numerator"]] for name, item in report["results"].items()})


if __name__ == "__main__":
    main()

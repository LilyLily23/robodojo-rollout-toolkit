#!/usr/bin/env python3
"""Measure retrospective centered visual annotation with explicit future-input watermarks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from evaluate_streams import predicted_intervention
from refine_head import fit
from stage import sha
from train_dino import (CHANNELS, Episode, calibrate, load_episodes, partition, read_reference,
                        score_case, subgroups, summarize)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lookahead", type=int, default=25)
    args = parser.parse_args()
    if not 1 <= args.lookahead <= 50:
        parser.error("Choose 1–50 steps of lookahead")
    refs = read_reference(args.references, args.layouts)
    data, run = load_episodes(args.features, refs, "head-state")
    future = {}
    for key, episode in tuple(data.items()):
        observed = episode.observed
        later = np.minimum(np.searchsorted(observed, observed + args.lookahead, side="left"), len(observed) - 1)
        before = np.maximum(np.searchsorted(observed, observed - args.lookahead, side="right") - 1, 0)
        input_features = np.ascontiguousarray(np.column_stack((episode.features, episode.features[later] - episode.features[before])), dtype=np.float32)
        latest_use = episode.requested[later] + episode.encoder_ms[later] * 25 / 1000
        future[key] = (observed[later], latest_use)
        data[key] = Episode(key, observed, episode.requested, episode.encoder_ms, input_features, episode.targets)

    notes, retrospective, queued, markers = [], {}, {}, []
    folds = partition(refs)
    for index, held in enumerate(folds):
        cal = folds[(index + 1) % len(folds)]
        train = sorted(set(refs) - set(cal) - set(held))
        heads = [fit(data, refs, train, channel, {}, {}, []) for channel in range(len(CHANNELS))]
        files, delayed = {}, {}
        for key in cal + held:
            episode = data[key]
            latest, ready = future[key]
            files[key], delayed[key] = {"id": key}, {"id": key}
            for channel, (coef, bias, _) in zip(CHANNELS, heads):
                score = expit(episode.features @ coef + bias)
                files[key][f"{channel}_points"] = [[int(o), int(o), float(value)] for o, value in zip(episode.observed, score)]
                delayed[key][f"{channel}_points"] = sorted(
                    ([int(o), float(t), float(value)] for o, t, value in zip(latest, ready, score)), key=lambda point: point[1]
                )
            if key in held:
                markers.append({"id": key, "annotated_t": episode.observed.tolist(), "newest_input_t": latest.tolist(),
                                "max_input_requested_complete_t": ready.tolist(),
                                "threat_scores": [p[-1] for p in files[key]["threat_points"]],
                                "loss_scores": [p[-1] for p in files[key]["loss_points"]]})
        calibration = calibrate({key: refs[key] for key in cal}, files)
        notes.append({"held_ids": held, "calibration_ids": cal, "fit_ids": train, "thresholds": calibration})
        for key in held:
            retrospective[key] = score_case(refs[key], files[key], calibration)
            queued[key] = score_case(refs[key], delayed[key], calibration)
        print(f"Centered annotation fold {index + 1}/5 evaluated", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    marker_path = args.output / "retrospective-markers.jsonl"
    with marker_path.open("x", encoding="utf-8") as file:
        for record in sorted(markers, key=lambda row: row["id"]):
            file.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    report = {"scope": "offline annotations only", "lookahead_target_steps": args.lookahead,
              "encoder_job": run["job"], "references_sha256": sha(args.references),
              "marker_sha256": sha(marker_path), "folds": notes, "retrospective": summarize(refs, retrospective),
              "if_wait_for_newest_used_observation": summarize(refs, queued), "subgroups": subgroups(refs, retrospective),
              "cases": retrospective, "arrived_cases": queued,
              "timing_diagnostic_after_waiting": predicted_intervention(refs, queued)["counts"]}
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(report["retrospective"]["joint_false_alarm"], report["timing_diagnostic_after_waiting"])


if __name__ == "__main__":
    main()

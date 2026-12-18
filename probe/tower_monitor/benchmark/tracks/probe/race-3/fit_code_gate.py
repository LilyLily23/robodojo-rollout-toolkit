#!/usr/bin/env python3
"""Reproduce the code monitor's layout-withheld trigger heads for live use."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TRACK = ROOT / "tracks/monitor/race-2"
PRIOR = ROOT / "development/race-2"
FILES = (PRIOR / "inputs/train.jsonl", PRIOR / "layout_splits.json", PRIOR / "development/references.jsonl")
sys.path.insert(0, str(TRACK))
from develop import TRAINERS, grouped_folds
from cache_features import meta_for, read_cache, source_paths
from features import FeatureStream, fuse
from fit import fit_head
from streams import read_inventory, read_jsonl, sha256, write_json


LEGACY_STREAMS_SHA = "9cb7a1c961bb057032228e4126394954e4e91dbfacea8fd605007768ce1cb9a5"


def read_original_cache(directory, manifest, layouts):
    current = meta_for(manifest, layouts)
    meta_path = directory / "cache-meta.json"
    recorded = json.loads(meta_path.read_text())
    if recorded == current:
        return read_cache(directory, manifest, layouts)[1]
    # Older timings are part of the original training request clock. The original video,
    # commands, state and timeline still have to match every stored feature file.
    current["source_sha256"]["benchmark/tracks/monitor/race-2/streams.py"] = LEGACY_STREAMS_SHA
    if recorded != current:
        raise ValueError("Unsupported code monitor cache identity")
    selected = read_inventory(manifest, layouts, "train")
    restored = {}
    for key, row in selected.items():
        with np.load(directory / f"{key}.npz", allow_pickle=False) as data:
            actual = {name: sha256(path) for name, path in source_paths(row).items()}
            if json.loads(str(data["inputs"])) != actual:
                raise ValueError(f"Historical cache source mismatch for {key}")
            restored[key] = {view: FeatureStream(data[f"{view}_observed"], data[f"{view}_available"],
                data[f"{view}_values"], json.loads(str(data[f"{view}_timing"]))) for view in ("robot", "head")}
    return restored


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    a = p.parse_args()
    if Path(__file__).resolve().parent not in a.output.resolve().parents:
        raise ValueError("Frozen gate cards must stay in race-3")
    manifest, splits, references = FILES
    cache = read_original_cache(a.cache, manifest, splits)
    refs = read_jsonl(references)
    expected = json.loads((TRACK / "release/grouped-development.json").read_text())
    score_path = TRACK / "release/development-scores/fused_hard.jsonl"
    scores = read_jsonl(score_path)
    assignment = grouped_folds(refs)
    if (expected["split"] != "train" or assignment != expected["layout_folds"] or
            not all(row["split"] == "train" for row in refs.values()) or cache.keys() != refs.keys() or refs.keys() != scores.keys()):
        raise ValueError("Frozen code-monitor split differs from authorized training layout assignment")
    fused = {key: {"fused": fuse(row["robot"], row["head"])} for key, row in cache.items()}
    view, projection, hard_focus, regularization = TRAINERS["fused_hard"]
    inputs = {str(path.relative_to(ROOT)): sha256(path) for path in (*FILES, score_path, TRACK / "release/grouped-development.json")}
    cards = {}
    for fold in expected["folds"]:
        i = fold["fold"]
        fitting = {key: row for key,row in refs.items() if assignment[key] != i}
        held = {key: row for key,row in refs.items() if assignment[key] == i}
        layouts = lambda data: {(row["selector"], row["layout"]) for row in data.values()}
        if (sorted(fitting) != fold["fitting_ids"] or sorted(held) != fold["holdout_ids"] or layouts(fitting) & layouts(held)):
            raise ValueError("Layout-wide code-monitor holdout changed")
        head = fit_head(fitting, fused, "threat", view, projection, regularization, 1, hard_focus)
        errors = []
        for key in held:
            recorded = np.array(scores[key]["threat_points"])
            candidate = head.score(fused[key]["fused"].values)
            errors.append(float(np.max(np.abs(candidate-recorded[:,2]))))
        largest = max(errors)
        if largest > 2e-6:
            raise ValueError(f"Updated head no longer reproduces the original OOF score: {largest}")
        cards[str(i)] = {"code_head": head.serialize(), "threshold": fold["cutoffs"]["fused_hard"]["threat"]["threshold"],
                         "train_layouts": sorted(layouts(fitting)), "held_layouts": sorted(layouts(held)),
                         "largest_oof_score_error": largest, "rules": {"triggers_per_segment":1,"triggers_per_rollout":3,
                         "min_segment_step":7, "max_q50_segment_step":44}}
        print(f"fold {i}: max original OOF score difference {largest:.3g}, {len(held)} held trajectories", flush=True)
    write_json(a.output, {"schema":"tower-race3-verified-code-gate/v1","sources_sha256":inputs,"cards":cards,
                          "feature_cache_sha256": sha256(a.cache / "cache-meta.json"), "case_assignment":assignment})


if __name__ == "__main__":
    main()

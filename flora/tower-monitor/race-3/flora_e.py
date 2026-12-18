#!/usr/bin/env python3
"""Compare retrospective FLORA Dense first abnormal frames with development evidence."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

from stage import VIEWS, load_index, sha

TASK = "Build a tower from blocks and flat boards, keeping the placed structure supported."


def rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def timelines(path):
    with path.open(encoding="utf-8", newline="") as source:
        data = list(csv.DictReader(source))
    if any(int(row["frame"]) != index for index, row in enumerate(data)):
        raise ValueError(f"Unexpected decoded frame numbers in {path}")
    return [int(row["control_step"]) for row in data]


def first(scores, maximum):
    return next((index for index, score in enumerate(scores) if score <= maximum), None)


def prior_user_rule(scores, fps):
    t3 = int(round(3 * fps))
    length = int(round(2 * fps)) + 1
    for start in range(min(t3, len(scores))):
        if len(scores) - start >= length and all(score == 1 for score in scores[start:start + length]):
            return start
    return next((index for index in range(t3, len(scores)) if scores[index] <= 2), None)


def observation_class(ref):
    if ref["target"] == "positive":
        return "timed_true_structure_loss" if ref["loss_window"] else "true_structure_loss_without_reliable_timing"
    if ref["target"] == "unknown":
        return "unresolved_or_partial"
    if "recovered_disturbance" in ref["risk_dispositions"]:
        return "recovered_disturbance_without_loss"
    if "near_miss" in ref["risk_dispositions"]:
        return "near_miss_without_loss"
    return "quiet_completed" if ref["success"] else "quiet_unfinished"


def join(row, ref, vector, step_at_frame, fps, legacy_id=None):
    if len(vector) != len(step_at_frame) or not vector or set(vector) - {1, 2, 3}:
        raise ValueError(f"Unexpected score/decoded length in {row['id']}")
    steps = {}
    for name, index in (("first_suboptimal_or_failure", first(vector, 2)), ("first_failure", first(vector, 1)),
                        ("prior_user_flora_only", prior_user_rule(vector, fps))):
        step = step_at_frame[index] if index is not None else None
        window = ref.get("threat_window")
        delay = step - ref["loss_step_bounds"][0] if step is not None and ref["loss_step_bounds"] else None
        status = "no_point" if index is None else "no_annotated_boundary"
        if step is not None and window:
            status = "before_visible_risk" if step < window[0] else "inside_threat" if step < window[1] else "after_loss_start"
        steps[name] = {"frame": index, "control_step": step, "lead_to_loss_steps": -delay if delay is not None else None,
                       "location": status}
    return {"id": row["id"], "round": row["round"], "class": observation_class(ref),
            "reference_loss_bounds": ref["loss_step_bounds"], "reference_threat": ref["threat_window"],
            "source": "byte_matched_archived_original" if legacy_id else "new_original_dense",
            "legacy_id": legacy_id, "num_frames": len(vector), "e": steps}


def archive_records(path, allowed):
    expected = {(f"clean{row['round']}", row["selector"], row["layout"]) for row in allowed if row["round"] < 3}
    records = {}
    for row in json.loads(path.read_text(encoding="utf-8"))["episodes"]:
        if row["task"] == "build_tower" and (key := (row["pass"], row["selector"], row["layout"])) in expected:
            if key in records:
                raise ValueError(f"Duplicate original FLORA key {key}")
            records[key] = row
    return records


def aggregate(episodes):
    result = {"classes": dict(Counter(row["class"] for row in episodes)), "methods": {}}
    for method in ("first_suboptimal_or_failure", "first_failure", "prior_user_flora_only"):
        subsets = {}
        for name in sorted(set(row["class"] for row in episodes)):
            values = [row["e"][method] for row in episodes if row["class"] == name]
            leads = [row["lead_to_loss_steps"] for row in values if row["lead_to_loss_steps"] is not None]
            subsets[name] = {"n": len(values), "with_candidate_e": sum(row["control_step"] is not None for row in values),
                             "locations": dict(Counter(row["location"] for row in values)),
                             "median_lead_to_loss_steps": median(leads) if leads else None}
        result["methods"][method] = subsets
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--archived-original", type=Path)
    sources.add_argument("--dense-jsonl", type=Path)
    args = parser.parse_args()
    approved = load_index(args.index, args.layout)
    index = rows(args.index)
    refs = {row["id"]: row for row in rows(args.references)}
    if refs.keys() != approved.keys() or any(row["split"] != "train" for row in refs.values()):
        raise ValueError("Development references and train media differ")
    omitted, cases = [], []
    if args.archived_original:
        original = archive_records(args.archived_original, index)
        for row in index:
            key = row["id"]
            if row["round"] > 2:
                continue
            cached = original.get((f"clean{row['round']}", row["selector"], row["layout"]))
            if cached is None:
                omitted.append({"id": key, "reason": "missing_original"})
                continue
            mismatched = []
            for view, current in zip(VIEWS, approved[key][1:]):
                scored = Path(cached[f"video_{view}"])
                if not scored.is_file() or sha(scored) != sha(current):
                    mismatched.append(view)
            if mismatched:
                omitted.append({"id": key, "reason": "different_encoded_media", "views": mismatched})
                continue
            vector = cached["frame_scores_raw"]
            cases.append(join(row, refs[key], vector, timelines(approved[key][0]), cached["fps"], cached["id"]))
        source = args.archived_original
    else:
        by_id = {row["id"]: row for row in rows(args.dense_jsonl)}
        if not by_id or not by_id.keys() <= approved.keys():
            raise ValueError("Dense output contains unknown development IDs")
        for row in index:
            key = row["id"]
            dense = by_id.get(key)
            if dense is None:
                omitted.append({"id": key, "reason": "no_dense_output"})
                continue
            if dense.get("invalid_clips"):
                omitted.append({"id": key, "reason": "invalid_dense_clips", "clips": dense["invalid_clips"]})
                continue
            cases.append(join(row, refs[key], dense["frame_scores"], timelines(approved[key][0]), dense["fps"]))
        source = args.dense_jsonl
    report = {"offline_lookahead": True, "source_sha256": sha(source), "index_sha256": sha(args.index),
              "references_sha256": sha(args.references), "included": len(cases), "omitted": omitted,
              "summary": aggregate(cases), "episodes": cases}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({"included": len(cases), "omitted": dict(Counter(row["reason"] for row in omitted)),
                      "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Tie completed FLORA Dense calls to exact input horizons, human boundaries and tested E."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from flora_e import first, rows, timelines
from stage import sha

PAIR_IDS = {"T-537EBB74", "T-63AB3B38"}


def verdict(step, window):
    return "before_visible_risk" if step < window[0] else "inside_threat" if step < window[1] else "after_loss_start"


def marker(ref, vector, valid, clip_indices, groups, windows, timeline, pair, maximum):
    index = first(np.where(valid, vector, 3).tolist(), maximum)
    if index is None:
        return {"control_step": None, "verified_absent": bool(valid.all())}
    step = timeline[index]
    clip_index, group = int(clip_indices[index]), int(groups[index])
    used = windows[clip_index]
    last_covered_group_input = max(used.frame_indices)
    earliest_frame_if_stitching = max(max(windows[int(idx)].frame_indices) for idx in np.unique(clip_indices[:index + 1]))
    exact = bool(valid[:index + 1].all())
    retained, lost = pair["short_hold_retained_at_tested_E"], pair["short_hold_loss_at_tested_E"]
    measured = "hold_retained" if step in retained else "hold_lost" if step in lost else "E_not_tested_in_short_hold"
    return {"first_frame": index, "control_step": step, "is_global_first": exact, "score": int(vector[index]),
            "location_vs_human_window": verdict(step, ref["threat_window"]), "tested_if_treated_as_E": measured,
            "steps_before_human_loss_lower_bound": ref["loss_step_bounds"][0] - step,
            "steps_before_latest_tested_short_hold_retaining": max(retained) - step,
            "contributing_clip": clip_index, "contributing_group": group,
            "last_frame_consumed_by_contributing_clip": last_covered_group_input,
            "last_control_step_consumed_by_contributing_clip": timeline[last_covered_group_input],
            "visual_lookahead_in_control_steps": timeline[last_covered_group_input] - step,
            "earliest_exact_stitching_observation_step": timeline[earliest_frame_if_stitching] if exact else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("snapshot", "bundle", "inference", "train_reference", "pair_scan", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.snapshot.resolve(strict=True)))
    from batch_utils import core

    checkpoint = sha(args.snapshot / "verified-sha256.json")
    source_jobs = args.bundle / "jobs.jsonl"
    jobs_stamp = sha(source_jobs)
    jobs = {row["id"]: row for row in rows(source_jobs) if row["id"] in PAIR_IDS}
    provenance = {row["id"]: row["media_sha256"] for row in json.loads((args.bundle / "input-provenance.json").read_text())["episodes"]}
    refs = {ref["id"]: ref for ref in rows(args.train_reference) if ref["id"] in PAIR_IDS and ref["split"] == "train"}
    pairs = json.loads(args.pair_scan.read_text())["fixed_schedule_failure_sources"]
    calls_file = args.inference / "calls.jsonl"
    calls = {}
    for call in rows(calls_file):
        key = (call["id"], call["clip"])
        if (key in calls or key[0] not in PAIR_IDS or "generation_job" not in call
                or call["weights_receipt_sha256"] != checkpoint or call["jobs_sha256"] != jobs_stamp):
            raise ValueError("Expected actual original-weight generations from the two approved source paths")
        calls[key] = call
    if set(jobs) != PAIR_IDS or refs.keys() != jobs.keys() or not calls:
        raise ValueError("Require exact development cases and actual requested inference")
    stitched = {row["id"]: row for row in rows(args.inference / "dense.jsonl")}
    episodes = []
    for key, job in jobs.items():
        media = [args.bundle / v for v in job["videos"]]
        if any(sha(path) != provenance[key][path.name] for path in media):
            raise ValueError(f"Original matched media changed for {key}")
        clock_file = args.bundle / "episodes" / key / "timeline.csv"
        timeline = timelines(clock_file)
        ref, pair = refs[key], pairs[key]
        if (pair["identity"] != {col: ref[col] for col in ("round", "layout", "selector", "split")}
                or pair["video_loss_bounds"] != ref["loss_step_bounds"]):
            raise ValueError(f"Reference and tested E do not describe the same source in {key}")
        collage = core.Collage(media)
        try:
            windows = core.dense_windows(collage.num_frames, collage.fps)
        finally:
            collage.release()
        if len(timeline) != collage.num_frames or max(timeline) != ref["steps"]:
            raise ValueError(f"Official video could not be tied to control step timestamps: {key}")
        answers, complete_calls = [], []
        for window in windows:
            call = calls.pop((key, window.index), None)
            if call is None:
                complete_calls.append({"clip": window.index, "status": "unobserved"})
                answers.append(core.parse_dense(""))
                continue
            if call["anchor_frame"] != window.anchor or tuple(call["frames"]) != window.frame_indices:
                raise ValueError(f"Original exact per-clip frame sequence changed in {key}/{window.index}")
            answer = core.parse_dense(call["text"])
            if answer.valid != call["validated"]:
                raise ValueError("Fresh official parser disagrees with the inference receipt")
            complete_calls.append({"clip": window.index, "status": "valid" if answer.valid else "invalid_original_parser",
                                   "input_tokens": call["input_tokens"], "output_tokens": call["output_tokens"],
                                   "generation_ms": call["generation_ms"], "sampling_ended_at_step": timeline[max(window.frame_indices)],
                                   "parser_error": answer.error})
            answers.append(answer)
        output, origin, groups = core.stitch_dense(windows, answers, len(timeline))
        if key in stitched and output.tolist() != stitched[key]["frame_scores"]:
            raise ValueError(f"Independent official stitching disagrees for {key}")
        valid = np.asarray([answer.valid for answer in answers])[origin]
        episodes.append({"id": key, "identity": pair["identity"], "human_threat_window": ref["threat_window"],
                         "human_loss_bounds": ref["loss_step_bounds"], "control_clock_sha256": sha(clock_file),
                         "clip_status": dict(Counter(row["status"] for row in complete_calls)), "clips": complete_calls,
                         "frames_with_valid_score": int(valid.sum()), "frame_count": len(timeline),
                         "first_suboptimal_or_failure": marker(ref, output, valid, origin, groups, windows, timeline, pair, 2),
                         "first_failure": marker(ref, output, valid, origin, groups, windows, timeline, pair, 1)})
    if calls:
        raise ValueError("The generation receipt contains unexpected clip indices")
    report = {"mode": "original FLORA Dense retrospective with full contributing clip before a score is available",
              "input_jobs_sha256": jobs_stamp, "checkpoint_receipt_sha256": checkpoint, "generation_receipt_sha256": sha(calls_file),
              "pair_evidence_sha256": sha(args.pair_scan), "episodes": episodes}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    for row in episodes:
        print(row["id"], row["clip_status"], (row["first_suboptimal_or_failure"], row["first_failure"]))


if __name__ == "__main__":
    main()

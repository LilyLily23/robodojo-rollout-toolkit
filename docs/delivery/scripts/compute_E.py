#!/usr/bin/env python3
"""Recompute the historical FLORA index from the packaged score records and episodes.

    1 switch_frame = max(0, E_frame - 25)
    2 E_flora: first 3 s (75 f) only accept a failure run starting there with >2 s (>50 f)
      of consecutive score<=1; after 3 s the first score<=2 is accepted
    3 E_drop : first step of the simulator score_curve lower than the previous point,
      frame = round(step * num_frames / steps)
    4 E_frame = min(E_flora, E_drop)

For historical-only rows the shipped reference supplies the original E_drop and
rollout_success. It identifies the scored recording without linking unrelated media.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
GENERATED = "2026-11-13"
PASS_DIRS = {"clean1": "farm_clean_r1", "clean2": "farm_clean_r2"}

BUDGET = {
    "pour_liquid_into_cup": 400,
    "put_bottles_into_dustbin": 700,
    "build_tower": 1050,
    "make_kong": 600,
    "fold_clothes": 500,
    "stack_bowls": 800,
}
BUCKET_KEYS = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
CAMS = ("head", "left_wrist", "right_wrist")


def e_flora_user_rule(scores, fps):
    """USER RULE, verbatim (identical to rescore_stitch.e_baseline)."""
    n = len(scores)
    t3 = int(round(3 * fps))
    need_open = int(round(2 * fps)) + 1          # > 2 s  ==  > 50 frames
    for i in range(min(t3, n)):
        if scores[i] <= 1:
            j = i
            while j < n and scores[j] <= 1:
                j += 1
            if j - i >= need_open:
                return i
    for i in range(t3, n):
        if scores[i] <= 2:
            return i
    return None


def first_drop_step(curve):
    prev = None
    for step, value in curve:
        if value is None:
            continue
        if prev is not None and value < prev:
            return step
        prev = value
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PACKAGE / "data",
                        help="directory containing both farm_clean trees")
    parser.add_argument("--scores", type=Path, default=PACKAGE / "flora_raw_v3.jsonl",
                        help="archived FLORA raw scores in JSONL format")
    parser.add_argument("--reference", type=Path, default=PACKAGE / "flora_web_v3.json",
                        help="published index retaining non-reproducible archive-only fields")
    parser.add_argument("--output", type=Path, required=True,
                        help="write the rebuilt index to this separate path")
    args = parser.parse_args()
    if args.output.resolve() in {args.scores.resolve(), args.reference.resolve()}:
        parser.error("--output must differ from --scores and --reference")

    rescored = {}
    with args.scores.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            eid = record["id"]
            if eid in rescored:
                raise ValueError(f"Duplicate score record {eid}")
            rescored[eid] = record
    with args.reference.open(encoding="utf-8") as handle:
        reference = json.load(handle)
    archive_only = {e["id"]: e for e in reference["episodes"]
                    if e.get("media_alignment") == "historical_only"}

    episodes = []
    for eid in sorted(rescored):
        rec = rescored[eid]
        head, tail = eid.rsplit("_s", 1)
        sel, lay = tail.split("_l")
        ps, task = head.split("_", 1)
        sel, lay = int(sel), int(lay)
        cell = Path(PASS_DIRS[ps], task, f"selector{sel}", f"layout{lay}")
        num_frames = int(rec["num_frames"])
        fps = float(rec["fps"])
        fixed = [int(v) for v in rec["frame_scores"]]
        raw = [int(v) for v in rec["frame_scores_orig"]]
        assert len(fixed) == num_frames and len(raw) == num_frames, (eid, len(fixed), num_frames)

        task_L = BUDGET[task]
        if eid in archive_only:
            rollout_success = archive_only[eid]["rollout_success"]
            e_drop = archive_only[eid]["E_drop"]
            videos = dict.fromkeys(CAMS)
        else:
            with (args.root / cell / "episode.json").open(encoding="utf-8") as handle:
                meta = json.load(handle)
            if (meta["task"], meta["selector"], meta["layout"]) != (task, sel, lay):
                raise ValueError(f"Episode metadata does not match {eid}")
            rollout_success = meta["success"]
            step = first_drop_step(meta["score_curve"])
            e_drop = round(step * num_frames / meta["steps"]) if step is not None else None
            suffix = "success" if rollout_success else "fail"
            videos = {}
            for cam in CAMS:
                video = cell / f"rollout_cam_{cam}_{suffix}.mp4"
                if not (args.root / video).is_file():
                    raise FileNotFoundError(args.root / video)
                videos[cam] = (Path("data") / video).as_posix()

        e_flora = e_flora_user_rule(fixed, fps)
        e_flora_raw = e_flora_user_rule(raw, fps)
        cand = [x for x in (e_flora, e_drop) if x is not None]
        e_frame = min(cand) if cand else None
        if e_flora is not None and e_drop is not None:
            source = "both"
        elif e_flora is not None:
            source = "flora"
        elif e_drop is not None:
            source = "drop"
        else:
            source = "none"
        switch = max(0, e_frame - 25) if e_frame is not None else None

        counts = Counter(fixed)
        episode = {
            "id": eid,
            "pass": ps,
            "task": task,
            "selector": sel,
            "layout": lay,
            "num_frames": num_frames,
            "fps": fps,
            "mean_score": round(sum(fixed) / num_frames, 4),
            "worst_score": int(min(fixed)),
            "frac_failure": round(counts.get(1, 0) / num_frames, 4),
            "E_frame": e_frame,
            "E_over_L": round(e_frame / task_L, 6) if e_frame is not None else None,
            "E_flora": e_flora,
            "E_drop": e_drop,
            "E_source": source,
            "switch_frame": switch,
            "switch_over_L": round(switch / task_L, 6) if switch is not None else None,
            "task_L": task_L,
            "frame_scores": fixed,
            "frame_scores_raw": raw,
            "stitch_fixed": True,
            "frames_changed": int(sum(1 for a, b in zip(raw, fixed) if a != b)),
            "E_frame_flora_only": e_flora_raw,
            "rollout_success": rollout_success,
            "video_head": videos["head"],
            "video_left_wrist": videos["left_wrist"],
            "video_right_wrist": videos["right_wrist"],
        }
        if eid in archive_only:
            episode["media_alignment"] = "historical_only"
        episodes.append(episode)

    def task_stats():
        table = {}
        for task in sorted({e["task"] for e in episodes}):
            sel = [e for e in episodes if e["task"] == task]
            with_e = [e for e in sel if e["E_frame"] is not None]
            buckets = {k: 0 for k in BUCKET_KEYS}
            for e in with_e:
                buckets[BUCKET_KEYS[min(4, int(e["E_frame"] / e["task_L"] * 5))]] += 1
            table[task] = {
                "total": len(sel),
                "with_E": len(with_e),
                "mean_score": round(sum(e["mean_score"] for e in sel) / len(sel), 3),
                "E_buckets": buckets,
            }
        return table

    stats = {
        "total": len(episodes),
        "with_E": sum(1 for e in episodes if e["E_frame"] is not None),
        "criterion": ("用户原始E规则: 前3s需连续>2s failure · 3s后首个<=2 · E=min(flora,drop) · "
                      "switch=E-25; frame_scores 已过 rescore_stitch(--method tail) 拼接修复"),
        "by_pass": dict(Counter(e["pass"] for e in episodes)),
        "E_source": dict(Counter(e["E_source"] for e in episodes)),
        "by_task": task_stats(),
    }
    rebuilt = {"generated": GENERATED, "stats": stats, "episodes": episodes}
    if rebuilt != reference:
        expected = {e["id"]: e for e in reference["episodes"]}
        actual = {e["id"]: e for e in episodes}
        differences = sorted(eid for eid in expected.keys() | actual.keys()
                             if expected.get(eid) != actual.get(eid))
        raise ValueError(f"Rebuilt index differs from the shipped reference: "
                         f"{len(differences)} episodes differ; examples: {differences[:5]}")

    # ---------------------------------------------------------------- audit
    total = len(episodes)
    assert total == stats["total"]
    assert stats["with_E"] == sum(1 for e in episodes if e["E_frame"] is not None)
    assert not [e for e in episodes if e["frames_changed"] > 0 and e["frame_scores"] == e["frame_scores_raw"]]
    assert all(e["E_frame"] is None or e["E_frame"] <= e["num_frames"] for e in episodes)
    assert all(e["switch_frame"] is None or e["switch_frame"] == max(0, (e["E_frame"] or 0) - 25) for e in episodes)
    ids = [e["id"] for e in episodes]
    assert len(set(ids)) == len(ids)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(rebuilt, handle, ensure_ascii=False)

    flips = sum(sum(1 for a, b in zip(e["frame_scores"], e["frame_scores"][1:]) if a != b) for e in episodes)
    flips_raw = sum(sum(1 for a, b in zip(e["frame_scores_raw"], e["frame_scores_raw"][1:]) if a != b) for e in episodes)
    frames = sum(e["num_frames"] for e in episodes)
    changed = sum(e["frames_changed"] for e in episodes)
    minutes = sum(e["num_frames"] / e["fps"] / 60.0 for e in episodes)

    print(json.dumps(stats, indent=1, ensure_ascii=False))
    print("\nAUDIT")
    print("  total episodes        : %d" % total)
    print("  with_E                : %d (%.1f%%)" % (stats["with_E"], 100.0 * stats["with_E"] / total))
    print("  by_pass               : %s" % stats["by_pass"])
    print("  E_source              : %s" % stats["E_source"])
    print("  flips raw -> fixed    : %d -> %d  (%.2f -> %.2f per minute; %.1f -> %.1f per episode)"
          % (flips_raw, flips, flips_raw / minutes, flips / minutes, flips_raw / total, flips / total))
    print("  frames / changed      : %d / %d (%.2f%%)" % (frames, changed, 100.0 * changed / frames))
    print("  eps with changes      : %d" % sum(1 for e in episodes if e["frames_changed"] > 0))
    print("  E_frame<=num_frames   : OK    switch==max(0,E-25): OK")
    print("  index                 : %s (%d bytes)" % (args.output, args.output.stat().st_size))


if __name__ == "__main__":
    main()

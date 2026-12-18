#!/usr/bin/env python3
"""Audit the original farm_clean_r1/r2 trees against the shipped FLORA index.

--sample N limits frame-count checks; the file and metadata checks still cover
all cells. The two archive-only records retain scores without video links.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[1]
TASK_LAYOUTS = {"build_tower": 55, "fold_clothes": 55, "make_kong": 65,
                "pour_liquid_into_cup": 55, "put_bottles_into_dustbin": 55,
                "stack_bowls": 55}
PASSES = {"clean1": "farm_clean_r1", "clean2": "farm_clean_r2"}
CAMERAS = ("head", "left_wrist", "right_wrist")
EXPECTED_UNSCORED = {
    "clean1_fold_clothes_s0_l4", "clean1_make_kong_s0_l10",
    "clean1_pour_liquid_into_cup_s2_l21", "clean2_build_tower_s2_l35",
    "clean2_make_kong_s0_l52", "clean2_put_bottles_into_dustbin_s0_l16",
}
ARCHIVE_ONLY = {"clean1_put_bottles_into_dustbin_s0_l44", "clean1_put_bottles_into_dustbin_s2_l54"}


def expected_cells():
    for pass_name, directory in PASSES.items():
        for task, layouts in TASK_LAYOUTS.items():
            for selector in range(3):
                for layout in range(layouts):
                    cell_id = f"{pass_name}_{task}_s{selector}_l{layout}"
                    yield cell_id, Path(directory, task, f"selector{selector}", f"layout{layout}")


def ffprobe_frames(path: Path) -> int:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True, timeout=120)
    if result.stderr.strip():
        raise ValueError(result.stderr.strip())
    return int(result.stdout.strip())


def camera_checker(disabled):
    if disabled:
        print("[WARN] Frame-count checks disabled by --no-ffprobe")
        return None
    if shutil.which("ffprobe"):
        return ffprobe_frames
    try:
        import av
    except ImportError:
        print("[WARN] Install ffprobe or PyAV to verify frame counts")
        return None

    def av_frames(path: Path) -> int:
        with av.open(str(path)) as video:
            return sum(1 for _ in video.decode(video=0))

    print("[INFO] Using PyAV to count frames")
    return av_frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PACKAGE / "data",
                        help="directory holding farm_clean_r1 and farm_clean_r2")
    parser.add_argument("--web", type=Path, default=PACKAGE / "flora_web_v3.json",
                        help="FLORA index to audit")
    parser.add_argument("--sample", default=0, type=int,
                        help="count frames for N deterministic sample cells (0 = all)")
    parser.add_argument("--no-ffprobe", action="store_true", help="skip video frame counting")
    parser.add_argument("--allow-partial", action="store_true",
                        help="allow missing cells and report complete historical alternate video triples")
    args = parser.parse_args()
    if args.sample < 0:
        parser.error("--sample cannot be negative")

    errors = []
    cells = dict(expected_cells())
    with args.web.open(encoding="utf-8") as handle:
        rows = json.load(handle)["episodes"]
    scores = {row["id"]: row for row in rows}
    if len(rows) != len(scores) or set(scores) != cells.keys() - EXPECTED_UNSCORED:
        errors.append("FLORA ID set differs from the 2034 scored cells")
    marked = {row["id"] for row in rows if row.get("media_alignment") == "historical_only"}
    if marked != ARCHIVE_ONLY:
        errors.append(f"Unexpected historical-only ID set: {sorted(marked)}")

    for row in rows:
        eid = row["id"]
        if eid not in cells:
            continue
        suffix = "success" if row["rollout_success"] else "fail"
        for cam in CAMERAS:
            expected = (Path("data") / cells[eid] / f"rollout_cam_{cam}_{suffix}.mp4").as_posix()
            if row[f"video_{cam}"] != (None if eid in ARCHIVE_ONLY else expected):
                errors.append(f"{eid}: invalid FLORA {cam} video reference")
        e_frame = row["E_frame"]
        if row["switch_frame"] != (max(0, e_frame - 25) if e_frame is not None else None):
            errors.append(f"{eid}: invalid switch_frame")
        if (len(row["frame_scores"]) != row["num_frames"]
                or len(row["frame_scores_raw"]) != row["num_frames"] or not row["stitch_fixed"]):
            errors.append(f"{eid}: invalid score length or stitch flag")

    expected_dirs = set(cells.values())
    disk = {path.parent.relative_to(args.root) for dirname in PASSES.values()
            for path in (args.root / dirname).glob("*/selector*/layout*/episode.json")}
    if not disk:
        errors.append(f"No farm episodes in {args.root}")
    if disk - expected_dirs:
        errors.append(f"Unexpected cell directories: {sorted(disk - expected_dirs)[:5]}")
    if not args.allow_partial and disk != expected_dirs:
        errors.append(f"Expected {len(cells)} cells, found {len(disk)}")

    counts = Counter()
    media = {}
    for eid, cell in cells.items():
        if cell not in disk:
            continue
        counts[cell.parts[0]] += 1
        directory = args.root / cell
        for filename in ("objstate.npz", "traj.npz"):
            if not (directory / filename).is_file():
                errors.append(f"{eid}: missing {filename}")
        with (directory / "episode.json").open(encoding="utf-8") as handle:
            meta = json.load(handle)
        expected_metadata = (cell.parts[1], int(cell.parts[2][8:]), int(cell.parts[3][6:]))
        if (meta["task"], meta["selector"], meta["layout"]) != expected_metadata:
            errors.append(f"{eid}: episode metadata does not match its directory")
        suffix = "success" if meta["success"] else "fail"
        filenames = tuple(f"rollout_cam_{cam}_{suffix}.mp4" for cam in CAMERAS)
        actual = {path.name for path in directory.glob("*.mp4") if path.is_file()}
        extras = actual - set(filenames)
        alternate = "fail" if meta["success"] else "success"
        alternate_files = {f"rollout_cam_{cam}_{alternate}.mp4" for cam in CAMERAS}
        if set(filenames) - actual or (extras and not (args.allow_partial and extras == alternate_files)):
            errors.append(f"{eid}: expected one {suffix} video per camera, found {sorted(actual)}")
            continue
        if extras:
            print(f"[WARN] {eid}: skipped a complete alternate video triple in the partial mirror")
        score = scores.get(eid)
        if score is not None and eid not in ARCHIVE_ONLY and meta["success"] != score["rollout_success"]:
            errors.append(f"{eid}: original rollout outcome differs from FLORA")
        media[eid] = tuple(directory / name for name in filenames)

    get_frames = camera_checker(args.no_ffprobe)
    if get_frames:
        selection = list(media)
        if args.sample and args.sample < len(selection):
            selection = random.Random(0).sample(selection, args.sample)
        for eid in selection:
            try:
                counts_by_camera = [get_frames(path) for path in media[eid]]
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                errors.append(f"{eid}: could not count frames: {exc}")
                continue
            if len(set(counts_by_camera)) != 1 or counts_by_camera[0] <= 0:
                errors.append(f"{eid}: invalid or unequal camera counts: {counts_by_camera}")
            score = scores.get(eid)
            if score is not None and eid not in ARCHIVE_ONLY and counts_by_camera[0] != score["num_frames"]:
                errors.append(f"{eid}: camera count {counts_by_camera[0]} differs from FLORA {score['num_frames']}")
        print(f"Checked frame counts for {len(selection)} cells")

    print(f"Disk cells: {dict(counts)} ({len(disk)} total), {len(media) * len(CAMERAS)} selected videos")
    print(f"FLORA records: {len(rows)} total, {len(marked)} historical-only")
    for error in errors[:30]:
        print(f"[FAIL] {error}", file=sys.stderr)
    print(f"RESULT: {len(errors)} failures" if errors else "RESULT: ALL REQUESTED CHECKS PASS")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())

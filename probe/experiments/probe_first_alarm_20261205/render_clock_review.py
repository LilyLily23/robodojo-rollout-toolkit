"""Extract synchronized views and exact head-frame indices for a small audit."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from benchmark import ROOT, read_json, write_json

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
WIDTH, HEIGHT = 175, 105


def image_frame(video, frame):
    video.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
    ok, frame_image = video.read()
    if not ok:
        raise ValueError(f"Video missing frame {frame}")
    return Image.fromarray(cv2.cvtColor(frame_image, cv2.COLOR_BGR2RGB)).resize((WIDTH, HEIGHT))


def table(rows, cameras, output, title):
    cols = max(map(len, rows))
    page = Image.new("RGB", (cols * WIDTH, 22 + len(rows) * (HEIGHT + 22)), "#f3f5f8")
    pen = ImageDraw.Draw(page)
    pen.text((7, 4), title, fill="#111827")
    for i, (frame_rows, stream) in enumerate(zip(rows, cameras, strict=True)):
        for j, (frame, label) in enumerate(frame_rows):
            x = j * WIDTH
            y = 22 + i * (HEIGHT + 22)
            page.paste(image_frame(stream, frame), (x, y))
            pen.text((x + 5, y + HEIGHT + 4), label, fill="#111827")
    page.save(output)


def analyze(row, folder):
    with (folder / "probe/alignment.jsonl").open() as source:
        queries = list(map(json.loads, source))
    ticks = [q["control_step"] for q in queries]
    clocks = [q["video_frames"]["cam_head"]["frame_idx"] for q in queries]
    lookup = dict(zip(ticks, clocks, strict=True))
    video = [cv2.VideoCapture(str(next(folder.glob(f"rollout_{camera}_*.mp4")))) for camera in CAMERAS]
    size = int(video[0].get(cv2.CAP_PROP_FRAME_COUNT))
    def as_control(frame):
        return frame - bisect_right(clocks, frame) + 1

    def as_frame(tick):
        if tick in lookup:
            return lookup[tick]
        lo = max(0, tick - 1)
        hi = min(size, tick + len(ticks) + 1)
        index = bisect_left(range(lo, hi), tick, key=as_control)
        return min(size - 1, lo + index)

    start = row["dense_alarm"] if row["dense_alarm"] is not None else row["boundary_alarm"]
    near_events = sorted(row["events"], key=lambda e: abs(e["a"] - start))
    anchor = near_events[0]["a"] if near_events else start
    proposed = [max(0, min(as_control(size - 1), anchor + d)) for d in (-25, -10, 0, 10, 25)]
    proposed.extend(i for i in (row["dense_alarm"], row["boundary_alarm"]) if i is not None)
    local = [(as_frame(t), str(t)) for t in sorted(set(proposed))]
    full = np.linspace(0, size - 1, 12, dtype=int).tolist()
    overview = [[(f, f"frame {f} · step {as_control(f)}") for f in full[s:s + 4]] for s in (0, 4, 8)]
    table(overview, [video[0]] * 3, folder / "overview.png", row["case"])
    dense = [[(idx, f"{t} / {cam.removeprefix('cam_')}") for idx, t in local] for cam in CAMERAS]
    timeline = f"state-rule A {near_events[0]['a'] if near_events else '-'}"
    description = (f"examined query {row['dense_alarm']}" if "inspection_trace" in row else
                   f"dense {row['dense_alarm']} · boundary {row['boundary_alarm']}")
    table(dense, video, folder / "three_view.png", f"{timeline} · {description}")
    for stream in video:
        stream.release()
    return {"case": row["case"], "head_frames_for_overview": full,
            "dense_head_frames": [i for i, _ in local], "dense_control_steps": [int(t) for _, t in local]}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "clock_visual_review")
    cli.add_argument("--plan", type=Path, default=ROOT / "clock_visual_review_plan.json")
    args = cli.parse_args()
    base = args.root
    queue = read_json(args.plan)["selected"]
    output = [analyze(row, base / ("d_" + row["case"].replace("/", "__"))) for row in queue]
    write_json(base / "extracted_frame_index.json", output)

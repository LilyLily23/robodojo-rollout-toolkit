#!/usr/bin/env python3
"""Make a control-step-aligned head-view clip from validated simulator video."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path

import av
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def clock(folder, audit):
    timeline = folder / "control-frames.csv"
    n = audit["steps"]
    if timeline.is_file():
        with timeline.open(newline="") as src:
            rows = list(csv.DictReader(src))
        frames = {int(row["control_step"]): int(row["frame"]) for row in rows if row["capture"] != "query_repeat"}
        assert set(frames) == set(range(n+1)), "Frame timeline misses a control observation"
        return frames, len(rows)
    repeats = {rpc["observed_at"] for rpc in audit["query_summaries"] if rpc["query"]["stream"] == "drive" and rpc["observed_at"]>0}
    index = 0
    mapping = {0:0}
    for q in range(1,n+1):
        index += 1
        mapping[q] = index
        if q in repeats:
            index += 1
    return mapping,index+1


def branch(path, first, last, width):
    data = json.loads((path/"live-audit.json").read_text())
    movie, = path.glob("rollout_cam_head_*.mp4")
    mapping, expected = clock(path,data)
    wanted = {frame:q for q,frame in mapping.items() if first <= q <= last}
    panel = {}
    with av.open(str(movie)) as source:
        stream = source.streams.video[0]
        if stream.frames != expected or stream.average_rate != 25:
            raise ValueError(f"Unverified media timing: {movie}")
        for i, frame in enumerate(source.decode(stream)):
            if not wanted or i>max(wanted):
                break
            if i not in wanted:
                continue
            if frame.pts*frame.time_base != Fraction(i,25):
                raise ValueError(f"Decoded frame {i} disagrees with frame timeline")
            panel[wanted[i]] = cv2.resize(frame.to_ndarray(format="bgr24"),(width,3*width//4),interpolation=cv2.INTER_AREA)
    if len(panel) != len(wanted):
        raise ValueError(f"Missing frames in {movie}")
    return data, panel


def write_movie(out, branches, first, last, width, fps):
    root = Path(__file__).resolve().parent
    if not out.resolve().is_relative_to(root) or out.exists():
        raise ValueError("Use a new review clip within race-3")
    width_total = width*len(branches)
    height = 3*width//4+52
    with av.open(str(out), mode="w") as dst:
        stream = dst.add_stream("libx264", rate=fps)
        stream.width,stream.height=width_total,height
        stream.pix_fmt="yuv420p"
        stream.options={"crf":"21", "preset":"medium"}
        for q in range(first,last+1):
            row = np.full((height,width_total,3),(38,29,20),dtype=np.uint8)
            for i,(header, frames) in enumerate(branches):
                x=i*width
                if q in frames:
                    row[52:,x:x+width]=frames[q]
                else:
                    cv2.putText(row,f"Ended at {header['steps']}",(x+16,110),FONT,.6,(224,231,235),1,cv2.LINE_AA)
                name=header['mode']
                if header.get("first_changed_command_step") is not None and q>=header["first_changed_command_step"]:
                    name=f"{name} changed at {header['first_changed_command_step']}"
                cv2.putText(row,name,(x+11,20),FONT,.44,(239,237,227),1,cv2.LINE_AA)
                cv2.putText(row,f"step {q} | terminal {header['real_verdict']['verdict']}",(x+11,39),FONT,.43,(171,202,215),1,cv2.LINE_AA)
            frame=av.VideoFrame.from_ndarray(row, format="bgr24")
            for packet in stream.encode(frame):
                dst.mux(packet)
        for packet in stream.encode():
            dst.mux(packet)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--branches",type=Path,nargs="+",required=True)
    p.add_argument("--first",type=int,required=True)
    p.add_argument("--last",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--fps",type=int,default=20)
    a=p.parse_args()
    if not 0 <= a.first < a.last <= 1200:
        raise ValueError("Invalid control-step crop")
    width=320
    write_movie(a.output,[branch(d,a.first,a.last,width) for d in a.branches],a.first,a.last,width,a.fps)
    print(f"{a.output}: {a.last-a.first+1} control step aligned frames, {len(a.branches)} views")


if __name__ == "__main__":
    main()

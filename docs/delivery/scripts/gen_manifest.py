#!/usr/bin/env python3
"""gen_manifest.py -- regenerate MANIFEST.tsv from flora_web_v3.json.

Columns (tab separated, one row per episode, 2034 rows + header):
  id  pass  task  selector  layout  rollout_success  E_frame  switch_frame
  task_L  num_frames  video_head  media_alignment

rollout_success is written as true/false (same as the JSON), so the column
sorts/filters the same way as the source. E_frame / switch_frame are empty
when null (194 episodes have no detected failure). Historical-only rows
retain their scores and have an empty video_head.
"""
import argparse
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
COLS = ["id", "pass", "task", "selector", "layout", "rollout_success",
        "E_frame", "switch_frame", "task_L", "num_frames", "video_head",
        "media_alignment"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, nargs="?", default=PACKAGE / "flora_web_v3.json")
    parser.add_argument("out", type=Path, nargs="?", default=PACKAGE / "MANIFEST.tsv")
    args = parser.parse_args()
    if args.src.resolve() == args.out.resolve():
        parser.error("output must differ from the source index")
    with args.src.open(encoding="utf-8") as handle:
        eps = json.load(handle)["episodes"]
    with args.out.open("w", encoding="utf-8") as f:
        f.write("\t".join(COLS) + "\n")
        for e in eps:
            row = []
            for c in COLS:
                v = e.get(c, "aligned" if c == "media_alignment" else None)
                if isinstance(v, bool):
                    v = "true" if v else "false"
                row.append("" if v is None else str(v))
            f.write("\t".join(row) + "\n")
    print(f"{args.out}: {len(eps)} rows + header")


if __name__ == "__main__":
    main()

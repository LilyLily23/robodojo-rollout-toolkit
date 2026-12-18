#!/usr/bin/env python3
"""Make a portable neutral FLORA Dense job bundle with media fingerprints."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from flora_e import TASK
from stage import VIEWS, load_index, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_index", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ids", nargs="+", required=True)
    args = parser.parse_args()
    approved = load_index(args.train_index, args.layouts)
    if len(set(args.ids)) != len(args.ids) or not set(args.ids) <= approved.keys():
        parser.error("Select unique IDs from the approved developing layouts")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {"train_index_sha256": sha(args.train_index), "layout_sha256": sha(args.layouts), "episodes": []}
    with (args.output / "jobs.jsonl").open("x", encoding="utf-8") as writer:
        for key in args.ids:
            paths = approved[key]
            directory = Path("episodes", key)
            (args.output / directory).mkdir(parents=True)
            fingerprints = {}
            for path in paths:
                target = args.output / directory / path.name
                shutil.copyfile(path, target)
                fingerprints[path.name] = sha(target)
            writer.write(json.dumps({"id": key, "task": TASK, "videos": [str(directory / f"{view}.mp4") for view in VIEWS]}) + "\n")
            metadata["episodes"].append({"id": key, "media_sha256": fingerprints})
    (args.output / "input-provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared {len(args.ids)} approved byte-identical offline Dense jobs")


if __name__ == "__main__":
    main()

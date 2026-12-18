#!/usr/bin/env python3
"""Stage synchronized head and wrist video for the approved train layouts."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from hashlib import sha256
from pathlib import Path

VIEWS = ("left_wrist", "head", "right_wrist")


def sha(path):
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_index(index, layout_file):
    splits = json.loads(layout_file.read_text(encoding="utf-8"))["selectors"]
    result = {}
    with index.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            key = row["id"]
            if (row["split"] != "train" or row["layout"] not in splits[str(row["selector"])]["train"]
                    or key in result or not re.fullmatch(r"T-[0-9A-F]{8}", key)):
                raise ValueError(f"Unexpected nontrain or duplicate {key}")
            timeline = Path(row["timeline_csv"]).resolve(strict=True)
            paths = (timeline, *(Path(row["videos"][view]).resolve(strict=True) for view in VIEWS))
            names = ["timeline.csv", *(f"{view}.mp4" for view in VIEWS)]
            if any(path.name != name or path.parent != timeline.parent or not path.is_file()
                   for path, name in zip(paths, names)) or timeline.parent.name != key:
                raise ValueError(f"Anonymous media paths do not match {key}")
            result[key] = paths
    if not result:
        raise ValueError("Expected at least one train episode")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    entries = load_index(args.index, args.layouts)
    args.output.mkdir(parents=True, exist_ok=False)
    episodes, hashes = [], {}
    for key, paths in sorted(entries.items()):
        path = Path("episodes", key)
        directory = args.output / path
        directory.mkdir(parents=True)
        episodes.append({"id": key, "directory": path.as_posix()})
        hashes[key] = {}
        for source in paths:
            destination = directory / source.name
            shutil.copyfile(source, destination)
            hashes[key][source.name] = sha(destination)
    manifest = {"schema_version": "tower-blind-corpus/v1", "episodes": episodes}
    provenance = {"input_index_sha256": sha(args.index), "layout_splits_sha256": sha(args.layouts), "media_sha256": hashes}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"{len(episodes)} approved train layouts staged to {args.output}")


if __name__ == "__main__":
    main()

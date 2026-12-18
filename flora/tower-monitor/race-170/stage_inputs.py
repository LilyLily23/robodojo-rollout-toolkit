#!/usr/bin/env python3
"""Stage only anonymous head-camera media from a common benchmark input index."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from hashlib import file_digest
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def stage(index: Path, output: Path, split: str) -> None:
    entries = {}
    for line in index.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["id"]
        if not re.fullmatch(r"T-[0-9A-F]{8}", key) or key in entries or row["split"] != split:
            raise ValueError(f"Invalid, duplicate, or non-{split} indexed episode: {key}")
        timeline = Path(row["timeline_csv"]).resolve(strict=True)
        video = Path(row["head_video"]).resolve(strict=True)
        if (
            not timeline.is_file() or not video.is_file() or timeline.name != "timeline.csv"
            or video.name != "head.mp4" or video.parent != timeline.parent or video.parent.name != key
            or video != Path(row["videos"]["head"]).resolve(strict=True)
        ):
            raise ValueError(f"Indexed media disagree for {key}")
        entries[key] = (timeline, video)
    if not entries:
        raise ValueError(f"Empty model input index: {index}")
    output.mkdir(parents=True, exist_ok=False)
    episodes, fingerprints = [], {}
    for key, sources in sorted(entries.items()):
        relative = Path("episodes", key)
        directory = output / relative
        directory.mkdir(parents=True)
        episodes.append({"id": key, "directory": relative.as_posix()})
        fingerprints[key] = {}
        for source in sources:
            destination = directory / source.name
            shutil.copyfile(source, destination)
            fingerprints[key][source.name] = sha256(destination)
    manifest = {"schema_version": "tower-blind-corpus/v1", "episodes": episodes}
    provenance = {"input_index_sha256": sha256(index), "split": split, "media_sha256": fingerprints}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"{len(episodes)} head-camera episodes staged in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("train", "cal", "blind"), default="train")
    args = parser.parse_args()
    stage(args.index, args.output, args.split)


if __name__ == "__main__":
    main()

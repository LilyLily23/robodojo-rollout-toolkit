#!/usr/bin/env python3
"""Stage only neutral camera payloads and duration fields for frozen DINOv2 replay."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from hashlib import sha256
from pathlib import Path

from stage import VIEWS, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    inventory = {}
    for path in args.inputs:
        with path.open(encoding="utf-8") as file:
            for line in file:
                value = json.loads(line)
                key = value["id"]
                if not re.fullmatch(r"(?:T-[0-9A-F]{8}|U-[0-9A-F]{12})", key) or key in inventory:
                    raise ValueError("Inference index contains a duplicate or nonneutral ID")
                if type(value["steps"]) is not int or not 1 <= value["steps"] <= 50_000:
                    raise ValueError(f"Invalid neutral stop step for {key}")
                clock = Path(value["timeline_csv"]).resolve(strict=True)
                if clock.name != "timeline.csv" or clock.parent.name != key:
                    raise ValueError(f"Timeline is outside the neutral episode for {key}")
                videos = {view: Path(value["videos"][view]).resolve(strict=True) for view in VIEWS}
                if any(path.parent != clock.parent or path.name != f"{name}.mp4" for name, path in videos.items()):
                    raise ValueError(f"Camera path is outside the neutral episode for {key}")
                inventory[key] = (value["steps"], [clock, *videos.values()])
    args.output.mkdir(parents=True, exist_ok=False)
    model_inputs, neutral_map = [], {}
    for official, (duration, media) in sorted(inventory.items()):
        key = "T-" + sha256(f"tower-race3-staged/{official}".encode()).hexdigest()[:8].upper()
        if key in neutral_map:
            raise ValueError("Staged ID collision")
        location = Path("episodes", key)
        folder = args.output / location
        folder.mkdir(parents=True)
        hashes = {}
        for source in media:
            destination = folder / source.name
            shutil.copyfile(source, destination)
            old, new = sha(source), sha(destination)
            if old != new:
                raise ValueError(f"Media changed while staging {official}")
            hashes[destination.name] = new
        model_inputs.append({"id": key, "directory": location.as_posix()})
        neutral_map[key] = {"id": official, "steps": duration, "media_sha256": hashes}
    if not model_inputs:
        raise ValueError("No neutral episode was offered")
    output = {"schema_version": "tower-blind-corpus/v1", "episodes": model_inputs}
    (args.output / "manifest.json").write_text(json.dumps(output, indent=2) + "\n")
    (args.output / "mapping.json").write_text(json.dumps({"input_sha256": [sha(p) for p in args.inputs],
        "manifest_sha256": sha(args.output / "manifest.json"), "mapping": neutral_map}, indent=2) + "\n")
    print(f"Staged {len(model_inputs)} neutral camera episodes")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Place the exact public V-JEPA 2 ViT-L checkpoint and processor locally."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from fetch_flora import CHUNK_BYTES, write_part
from fetch_qwen import get
from stage import sha

MODEL = "facebook/vjepa2-vitl-fpc64-256"
REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
FILE_NAMES = ("config.json", "video_preprocessor_config.json", "model.safetensors", "README.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    meta = json.loads(args.metadata.read_text())
    if (meta["id"] != MODEL or meta["sha"] != REVISION or meta["private"] or meta["gated"]
            or meta["cardData"]["license"] != "mit"):
        raise ValueError("The source metadata differs from the verified open release")
    entries = {item["rfilename"]: item for item in meta["siblings"]}
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = root / "model.safetensors"
    log = root / "verified-ranges.jsonl"
    fingerprint = {}
    for name in FILE_NAMES:
        info = entries[name]
        path = root / name
        if path.resolve() != path:
            raise ValueError("Snapshot file escaped its private directory")
        if not path.is_file():
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            if path == checkpoint:
                part = root / "model.safetensors.partial"
                if part.resolve() != part:
                    raise ValueError("Checkpoint temporary path escaped the snapshot")
                size = info["size"]
                if not part.exists():
                    if log.exists() and log.stat().st_size != 0:
                        raise ValueError("Range receipt requires the corresponding checkpoint bytes")
                    with part.open("xb") as handle:
                        handle.truncate(size)
                if part.stat().st_size != size:
                    raise ValueError("Partial checkpoint size differs from release")
                existing = {tuple(json.loads(row)) for row in log.read_text().splitlines()} if log.exists() else set()
                with log.open("a", encoding="utf-8") as file:
                    for number, start in enumerate(range(0, size, CHUNK_BYTES), 1):
                        n = min(CHUNK_BYTES, size - start)
                        receipt = (part.name, start, n)
                        if receipt in existing:
                            continue
                        try:
                            saved = write_part(part, start, n, url, root)
                        except (subprocess.CalledProcessError, ValueError):
                            saved = write_part(part, start, n, url.replace("huggingface.co", "hf-mirror.com"), root)
                        file.write(json.dumps(saved) + "\n")
                        file.flush()
                        print(f"V-JEPA 2 checked weight range {number}/{(size + CHUNK_BYTES - 1)//CHUNK_BYTES}", flush=True)
                if sha(part) != info["lfs"]["sha256"]:
                    raise ValueError("Original V-JEPA 2 checkpoint failed public LFS digest")
                os.replace(part, path)
            else:
                get(url, path)
        measured = sha(path)
        if path.stat().st_size != info["size"] or ("lfs" in info and measured != info["lfs"]["sha256"]):
            raise ValueError(f"Incomplete snapshot file {name}")
        fingerprint[name] = measured
    with (root / "verified-sha256.json").open("x", encoding="utf-8") as file:
        json.dump({"model": MODEL, "revision": REVISION, "metadata_sha256": sha(args.metadata), "files": fingerprint}, file, indent=2)
        file.write("\n")
    print("Original V-JEPA 2 weights and preprocessing verified", flush=True)


if __name__ == "__main__":
    main()

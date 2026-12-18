#!/usr/bin/env python3
"""Fetch and verify the fixed public Qwen3-VL-4B-Instruct snapshot."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stage import sha

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
SMALL_SUFFIXES = (".json", ".txt", ".jinja")
CHUNK = 64 * 1024 * 1024


def get(url, target, byte_range=None):
    cmd = ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
           "--connect-timeout", "12", "--max-time", "150", "--output", str(target)]
    if byte_range:
        cmd += ["--range", f"{byte_range[0]}-{byte_range[1]}"]
    subprocess.run([*cmd, url], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--host", default="https://hf-mirror.com")
    args = parser.parse_args()
    meta = json.loads(args.metadata.read_text())
    if meta["id"] != MODEL or meta["sha"] != REVISION or meta["cardData"]["license"] != "apache-2.0":
        raise ValueError("Unexpected model provenance")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    host = args.host.rstrip("/")
    blobs = [entry for entry in meta["siblings"] if entry["rfilename"].endswith((".safetensors", *SMALL_SUFFIXES))]
    subdirectory = output / "download-parts"
    subdirectory.mkdir(exist_ok=True)
    chunk_jobs = []
    for entry in blobs:
        name, size = entry["rfilename"], entry["size"]
        if Path(name).name != name:
            raise ValueError(f"Unexpected nested model file {name}")
        destination = output / name
        if destination.exists() and destination.stat().st_size == size:
            continue
        if name.endswith(".safetensors"):
            chunk_jobs += [(name, start, min(size - 1, start + CHUNK - 1)) for start in range(0, size, CHUNK)]
        else:
            get(f"{host}/{MODEL}/resolve/{REVISION}/{name}", destination)
            if destination.stat().st_size != size:
                raise ValueError(f"Wrong size for {name}")

    def part(job):
        name, start, end = job
        path = subdirectory / f"{name}.{start:015d}"
        if not path.exists() or path.stat().st_size != end - start + 1:
            # The range query separates intermediary CDN cache keys for concurrent requests.
            get(f"{host}/{MODEL}/resolve/{REVISION}/{name}?start={start}", path, (start, end))
        if path.stat().st_size != end - start + 1:
            raise ValueError(f"Server did not return exactly {start}-{end} for {name}")
        return (name, start, path)

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for index, _ in enumerate(workers.map(part, chunk_jobs), 1):
            if index % 8 == 0 or index == len(chunk_jobs):
                print(f"Verified {index}/{len(chunk_jobs)} downloaded ranges", flush=True)

    hashes = {}
    for entry in blobs:
        name, size = entry["rfilename"], entry["size"]
        destination = output / name
        if not destination.exists():
            temporary = output / f"{name}.partial"
            with temporary.open("wb") as target:
                for start in range(0, size, CHUNK):
                    with (subdirectory / f"{name}.{start:015d}").open("rb") as data:
                        shutil.copyfileobj(data, target, 1024 * 1024)
            if temporary.parent.resolve() != output or destination.parent.resolve() != output:
                raise ValueError("Snapshot assembly escaped the output directory")
            os.replace(temporary, destination)
        digest = sha(destination)
        if destination.stat().st_size != size or ("lfs" in entry and entry["lfs"]["sha256"] != digest):
            raise ValueError(f"Checkpoint integrity mismatch at {name}")
        hashes[name] = digest
    (output / "verified-sha256.json").write_text(json.dumps({"model": MODEL, "revision": REVISION, "files": hashes}, indent=2) + "\n")
    print(f"Verified {len(hashes)} checkpoint files at revision {REVISION}")


if __name__ == "__main__":
    main()

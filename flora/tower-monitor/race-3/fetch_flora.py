#!/usr/bin/env python3
"""Fetch the original public FLORA snapshot with resumable positional shard writes."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from fetch_qwen import get
from stage import sha

MODEL = "nvidia/Flora-Rewarder"
REVISION = "031299e46e452fc0cedb4e0975eb9fa95fc37783"
CHUNK_BYTES = 64 * 1024 * 1024


def valid_path(name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or name.startswith("."):
        raise ValueError(f"Unexpected checkpoint file {name}")
    return relative


def write_part(destination, offset, count, url, temp_dir):
    with tempfile.NamedTemporaryFile(dir=temp_dir) as temporary:
        path = Path(temporary.name)
        endpoint = f"{url}?start={offset}"
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "1",
                        "--connect-timeout", "12", "--max-time", "400", "--output", str(path),
                        "--range", f"{offset}-{offset + count - 1}", endpoint], check=True)
        if path.stat().st_size != count:
            raise ValueError(f"Unexpected range length for {destination.name} at {offset}")
        file = os.open(destination, os.O_WRONLY)
        try:
            with path.open("rb") as handle:
                position = offset
                while data := handle.read(1024 * 1024):
                    bytes_written = os.pwrite(file, data, position)
                    if bytes_written != len(data):
                        raise OSError(f"Partial range write at {position} for {destination.name}")
                    position += bytes_written
                if position != offset + count:
                    raise OSError(f"Incomplete range written for {destination.name}")
        finally:
            os.close(file)
    return destination.name, offset, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--host", choices=("huggingface.co", "hf-mirror.com"), default="huggingface.co")
    args = parser.parse_args()
    inventory = json.loads(args.metadata.read_text())
    if inventory["id"] != MODEL or inventory["sha"] != REVISION or inventory["private"]:
        raise ValueError("Checkpoint differs from approved public release")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / "finished-ranges.jsonl"
    finished = set()
    if log_path.exists():
        finished = {tuple(json.loads(line)) for line in log_path.read_text().splitlines()}
    wanted = [entry for entry in inventory["siblings"] if entry["rfilename"].endswith(
        (".py", ".jinja", ".json", ".txt", ".safetensors", ".pdf", "SHA256SUMS"))]
    ranges = []
    for item in wanted:
        name, size = item["rfilename"], item["size"]
        relative = valid_path(name)
        url = f"https://{args.host}/{MODEL}/resolve/{REVISION}/{name}"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size == size:
            continue
        if "lfs" not in item or size < CHUNK_BYTES:
            get(url, path)
            continue
        temporary = path.with_suffix(path.suffix + ".partial")
        if not temporary.exists():
            with temporary.open("xb") as file:
                file.truncate(size)
        if temporary.stat().st_size != size:
            raise ValueError(f"Existing incomplete {name} has wrong length")
        for position in range(0, size, CHUNK_BYTES):
            count = min(CHUNK_BYTES, size - position)
            if (temporary.name, position, count) not in finished:
                ranges.append((temporary, position, count, url, root))
    print(f"{len(ranges)} shards ranges left after {len(finished)} stored", flush=True)
    with (ThreadPoolExecutor(max_workers=args.workers) as pool, log_path.open("a", encoding="utf-8") as log):
        futures = [pool.submit(write_part, *part) for part in ranges]
        try:
            for index, future in enumerate(as_completed(futures), 1):
                log.write(json.dumps(future.result()) + "\n")
                log.flush()
                if index % 16 == 0 or index == len(futures):
                    print(f"Verified range size {index}/{len(futures)}", flush=True)
        except Exception:
            for future in futures:
                future.cancel()
            raise
    result = {}
    for item in wanted:
        name = item["rfilename"]
        path = root / valid_path(name)
        target = path if path.is_file() else path.with_suffix(path.suffix + ".partial")
        digest = sha(target)
        if target.stat().st_size != item["size"] or ("lfs" in item and item["lfs"]["sha256"] != digest):
            raise ValueError(f"Original FLORA fingerprint mismatch {name}")
        if target != path:
            if target.parent.resolve() != root or path.parent.resolve() != root:
                raise ValueError("Shard installation escaped original snapshot")
            os.replace(target, path)
        result[name] = digest
    payload = {"model": MODEL,"revision": REVISION,"files": result}
    (root / "verified-sha256.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Verified original BF16 FLORA snapshot {REVISION}, {len(result)} artifacts", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prepare label-free videos and a matching references subset from approved train archives."""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from stage import VIEWS, load_index, sha


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def identity(row):
    return tuple(row[k] for k in ("round", "selector", "layout"))


def checked_file(folder, name, receipt):
    source = folder / name
    expected = receipt["files"].get(name)
    if expected is None or not source.is_file() or source.stat().st_size != expected["bytes"] or sha(source) != expected["sha256"]:
        raise ValueError(f"Archive data failed acceptance fingerprint for {folder.name}/{name}")
    return source


def archive_inputs(row, reference, campaign):
    round_, selector, layout = identity(row)
    expected = campaign / "episodes" / f"r{round_:02d}" / "build_tower" / f"selector{selector}" / f"layout{layout}"
    folder = Path(row["episode_dir"]).resolve(strict=True)
    if folder != expected:
        raise ValueError(f"Archive directory outside expected approved key {row['id']}")
    receipt_path = folder / "acceptance.json"
    if sha(receipt_path) != reference["receipt_sha256"]:
        raise ValueError(f"Acceptance fingerprint mismatch {row['id']}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt["schema"] != "tower_rollout_acceptance/v1" or receipt["task"] != "build_tower"
            or (int(receipt["round"]), receipt["selector"], receipt["layout"]) != identity(row)
            or receipt["split"] != row["capture_split"] or receipt["steps"] != reference["steps"]
            or receipt["policy_seed"] != reference["policy_seed"]):
        raise ValueError(f"Unexpected acceptance record for {row['id']}")
    chunk_path = checked_file(folder, "record/chunks.npz", receipt)
    with np.load(chunk_path, allow_pickle=False) as file:
        query_array = file["query_step"]
    queries = query_array.tolist()
    if (query_array.ndim != 1 or not np.issubdtype(query_array.dtype, np.integer)
            or len(queries) != receipt["queries"] or not queries or queries[0] != 0
            or queries[-1] >= receipt["steps"] or any(a >= b for a, b in zip(queries, queries[1:]))):
        raise ValueError(f"Unexpected query step mapping {row['id']}")
    videos = {}
    for view in VIEWS:
        matches = [name for name in receipt["decoded_frames"] if re.fullmatch(fr"rollout_cam_{view}_[A-Za-z0-9_-]+\.mp4", name)]
        if len(matches) != 1 or receipt["decoded_frames"][matches[0]] != receipt["steps"] + len(queries):
            raise ValueError(f"Unexpected camera length in {row['id']}/{view}")
        videos[view] = checked_file(folder, matches[0], receipt)
    return videos, queries, receipt


def write_timing(path, steps, queries):
    clocks = set(queries[1:])
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "pts_s", "control_step", "capture"])
        frame = 0
        for step in range(steps + 1):
            writer.writerow([frame, f"{frame / 25:.2f}", step, "initial" if step == 0 else "post_action"])
            frame += 1
            if step in clocks:
                writer.writerow([frame, f"{frame / 25:.2f}", step, "query_repeat"])
                frame += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("proxy_refs", type=Path)
    parser.add_argument("labeled_index", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    layouts = json.loads(args.layouts.read_text(encoding="utf-8"))["selectors"]
    load_index(args.labeled_index, args.layouts)
    labeled = {identity(row) for row in read_jsonl(args.labeled_index)}
    proxy = {row["id"]: row for row in read_jsonl(args.proxy_refs)}
    index = read_jsonl(args.index)
    if len({r["id"] for r in index}) != len(index) or proxy.keys() != {r["id"] for r in index}:
        raise ValueError("Archive input/proxy inventory mismatch")
    campaign = args.campaign.resolve(strict=True)
    source = []
    exclusions = Counter()
    for row in index:
        key = row["id"]
        joined = proxy[key]
        if (row["split"] != "train" or joined["split"] != "train" or identity(row) != identity(joined)
                or row["layout"] not in layouts[str(row["selector"])]["train"] or not 3 <= row["round"] <= 8):
            raise ValueError(f"Refusing archive outside approved train layouts: {key}")
        if identity(row) in labeled:
            exclusions["already_human_labeled"] += 1
        elif joined["target"] == "unknown":
            exclusions["proxy_unresolved"] += 1
        else:
            source.append((row, joined))
    if not source:
        raise ValueError("No approved archive media selected")
    args.output.mkdir(parents=True, exist_ok=False)
    episodes, receipt_rows, selected = [], [], []
    for number, (row, ref) in enumerate(source, 1):
        media, queries, receipt = archive_inputs(row, ref, campaign)
        key = row["id"]
        neutral = "T-" + sha256(("race3-archive/" + key).encode()).hexdigest()[:8].upper()
        path = Path("episodes", neutral)
        directory = args.output / path
        directory.mkdir(parents=True)
        write_timing(directory / "timeline.csv", receipt["steps"], queries)
        media_hashes = {"timeline.csv": sha(directory / "timeline.csv")}
        for view, original in media.items():
            name = f"{view}.mp4"
            shutil.copyfile(original, directory / name)
            media_hashes[name] = receipt["files"][original.name]["sha256"]
        episodes.append({"id": neutral, "directory": path.as_posix()})
        selected.append({**ref, "archive_id": key, "id": neutral})
        receipt_rows.append({"media_id": neutral, "archive_id": key, "receipt_sha256": ref["receipt_sha256"],
                             "media_sha256": media_hashes})
        if number % 50 == 0 or number == len(source):
            print(f"Staged {number}/{len(source)} approved archive trajectories", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({"schema_version": "tower-blind-corpus/v1", "episodes": episodes}, indent=2) + "\n")
    with (args.output / "train-proxy-references.jsonl").open("x", encoding="utf-8") as file:
        for row in selected:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    manifest = {"archive_index_sha256": sha(args.index), "central_proxy_sha256": sha(args.proxy_refs),
                "labeled_index_sha256": sha(args.labeled_index), "layouts_sha256": sha(args.layouts),
                "media_includes": len(episodes), "exclusions": dict(exclusions), "receipts": receipt_rows}
    (args.output / "provenance.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Build the fixed r3/r4 race split and load same-query policy features."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DELIVERY = HERE.parents[1] / "delivery_20261201"
ANNOTATION = DELIVERY / "annotation_ab_round03_round04/event_points_ab_round03_round04.json"
SPLIT_SEED = "r3r4-probe-20261202-v1"
PLAN_LENGTH = 50
HORIZONS = (10, 25, 50)
HEADS = ("a10", "a25", "a50", "active", "terminal")


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def layout_key(row):
    return row["task"], row["selector"], row["layout"]


def split_layouts(episodes):
    reviewed = {layout_key(row) for row in episodes if row["status"] == "labeled"}
    strata = defaultdict(set)
    for row in episodes:
        key = layout_key(row)
        strata[key[:2]].add(key)
    splits = {}
    for keys in strata.values():
        ordered = sorted(keys - reviewed, key=lambda key: sha256(f"{SPLIT_SEED}/{key}".encode()).digest())
        n = len(keys)
        holdout, dev, cal, test = [round(n * fraction) for fraction in (.15, .12, .12, .15)]
        test = max(0, test - len(keys & reviewed))
        start = 0
        for name, count in (("closed_loop", holdout), ("development", dev),
                            ("calibration", cal), ("test", test), ("train", len(ordered))):
            splits.update({key: name for key in ordered[start:start + count]})
            start += count
        splits.update({key: "test" for key in keys & reviewed})
    return splits


def bf16_float(bits):
    if bits.dtype != np.dtype("<u2"):
        raise ValueError(f"Expected BF16 bits, got {bits.dtype}")
    return (bits.astype(np.uint32) << 16).view(np.float32)


def frame_to_step(frame, query_frames):
    # The first query is frame zero. Each subsequent query contributes one duplicate frame.
    return frame - (bisect_right(query_frames, frame) - 1)


def extract(raw, row, split):
    task, selector, layout = layout_key(row)
    round_id = f"round-{row['round']:02d}"
    folder = raw / round_id / task / f"selector{selector}" / f"layout{layout}"
    episode = json.loads((folder / "episode.json").read_text())
    queries = [json.loads(line) for line in (folder / "probe/alignment.jsonl").read_text().splitlines()]
    steps = episode["steps"]
    verdict = episode["real_verdict"]["verdict"]
    if not queries or verdict not in {"pass", "fail"} or (verdict == "pass") != row["success"]:
        raise ValueError(f"Episode verdict or query mismatch in {folder}")
    clocks, frames, actions, last, mean = [], [], [], [], []
    execution_end = 0
    overlap_count = 0
    for index, query in enumerate(queries):
        step = query["control_step"]
        frame = query["video_frames"]["cam_head"]["frame_idx"]
        identity = tuple(query[k] for k in ("round", "task", "selector", "layout", "query_idx"))
        if identity != (round_id, task, selector, layout, index):
            raise ValueError(f"Unexpected query identity {identity} in {folder}")
        if (step != execution_end or query["executed_start_step"] != step or frame != step + index
                or query["predicted_steps"] != PLAN_LENGTH or step != PLAN_LENGTH * index):
            raise ValueError(f"Unexpected query clock {index} in {folder}")
        execution_end = query["executed_end_step"]
        if not 0 <= execution_end - step <= PLAN_LENGTH or query["response_monotonic_ns"] < query["request_monotonic_ns"]:
            raise ValueError(f"Unexpected execution extent or timestamps for query {index} in {folder}")
        overlap_count += bool(clocks and step < clocks[-1] + PLAN_LENGTH)
        clocks.append(step)
        frames.append(frame)
        if split == "closed_loop":
            continue
        packet = folder / "probe" / query["probe_chunk"] / "arrays.npz"
        with np.load(packet, allow_pickle=False) as arrays:
            plan = arrays["predicted_actions"].astype(np.float32)
            pooled = bf16_float(arrays["ae_pooled"][-1])
        if plan.shape != (PLAN_LENGTH, 14) or pooled.shape != (10, 1024):
            raise ValueError(f"Invalid feature shapes in {packet}")
        if not np.isfinite(plan).all() or not np.isfinite(pooled).all():
            raise ValueError(f"Nonfinite features in {packet}")
        actions.append(plan)
        last.append(pooled[-1])
        mean.append(pooled.mean(axis=0))
    if steps != execution_end or row["frames"] != steps + len(queries):
        raise ValueError(f"Video or episode length mismatch in {folder}")
    events = []
    for event in row["events"]:
        a, b = event["a"], event.get("b")
        if not (0 <= a < row["frames"] and (b is None or a < b < row["frames"])):
            raise ValueError(f"Invalid video annotation in {folder}: {event}")
        events.append({"a_frame": a, "b_frame": b, "a": frame_to_step(a, frames),
                       "b": None if b is None else frame_to_step(b, frames)})
    metadata = {k: row[k] for k in ("id", "round", "task", "selector", "layout", "status", "method")}
    metadata.update(split=split, success=verdict == "pass", steps=steps, events=events,
                    clocks=clocks, query_frames=frames, overlap_count=overlap_count)
    return metadata, actions, last, mean


def prepare(raw, annotation, out, workers):
    annotation_bytes = annotation.read_bytes()
    source = json.loads(annotation_bytes)
    if source["frame_index_base"] != 0 or source["fps"] != 25:
        raise ValueError("Expected 0-indexed 25-fps annotations")
    episodes = sorted(source["episodes"], key=lambda e: (layout_key(e), e["round"]))
    if len({e["id"] for e in episodes}) != len(episodes):
        raise ValueError("Duplicate episode IDs")
    splits = split_layouts(episodes)
    all_meta, all_action, all_last, all_mean = [], [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(lambda row: extract(raw, row, splits[layout_key(row)]), episodes), 1):
            meta, actions, last, mean = result
            all_meta.append(meta)
            if actions:
                all_action.extend(actions)
                all_last.extend(last)
                all_mean.extend(mean)
            if index % 250 == 0:
                print(f"Aligned {index}/{len(episodes)} episodes", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "features.tmp").open("wb") as file:
        np.savez(file, actions=np.asarray(all_action), ae_last=np.asarray(all_last), ae_mean=np.asarray(all_mean))
    (out / "features.tmp").replace(out / "features.npz")
    write_json(out / "split.json", {"annotation_sha256": sha256(annotation_bytes).hexdigest(),
                                   "split_seed": SPLIT_SEED, "episodes": all_meta})
    print(f"Prepared {len(all_action)} queries for offline use from {len(episodes)} aligned episodes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DELIVERY / "raw")
    parser.add_argument("--annotation", type=Path, default=ANNOTATION)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare(args.raw, args.annotation, args.out, args.workers)

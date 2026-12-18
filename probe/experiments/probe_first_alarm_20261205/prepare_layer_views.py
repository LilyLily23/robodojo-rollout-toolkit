"""Build matching late/early VLM and action-expert views from q50 captures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EARLY = (3, 5, 6)
LATE = (9, 12, 15, 18)
EXPERT = (5, 11, 18)
NAMES = ("early", "late", "expert")


def compact(visual_early, visual_late, expert):
    # Keep pooled evidence and inter-camera disagreement from the camera slots.
    camera = visual_early[..., :3, :]
    early = np.concatenate((camera.mean(axis=-2), camera.std(axis=-2)), axis=-1)
    late = visual_late.mean(axis=-2)
    return tuple(value.reshape(len(value), -1) for value in (early, late, expert))


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as out:
        np.savez_compressed(out, **data)
    temporary.replace(path)


def create_pack(ids, steps, layers):
    result = {"ids": np.asarray(ids), "steps": steps}
    for name, value in zip(NAMES, layers, strict=True):
        if np.any(~np.isfinite(value[steps >= 0])):
            raise ValueError(f"Nonfinite {name} features")
        result[name] = value.astype(np.float32, copy=False)
    return result


def build_dev(args):
    from benchmark import OLD_INPUTS, V2_CACHE

    manifest = json.loads(V2_CACHE.read_text())
    positions = {}
    start = 0
    for row in manifest["episodes"]:
        end = start + len(row["clocks"])
        positions[row["id"]] = slice(start, end)
        start = end
    visual, expert = (np.load(args.layers / f"{stem}_sketch.npy", mmap_mode="r") for stem in ("vlm", "ae"))
    if start != len(visual) or len(visual) != len(expert):
        raise ValueError("Historical cache length differs from the raw manifest")
    for name in ("fit", "calibration"):
        with np.load(OLD_INPUTS / f"{name}.npz", allow_pickle=False) as capture:
            ids, steps = capture["ids"], capture["steps"]
        index = np.concatenate([np.arange(positions[case].start, positions[case].stop) for case in ids])
        features = compact(visual[index][:, EARLY], visual[index][:, LATE], expert[index][:, EXPERT])
        valid = steps >= 0
        if valid.sum() != len(index):
            raise ValueError("Layer cache did not align with the padded input")
        padded = [np.zeros((*steps.shape, value.shape[-1]), dtype=np.float32) for value in features]
        for dest, source in zip(padded, features, strict=True):
            dest[valid] = source
        put(args.out / f"{name}.npz", create_pack(ids, steps, padded))
        print(f"{name}: {len(ids)} matched episodes", flush=True)


def shard(args):
    probe = args.probes.resolve()
    sys.path[:0] = [str(probe / "v3"), str(probe / "v2"), str(probe)]
    from cache_layers import VLM_MAP, AE_MAP, sketch
    from data import bf16_float

    def convert(path):
        case = path.parents[2].relative_to(args.rollouts).as_posix().split("/")
        rid, _, task, selector, layout = case
        key = f"{rid}_{task}_s{selector.removeprefix('selector')}_l{layout.removeprefix('layout')}"
        steps, early, late, experts = [], [], [], []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            step = row["control_step"]
            if step != 50 * len(steps):
                raise ValueError(f"Unexpected clock in {path}")
            steps.append(step)
            filename = path.parent / row["probe_chunk"] / "arrays.npz"
            with np.load(filename, allow_pickle=False) as packet:
                rgb = bf16_float(packet["vlm_pooled"])
                action = bf16_float(packet["ae_pooled"][list(EXPERT)])
            early.append(sketch(rgb[list(EARLY)], VLM_MAP))
            late.append(sketch(rgb[list(LATE)], VLM_MAP))
            views = np.stack((action[:, :3].mean(axis=1), action[:, 3:7].mean(axis=1), action[:, 7:].mean(axis=1)), axis=1)
            experts.append(sketch(views, AE_MAP))
        return key, np.asarray(steps), compact(np.stack(early), np.stack(late), np.stack(experts))

    files = sorted(args.rollouts.glob(f"*/r0/{args.task}/*/*/q50/probe/alignment.jsonl"))
    if not files:
        raise ValueError(f"No captured records for {args.task}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(convert, files))
    total, length = len(rows), max(len(steps) for _, steps, _ in rows)
    query = np.full((total, length), -1, dtype=np.int32)
    features = [np.zeros((total, length, v.shape[1]), dtype=np.float32) for v in rows[0][2]]
    for i, (_, times, values) in enumerate(rows):
        query[i, :len(times)] = times
        for dest, value in zip(features, values, strict=True):
            dest[i, :len(times)] = value
    put(args.out, create_pack([key for key, _, _ in rows], query, features))
    print(f"{args.task}: {total} q50 captures", flush=True)


def merge(args):
    from benchmark import OLD_INPUTS

    with np.load(OLD_INPUTS / "evaluation.npz", allow_pickle=False) as anchor:
        ids, clock = anchor["ids"], anchor["steps"]
    reference = {case: i for i, case in enumerate(ids)}
    data = None
    seen = set()
    for path in sorted(args.shards.glob("*.npz")):
        with np.load(path, allow_pickle=False) as input_file:
            cases, steps = input_file["ids"], input_file["steps"]
            layers = [input_file[name] for name in NAMES]
        if data is None:
            data = [np.zeros((*clock.shape, part.shape[-1]), dtype=np.float32) for part in layers]
        for j, case in enumerate(cases):
            i = reference[case]
            n = int((clock[i] >= 0).sum())
            if case in seen or n != (steps[j] >= 0).sum() or not np.array_equal(clock[i, :n], steps[j, :n]):
                raise ValueError(f"Unmatched layer replay {case}")
            for dest, source in zip(data, layers, strict=True):
                dest[i, :n] = source[j, :n]
            seen.add(case)
    if seen != reference.keys():
        raise ValueError("Incomplete reset q50 layer cache")
    put(args.out, create_pack(ids, clock, data))
    print(f"Evaluation capability ready: {len(ids)} aligned captures", flush=True)


def main():
    command = argparse.ArgumentParser(description=__doc__)
    sub = command.add_subparsers(required=True)
    one = sub.add_parser("development")
    one.add_argument("--layers", type=Path, default=Path("/tmp/sim-r3r4-v3-layers-f32"))
    one.add_argument("--out", type=Path, default=HERE / "layers")
    one.set_defaults(run=build_dev)
    two = sub.add_parser("reset-shard")
    two.add_argument("--probes", type=Path, required=True)
    two.add_argument("--rollouts", type=Path, required=True)
    two.add_argument("--task", required=True)
    two.add_argument("--out", type=Path, required=True)
    two.add_argument("--workers", type=int, default=3)
    two.set_defaults(run=shard)
    three = sub.add_parser("evaluation")
    three.add_argument("--shards", type=Path, default=HERE / "layers/shards")
    three.add_argument("--out", type=Path, default=HERE / "layers/evaluation.npz")
    three.set_defaults(run=merge)
    args = command.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

"""Read action-expert token sequences and denoising dynamics from policy captures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

sys.path.extend([str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "v3")])
from cache_layers import AE_MAP, sketch
from data import bf16_float

GROUPS = (slice(0, 5), slice(5, 15), slice(15, 30), slice(30, 50))
VIEWS = {"tok_final": (16, 64), "tok_stage": (24, 64), "tok_stats": (234,), "tok_timeline": (40, 64)}


def rms(x, axis=-1):
    return np.sqrt(np.mean(x * x, axis=axis))


def cos_dist(a, b):
    sim = np.mean(a * b, axis=-1) / np.maximum(rms(a) * rms(b), 1e-6)
    return 1. - np.clip(sim, -1., 1.)


def summary(tokens):
    return np.stack([tokens[..., span, :].mean(axis=-2) for span in GROUPS], axis=-2)


def smoothness(tokens):
    return np.stack([np.mean(rms(np.diff(tokens[..., span, :], axis=-2)), axis=-1) for span in GROUPS], axis=-1)


def read_tokens(packet):
    final = bf16_float(packet["ae_final_tokens"])[[0, 3, 6, 9]]
    stage = bf16_float(packet["ae_selected_tokens"])
    if final.shape != (4, 50, 1024) or stage.shape != (3, 2, 50, 1024):
        raise ValueError("Unexpected action token capture layout")
    means = summary(final)
    layer_means = summary(stage)
    norms = summary(rms(final)[..., None])[..., 0]
    movement = rms(final[1:] - final[:-1])
    turn = cos_dist(final[1:], final[:-1])
    diff = stage[:, 1] - stage[:, 0]
    layer_turn = cos_dist(stage[:, 1], stage[:, 0])
    vals = [norms.ravel(), smoothness(final).ravel(), smoothness(stage).ravel(),
            summary(movement[..., None])[..., 0].ravel(), summary(turn[..., None])[..., 0].ravel(),
            summary(rms(diff)[..., None])[..., 0].ravel(), summary(layer_turn[..., None])[..., 0].ravel(),
            rms(final[3] - final[0]), cos_dist(final[3], final[0]),
            rms(means[:, 1:] - means[:, :-1]).ravel(), rms(layer_means[:, :, 1:] - layer_means[:, :, :-1]).ravel()]
    timeline = final.reshape(4, 10, 5, 1024).mean(axis=2)
    return {"tok_final": sketch(means, AE_MAP).reshape(16, 64),
            "tok_stage": sketch(layer_means, AE_MAP).reshape(24, 64),
            "tok_stats": np.concatenate(vals).astype(np.float32),
            "tok_timeline": sketch(timeline, AE_MAP).reshape(40, 64)}


def extract(root, row):
    folder = root / f"round-{row['round']:02d}" / row["task"] / f"selector{row['selector']}" / f"layout{row['layout']}"
    data = []
    for i in range(len(row["clocks"])):
        with np.load(folder / "probe" / "hidden" / f"query-{i:06d}" / "arrays.npz", allow_pickle=False) as packet:
            data.append(read_tokens(packet))
    return {key: np.stack([x[key] for x in data]) for key in VIEWS}


def main(manifest, raw, output, workers):
    rows = json.loads(manifest.read_text())["episodes"]
    n = sum(len(row["clocks"]) for row in rows)
    output.mkdir(parents=True, exist_ok=False)
    buffers = {key: np.lib.format.open_memmap(output / f"{key}.npy", mode="w+", dtype=np.float32, shape=(n, *shape))
               for key, shape in VIEWS.items()}
    offset = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(rows), 48):
            for result in pool.map(lambda row: extract(raw, row), rows[start:start + 48]):
                length = len(result["tok_final"])
                for key, value in result.items():
                    if not np.isfinite(value).all():
                        raise ValueError(f"Nonfinite capture feature at {offset} in {key}")
                    buffers[key][offset:offset + length] = value
                offset += length
            if start % 192 == 0:
                print(f"{start}/{len(rows)} episodes and {offset} queries extracted", flush=True)
    if offset != n:
        raise ValueError(f"Expected {n} queries, received {offset}")
    for buffer in buffers.values():
        buffer.flush()
    (output / "done.json").write_text(json.dumps({"queries": n, "features": VIEWS}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "raw", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    main(args.manifest, args.raw, args.output, args.workers)

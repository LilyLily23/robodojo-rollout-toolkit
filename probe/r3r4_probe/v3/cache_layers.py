"""Cache per-layer VLM and AE views without changing the recorded rollout split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "v2"), str(Path(__file__).resolve().parents[1])]
from data import DELIVERY, bf16_float

VLM_WIDTH = 96
AE_WIDTH = 64
VLM_INDICES = (2, 5, 8, 11, 14, 17, 18)
AE_INDICES = (2, 5, 8, 11, 14, 17, 18)


def sketch_matrix(dim, width, seed):
    rng = np.random.default_rng(seed)
    size = width * (dim // width)
    return rng.permutation(dim)[:size].reshape(-1, width), rng.choice((-1., 1.), size=(size // width, width)).astype(np.float32)


VLM_MAP = sketch_matrix(2048, VLM_WIDTH, 3461)
AE_MAP = sketch_matrix(1024, AE_WIDTH, 3462)


def sketch(x, spec):
    idx, sign = spec
    return ((x[..., idx] * sign).sum(axis=-2) / np.sqrt(len(idx))).astype(np.float32)


def read_packet(packet):
    cameras = bf16_float(packet["vlm_pooled"])
    ae = bf16_float(packet["ae_pooled"])
    if cameras.shape != (19, 4, 2048) or ae.shape != (19, 10, 1024):
        raise ValueError("Unexpected layer packet")
    denoise = np.stack((ae[:, :3].mean(axis=1), ae[:, 3:7].mean(axis=1), ae[:, 7:].mean(axis=1)), axis=1)
    return (sketch(cameras, VLM_MAP), sketch(denoise, AE_MAP), cameras[list(VLM_INDICES)], denoise[list(AE_INDICES), 2])


def capture(r, raw):
    base = raw / f"round-{r['round']:02d}" / r["task"] / f"selector{r['selector']}" / f"layout{r['layout']}"
    output = []
    for idx, _ in enumerate(r["clocks"]):
        with np.load(base / f"probe/hidden/query-{idx:06d}/arrays.npz", allow_pickle=False) as f:
            packed = read_packet(f)
        if any(not np.isfinite(x).all() for x in packed):
            raise ValueError(f"Nonfinite feature at {base} / query {idx}")
        output.append(packed)
    return [np.stack(x) for x in zip(*output, strict=True)]


def main(args):
    rows = json.loads((args.v2 / "manifest.json").read_text())["episodes"]
    count = sum(len(row["clocks"]) for row in rows)
    args.out.mkdir(parents=True, exist_ok=False)
    shapes = {"vlm_sketch": (19,4,VLM_WIDTH), "ae_sketch": (19,3,AE_WIDTH),
              "vlm_full": (len(VLM_INDICES),4,2048), "ae_full": (len(AE_INDICES),1024)}
    arrays = [np.lib.format.open_memmap(args.out / f"{key}.npy", mode="w+", dtype=np.float32, shape=(count,*s))
              for key,s in shapes.items()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        offset = 0
        # A bounded window prevents the completed workers from retaining the whole cache.
        for start in range(0, len(rows), 48):
            for query_rows in pool.map(lambda r: capture(r,args.raw), rows[start:start+48]):
                n = len(query_rows[0])
                for array, values in zip(arrays,query_rows,strict=True):
                    array[offset:offset+n] = values
                offset += n
            if start % 240 == 0:
                print(f"{start}/{len(rows)} episodes, {offset} queries",flush=True)
    if offset != count:
        raise ValueError("Incomplete capture")
    for array in arrays:
        array.flush()
    (args.out / "layout.json").write_text(json.dumps({"features":shapes,"vlm_full_indices":VLM_INDICES,
                                                       "ae_full_indices":AE_INDICES,"queries":count}))
    print(f"Cached {count} aligned queries",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--raw",type=Path,default=DELIVERY/"raw")
    p.add_argument("--workers",type=int,default=10)
    main(p.parse_args())

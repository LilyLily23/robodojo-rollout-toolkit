#!/usr/bin/env python3
"""Check OmniJev baseline and single-forward noul on matched RGB inputs."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backends import elapsed_ms, load_backend
from causal_frames import Timeline, load_window, open_replays, read_manifest
from omni_single import SingleNoul, compose_rgb
from score_replay import describe


def timed_score(backend, window):
    start = perf_counter_ns()
    score, _ = backend.score(window)
    return score, elapsed_ms(start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    os.environ["MSO_FLA"] = "0"
    if args.device == "cuda":
        import torch

        if torch.cuda.device_count() != 1:
            raise RuntimeError("Use one allocated device for this comparison")
    upstream = load_backend(Namespace(backend="omnijev", device=args.device, code_root=args.assets / "code",
                                      checkpoint=args.assets / "adapter", base_checkpoint=args.assets / "base"))
    single = SingleNoul(upstream)
    observations = []
    for episode in read_manifest(args.manifest)[:4]:
        timeline = Timeline.read(episode.directory / "timeline.csv")
        with ExitStack() as stack, TemporaryDirectory(prefix="tower-omni-equivalence-") as folder:
            cameras = open_replays(stack, episode, timeline, ("head",), packet_causal=True)
            for request in (5, 20, 500, 600):
                window = load_window(cameras, timeline, ("head",), request, 3, 5, "short", 320)
                images = [observation.images[0] for observation in window.observations]
                files = []
                for index, image in enumerate(images):
                    path = Path(folder, f"{index}.png")
                    image.save(path, compress_level=1)
                    files.append(path)
                original = upstream.compose(files) if len(files) > 1 else Image.open(files[0]).convert("RGB")
                if original.tobytes() != compose_rgb(images, single.grid).tobytes():
                    raise RuntimeError(f"The in-memory panel changed pixels in {episode.id}/{request}")
                if not observations or len(observations) % 2 == 0:
                    base, base_ms = timed_score(upstream, window)
                    fast, fast_ms = timed_score(single, window)
                else:
                    fast, fast_ms = timed_score(single, window)
                    base, base_ms = timed_score(upstream, window)
                observations.append({"id": episode.id, "request_step": request, "base": base, "single": fast,
                                     "base_backend_ms": base_ms, "single_backend_ms": fast_ms})
    maximum = max(abs(row["base"] - row["single"]) for row in observations)
    limit = 0.002 if args.device == "cpu" else 0.03
    if not math.isfinite(maximum) or maximum > limit:
        raise RuntimeError(f"Matched-input score difference {maximum:.4g} exceeds {limit:.4g}")
    print(json.dumps({"backend": args.device, "same_rgb_panels": len(observations), "max_absolute_score_difference": maximum,
                      "warm_backend_ms": {key: describe([row[key] for row in observations[1:]])
                                          for key in ("base_backend_ms", "single_backend_ms")},
                      "observations": observations}, indent=2))


if __name__ == "__main__":
    main()

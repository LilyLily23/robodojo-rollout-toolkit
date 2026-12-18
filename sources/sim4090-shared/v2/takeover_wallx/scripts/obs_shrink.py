#!/usr/bin/env python3
"""Transport-level observation shrinker (2026-10-28).

Why: each `update_obs` uploads 3 RGB frames. The RoboDojo camera layer delivers
480x640x3 uint8 frames => 2.76 MB per environment step. The WAN uplink of the
user's desktop is ~2.2 MB/s (measured: 4 parallel streams aggregate 2.4 MB/s),
while ssh tunnels to the A100 must carry every step, so a single worker is
hard-capped around 0.7-0.8 steps/s. The cluster nodes have ~10 MB/s to the
A100, but 4x fewer bytes helps everywhere.

Both policy adapters consume far less resolution than 480x640:
  * VPP2 composes a RoboDojo "T-shape" condition and finally resizes it to
    (240, 416) -- see policy/VPP2/upstream/src/vpp2/policy.py
    (`compose_training_condition`), with wrist cameras alone resized to
    240x240 and the whole composite downsampled to video_size.
  * Pi_05 (openpi) does resize_with_pad to 224x224.

So pre-shrinking the frames client-side before serialization is a pure
transport optimization: the obs schema is unchanged, the adapters still resize
to exactly the same target tensors, only the intermediate pixel grid is
coarser. Scientific protocols (2L budget / best-of-3 / T grid / experts) are
untouched.

Guard rails:
  * off by default (`RD_OBS_SHRINK=1`), caller opts in;
  * evaluated by an A/B action-equivalence probe before being enabled on the
    production line (see tasks/TOPIC notes / OPS_A100.md);
  * `INTER_AREA` averaging (the mathematically correct downscale), not
    nearest-neighbour.
"""
from __future__ import annotations

import os

import numpy as np

_FACTOR = max(1, int(os.environ.get("RD_OBS_SHRINK", "1") or 1))


def factor() -> int:
    return _FACTOR


def _resize_hwc(img: np.ndarray, f: int) -> np.ndarray:
    h, w = img.shape[:2]
    nh, nw = max(1, h // f), max(1, w // f)
    if nh == h and nw == w:
        return img
    import cv2  # available in both the RoboDojo conda env and the x1pro env

    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def shrink_obs(obs):
    """Downscale every camera RGB frame in an env observation dict in place.

    Handles the RoboDojo layout: obs["vision"][cam]["color"] = HxWx3 uint8.
    Also drops the stale "shape" metadata when present. Returns obs.
    """
    f = _FACTOR
    if f <= 1 or not isinstance(obs, dict):
        return obs
    vision = obs.get("vision")
    if not isinstance(vision, dict):
        return obs
    for cam_data in vision.values():
        if not isinstance(cam_data, dict):
            continue
        color = cam_data.get("color")
        if isinstance(color, np.ndarray) and color.ndim >= 2:
            cam_data["color"] = _resize_hwc(color, f)
            cam_data.pop("shape", None)
    return obs


if __name__ == "__main__":
    # self-test: synthetic obs, no sim needed
    h, w = 480, 640
    obs = {
        "vision": {
            "cam_head": {"color": np.zeros((h, w, 3), dtype=np.uint8), "shape": (h, w, 3)},
            "cam_left_wrist": {"color": np.zeros((h, w, 3), dtype=np.uint8)},
            "cam_right_wrist": {"color": np.zeros((h, w, 3), dtype=np.uint8)},
        },
        "state": {"joint": np.zeros(32)},
    }
    out = shrink_obs(obs)
    for name, cam in out["vision"].items():
        print(name, cam["color"].shape, "shape-meta" in cam)
    print("factor", factor())

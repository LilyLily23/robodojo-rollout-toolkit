#!/usr/bin/env python3
"""Compare RGB windows while guarding every MP4 packet beyond the request cutoff."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from causal_frames import FPS, Timeline, load_window, open_replays, read_manifest


class FuturePacket:
    """Retain a packet header. Future compressed image data cannot enter the decoder."""

    def __init__(self, packet):
        self.pts = packet.pts
        self.time_base = packet.time_base
        self.size = packet.size

    def decode(self):
        raise RuntimeError("A future packet reached libavcodec")


def guard(packets, timeline, cutoff):
    for packet in packets:
        if packet.size and timeline.frame_steps[int(packet.pts * packet.time_base * FPS)] > cutoff:
            yield FuturePacket(packet)
        else:
            yield packet


def rgb_window(episode, timeline, request, guarded):
    with ExitStack() as stack:
        cameras = open_replays(stack, episode, timeline, ("head",), packet_causal=True)
        camera, = cameras
        if guarded:
            camera.packets = guard(camera.packets, timeline, request - 1)
        window = load_window(cameras, timeline, ("head",), request, 3, 5, "short", 320)
        return [(item.step, sha256(item.images[0].tobytes()).hexdigest()) for item in window.observations]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    results = []
    for episode in read_manifest(args.manifest)[:4]:
        timeline = Timeline.read(episode.directory / "timeline.csv")
        for request in (5, timeline.last_step // 2, timeline.last_step):
            original = rgb_window(episode, timeline, request, guarded=False)
            checked = rgb_window(episode, timeline, request, guarded=True)
            if original != checked or any(step >= request for step, _ in checked):
                raise RuntimeError(f"Prefix RGB changed in {episode.id}/{request}")
            results.append({"id": episode.id, "request_step": request, "rgb_step_sha256": checked})
    print(json.dumps({"matched_windows": len(results), "windows": results}, indent=2))


if __name__ == "__main__":
    main()

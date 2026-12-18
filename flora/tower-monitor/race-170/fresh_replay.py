"""Schedule a single worker on newly decoded, packet-causal observations."""

from __future__ import annotations

import math
from collections import Counter
from contextlib import ExitStack
from time import perf_counter_ns

from backends import elapsed_ms
from causal_frames import FPS, Timeline, load_window, open_replays, request_steps
from score_replay import write_line


def replay_fresh(args, episode, backend, timing, first_call):
    views = ("head",)
    timeline = Timeline.read(episode.directory / "timeline.csv")
    order = request_steps(timeline.last_step, args.stride_steps, args.limit_requests)
    points, counts, records = [], Counter(), []
    busy_until = 0.0
    last_requested = -1
    with ExitStack() as stack:
        start = perf_counter_ns()
        cameras = open_replays(stack, episode, timeline, views, packet_causal=True)
        open_ms = elapsed_ms(start)
        camera, = cameras
        for request in order:
            start = perf_counter_ns()
            camera.advance(request - 1)
            latest = camera.latest_step
            packet_input_step = camera.packet_input_step
            if not latest <= packet_input_step < request:
                raise RuntimeError(f"Noncausal packet watermark {latest=}, {packet_input_step=}, {request=}")
            row = {"id": episode.id, "request_step": request, "packet_input_step": packet_input_step,
                   "decoded_step": latest}
            if latest < 0:
                row.update(status="no_frame")
            elif latest == last_requested:
                row.update(status="no_new_frame")
            elif request < busy_until:
                row.update(status="busy", busy_until_step=busy_until)
            else:
                window = load_window(cameras, timeline, views, request, args.frames, args.frame_gap,
                                     args.window, args.max_edge)
                if window is None or window.latest_step != latest:
                    raise RuntimeError("Decoded watermark and dispatched sample disagree")
                adapter_ms = elapsed_ms(start)
                model_start = perf_counter_ns()
                score, backend_timing = backend.score(window)
                backend_ms = elapsed_ms(model_start)
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError(f"Invalid risk score at {episode.id}/{request}")
                replay_ms = elapsed_ms(start)
                available = request + replay_ms * FPS / 1000.0
                points.append([latest, available, score])
                busy_until = available
                last_requested = latest
                row.update(status="scored", cold=first_call, input_step=latest, available_step=available,
                           adapter_ms=adapter_ms, backend_ms=backend_ms, replay_ms=replay_ms,
                           frame_to_score_ms=(request - latest) * 1000.0 / FPS + replay_ms,
                           inputs=[[item.frame_index, item.step] for item in window.observations],
                           backend_timing=backend_timing)
                first_call = False
                records.append(row)
            if "adapter_ms" not in row:
                row["adapter_ms"] = elapsed_ms(start)
            counts[row["status"]] += 1
            write_line(timing, row)
    episode_report = {"id": episode.id, "steps": timeline.last_step, "media_open_ms": open_ms,
                      "requests": dict(counts),
                      "scores_available_by_end": sum(point[1] <= timeline.last_step for point in points)}
    return {"id": episode.id, "points": points}, episode_report, records, first_call

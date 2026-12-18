"""Emit separate scores from actual RPCs and a causal threat dispatch clock."""

from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter_ns

import numpy as np

from captures import HORIZON, require
from readout import dispatch, scorer


STREAMS = ("threat_points", "loss_points", "terminal_points")


def replay(episode, warn, confirm, terminal, scheduler, *, timing=False):
    result = {"id": episode.id, "threat_points": [], "loss_points": []}
    if terminal is not None:
        result["terminal_points"] = []
    if episode.hidden is None:
        if timing:
            result.update(input_coverage="missing_same_rpc_hidden", policy_query_steps=[], query_audit=[],
                          last_query=None, terminal_steps_after_last_query=None, end_to_end_latency_ms=None)
        return result

    query_audit = []
    previous_h, previous_chunk = None, None
    for q, hidden, chunk, rpc in zip(episode.query.tolist(), episode.hidden, episode.chunks, episode.rpc_ids, strict=True):
        t0 = perf_counter_ns() if timing else 0
        args = (hidden, chunk, previous_h, previous_chunk)
        warning, loss = warn(*args), confirm(*args)
        terminal_score = terminal(*args) if terminal is not None else None
        require(np.isfinite(warning) and np.isfinite(loss) and (terminal_score is None or np.isfinite(terminal_score)),
                f"{episode.id}: nonfinite risk score")
        offset = dispatch(scheduler, chunk)
        require(0 <= offset < HORIZON, f"{episode.id}: threat plan outside its input action segment")
        due_at = q + offset
        emitted = due_at < episode.steps if offset else q <= episode.steps
        if emitted:
            result["threat_points"].append([q, due_at, warning])
        result["loss_points"].append([q, q, loss])
        if terminal_score is not None:
            result["terminal_points"].append([q, q, terminal_score])
        if timing:
            query_audit.append({"observed_at": q, "risk_available_at": q, "rpc_request_id": rpc,
                                "threat_score": warning, "loss_score": loss, "terminal_score": terminal_score,
                                "threat_plan_at": q, "threat_due_at": due_at,
                                "threat_emit_at": due_at if emitted else None,
                                "nominal_next_command_at": due_at + 1 if emitted and due_at < episode.steps else None,
                                "canceled_by_episode_end": not emitted,
                                "cpu_total_us": (perf_counter_ns() - t0) / 1000})
        previous_h, previous_chunk = hidden, chunk
    if timing:
        last = episode.query[-1].item()
        result.update(input_coverage="verified_pi05_same_rpc", policy_query_steps=episode.query.tolist(),
                      query_audit=query_audit, last_query=last, terminal_steps_after_last_query=episode.steps - last,
                      terminal_observed_by_rpc=last == episode.steps, end_to_end_latency_ms=None,
                      cpu_total_us_p50=float(np.percentile([q["cpu_total_us"] for q in query_audit], 50)),
                      cpu_total_us_p95=float(np.percentile([q["cpu_total_us"] for q in query_audit], 95)),
                      control_clock="synchronous_rpc", threat_emission="scheduled_tick" if scheduler else "rpc_reply")
    return result


def load_readouts(warn, confirm, terminal):
    return scorer(warn), scorer(confirm), scorer(terminal) if terminal is not None else None


def replay_all(episodes, warn, confirm, terminal, scheduler, *, timing=False):
    heads = load_readouts(warn, confirm, terminal)
    if timing:
        first = next((ep for ep in episodes if ep.hidden is not None), None)
        if first:
            for head in heads:
                if head is not None:
                    head(first.hidden[0], first.chunks[0], None, None)
            dispatch(scheduler, first.chunks[0])
    return {ep.id: replay(ep, *heads, scheduler, timing=timing) for ep in episodes}


def verify_prefix(episode, heads, scheduler):
    n = len(episode.query) // 2
    if n < 1:
        return 0
    cutoff = int(episode.query[n])
    prefix = replace(episode, steps=cutoff, query=episode.query[:n], hidden=episode.hidden[:n],
                     executed=episode.executed[:n], chunks=episode.chunks[:n], rpc_ids=episode.rpc_ids[:n])
    original = replay(episode, *heads, scheduler)
    shortened = replay(prefix, *heads, scheduler)
    terminal = replace(prefix, steps=int(prefix.query[-1]) + 1)
    early_stop = replay(terminal, *heads, scheduler)
    for name in STREAMS:
        if name not in shortened:
            continue
        require(shortened[name] == [point for point in original[name] if point[0] < cutoff],
                f"{episode.id}: removing a future RPC changed {name}")
        require(early_stop[name] == [point for point in shortened[name] if point[1] < terminal.steps],
                f"{episode.id}: earlier terminal event changed a past {name} point")
    return n


def points_digest(rows):
    stable = {key: {stream: row[stream] for stream in STREAMS if stream in row} for key, row in sorted(rows.items())}
    return sha256(json.dumps(stable, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

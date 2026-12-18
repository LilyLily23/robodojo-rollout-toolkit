#!/usr/bin/env python3
"""Verify one published tower capture against its policy RPCs and trajectory."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from uuid import UUID
from zipfile import BadZipFile

import numpy as np

from contract import (
    ACTION_DIM, ACTION_KEYS, ACTION_WIDTHS, CAMERAS, HIDDEN_DIM, HORIZON, PROTOCOL,
    TASK, Episode, check_policy_info, integer, pair_digest, parse_query,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_media(episode_dir, n_queries, success):
    suffix = "success" if success else "fail"
    files = [episode_dir / f"rollout_{camera}_{suffix}.mp4" for camera in CAMERAS]
    files.append(episode_dir / "objstate.npz")
    files.extend(episode_dir / "record" / f"q{i:04d}_{camera}.jpg"
                 for i in range(n_queries) for camera in CAMERAS)
    for path in files:
        require(path.is_file() and path.stat().st_size > 0, f"missing or empty {path}")


def validate_episode(episode_dir, *, expected=None, media=False):
    episode_dir = Path(episode_dir)
    ep = json.loads((episode_dir / "episode.json").read_text(encoding="utf-8"))
    identity = Episode.from_dict(ep)
    require(expected is None or identity == expected, f"existing episode has different identity: {identity}")
    require(ep["task"] == TASK and ep["sim_layout_seed"] == identity.layout, "episode task or layout seed mismatch")
    capture = ep["capture"]
    require(capture["protocol"] == PROTOCOL and tuple(capture["action_keys"]) == ACTION_KEYS,
            "episode capture protocol or action key order mismatch")
    policy = check_policy_info(ep["policy"])
    steps = integer(ep["steps"], "steps", 1, 1200)
    n = integer(capture["n_queries"], "n_queries", 1, 1200)
    record_dir = episode_dir / "record"

    with (np.load(record_dir / "chunks.npz", allow_pickle=False) as chunks_npz,
          np.load(record_dir / "whitebox.npz", allow_pickle=False) as whitebox_npz,
          np.load(episode_dir / "traj.npz", allow_pickle=False) as traj):
        chunks = chunks_npz["chunks"]
        hidden = whitebox_npz["hidden"]
        require(chunks.shape == (n, HORIZON, ACTION_DIM) and chunks.dtype == np.float64 and np.isfinite(chunks).all(),
                f"invalid chunks shape/dtype/values: {chunks.shape} {chunks.dtype}")
        require(hidden.shape == (n, HIDDEN_DIM) and hidden.dtype == np.float32 and np.isfinite(hidden).all(),
                f"invalid hidden shape/dtype/values: {hidden.shape} {hidden.dtype}")
        indices = np.arange(n, dtype=np.int64)
        starts = indices * HORIZON
        for key, wanted in (("query_step", starts), ("query_index", indices)):
            for npz in (chunks_npz, whitebox_npz):
                actual = npz[key]
                require(actual.dtype == np.int64 and np.array_equal(actual, wanted), f"invalid {key}")
        counts = chunks_npz["executed_count"]
        require(counts.dtype == np.int64 and np.array_equal(counts, np.diff(np.append(starts, steps)))
                and np.all((counts >= 1) & (counts <= HORIZON)), "invalid executed_count or incomplete trajectory")
        ages, scores = chunks_npz["chunk_age"], chunks_npz["score"]
        require(ages.dtype == np.int64 and np.array_equal(ages, np.zeros(n, dtype=np.int64)), "invalid chunk_age")
        require(scores.dtype == np.float64 and scores.shape == (n,) and not np.isinf(scores).any(), "invalid score")
        meta_expected = {
            **asdict(identity), "task": TASK, "sim_layout_seed": identity.layout,
            "capture_protocol": PROTOCOL, "episode_id": capture["episode_id"], "n_queries": n, "policy": policy,
        }
        for npz in (chunks_npz, whitebox_npz):
            meta = npz["meta_json"]
            require(meta.shape == () and json.loads(str(meta)) == meta_expected, "capture metadata mismatch")
        for key in ("rpc_request_id", "pair_sha256"):
            actual = chunks_npz[key]
            require(actual.shape == (n,) and actual.dtype.kind == "U" and np.array_equal(actual, whitebox_npz[key]),
                    f"RPC alignment mismatch in {key}")
        request_ids = chunks_npz["rpc_request_id"].tolist()
        require(len(set(request_ids)) == n and all(str(UUID(rid)) == rid for rid in request_ids),
                "invalid or duplicate RPC request ID")
        digests = chunks_npz["pair_sha256"]
        for index, step in enumerate(starts):
            query = parse_query(identity.query(capture["episode_id"], index, int(step)))
            require(digests[index] == pair_digest(query, chunks[index], hidden[index]),
                    f"RPC pair digest mismatch at query {index} (control step {step})")
        executed = []
        for key, width in zip(ACTION_KEYS, ACTION_WIDTHS):
            values = traj[f"action_{key}"]
            require(values.shape == (steps, width) and np.isfinite(values).all(), f"invalid trajectory commands for {key}")
            executed.append(values)
        expected_actions = np.concatenate([row[:count] for row, count in zip(chunks, counts)], axis=0)
        require(np.array_equal(np.concatenate(executed, axis=1), expected_actions),
                "policy chunk prefixes differ from commands passed to env.take_action")
        k = policy["sample_k"]
        if k > 1:
            samples = whitebox_npz["action_samples"]
            require(samples.shape == (n, k, HORIZON, ACTION_DIM) and samples.dtype == np.float32
                    and np.isfinite(samples).all() and np.array_equal(samples[:, 0], chunks.astype(np.float32)),
                    "auxiliary action sample schema or primary sample mismatch")
        else:
            require("action_samples" not in whitebox_npz.files, "unexpected auxiliary samples for sample_k=1")
    if media:
        _check_media(episode_dir, n, ep["success"])
    return {"round": identity.round, "selector": identity.selector, "layout": identity.layout,
            "policy_seed": identity.policy_seed, "queries": n, "executed_steps": steps,
            "chunks_shape": [n, HORIZON, ACTION_DIM], "hidden_shape": [n, HIDDEN_DIM],
            "sample_k": k, "episode_id": capture["episode_id"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--media", action="store_true", help="also check the stock media and objstate files exist")
    args = parser.parse_args()
    try:
        print(json.dumps(validate_episode(args.episode_dir, media=args.media), sort_keys=True))
    except (ValueError, KeyError, TypeError, OSError, EOFError, BadZipFile) as exc:
        print(f"capture validation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

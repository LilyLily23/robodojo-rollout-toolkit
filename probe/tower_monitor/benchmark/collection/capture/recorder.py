"""Pair WebSocket responses with the commands passed through the stock farm loop."""

from dataclasses import asdict
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from contract import (
    ACTION_DIM, ACTION_KEYS, HORIZON, INFER_METHOD, INFO_METHOD, PROTOCOL,
    REQUEST_FIELD, canonical_chunk, check_hidden, check_policy_info, pair_digest,
)


class EpisodeRecorder:
    def __init__(self, episode, driver_sha256):
        self.episode = episode
        self.episode_id = uuid4().hex
        self.driver_sha256 = driver_sha256
        self.policy_info = None
        self.requests = []
        self.digests = []
        self.chunks = []
        self.hidden = []
        self.samples = []

    def infer(self, client, obs, query_index, query_step):
        if query_index != len(self.requests):
            raise ValueError(f"received out-of-order query index {query_index}")
        if self.policy_info is None:
            self.policy_info = check_policy_info(client.call(func_name=INFO_METHOD))
        query = self.episode.query(self.episode_id, query_index, query_step)
        # Use the stock request path with the production frame ID and deduplicated
        # reconnects. The header sits next to vision so its image codec still runs.
        response = client._run(client._client.call(
            INFER_METHOD, {**obs, REQUEST_FIELD: query},
            trial_id=client.trial_id, action_case_id=client.action_case_id,
            repeat_index=client.repeat_index, step=query_step,
        ))
        if (response.step != query_step or response.trial_id != client.trial_id
                or response.evaluation_id != client._client.config.evaluation_id
                or response.action_case_id != client.action_case_id
                or response.repeat_index != client.repeat_index
                or not response.request_id or response.request_id in self.requests):
            raise ValueError(f"WebSocket frame does not match query {query_index}")
        result = response.payload.get("result")
        if response.payload.get("ok") is not True or not isinstance(result, dict) or result.get("query") != query:
            raise ValueError(f"policy response does not echo query {query_index}")
        actions = result["actions"]
        chunk = canonical_chunk(actions)
        hidden = check_hidden(result["hidden"])
        digest = pair_digest(query, chunk, hidden)
        if result.get("pair_sha256") != digest:
            raise ValueError(f"policy response digest disagrees at query {query_index}")
        sample_k = self.policy_info["sample_k"]
        if sample_k > 1:
            samples = np.asarray(result["action_samples"])
            if (samples.dtype != np.float32 or samples.shape != (sample_k, HORIZON, ACTION_DIM)
                    or not np.isfinite(samples).all() or not np.array_equal(samples[0], chunk.astype(np.float32))):
                raise ValueError(f"invalid auxiliary samples at query {query_index}")
            self.samples.append(samples)
        self.requests.append(response.request_id)
        self.digests.append(digest)
        self.chunks.append(chunk)
        self.hidden.append(hidden)
        return actions

    def finish(self, ep_dir, rec_dir, ep, action_keys, chunks, query_steps, chunk_ages, scores):
        if not self.requests or self.policy_info is None:
            raise ValueError("episode ended without any captured policy query")
        if tuple(action_keys) != ACTION_KEYS:
            raise ValueError(f"stock recorder changed its action key order: {action_keys}")
        record_dir = Path(rec_dir)
        if record_dir != Path(ep_dir) / "record":
            raise ValueError("episode and capture records must use the same staging directory")
        chunks = np.asarray(chunks, dtype=np.float64)
        if not np.array_equal(chunks, np.stack(self.chunks)):
            raise ValueError("farm action chunks differ from the matching RPC responses")
        query_steps = np.asarray(query_steps, dtype=np.int64)
        n_queries = len(self.requests)
        counts = np.diff(np.append(query_steps, ep["steps"]))
        meta = {
            **asdict(self.episode), "task": ep["task"], "sim_layout_seed": self.episode.layout,
            "capture_protocol": PROTOCOL, "episode_id": self.episode_id,
            "n_queries": n_queries, "policy": self.policy_info,
        }
        shared = dict(query_step=query_steps, query_index=np.arange(n_queries, dtype=np.int64),
                      rpc_request_id=np.asarray(self.requests), pair_sha256=np.asarray(self.digests),
                      meta_json=np.array(json.dumps(meta, sort_keys=True)))
        record_dir.mkdir(exist_ok=True)
        np.savez_compressed(
            record_dir / "chunks.npz", **shared, chunks=chunks, executed_count=counts,
            chunk_age=np.asarray(chunk_ages, dtype=np.int64),
            score=np.asarray([np.nan if v is None else v for v in scores], dtype=np.float64),
        )
        whitebox = dict(shared, hidden=np.stack(self.hidden))
        if self.samples:
            whitebox["action_samples"] = np.stack(self.samples)
        np.savez_compressed(record_dir / "whitebox.npz", **whitebox)
        ep.update(asdict(self.episode), sim_layout_seed=self.episode.layout, policy=self.policy_info)
        ep["capture"] = {
            "protocol": PROTOCOL, "episode_id": self.episode_id, "n_queries": n_queries,
            "action_keys": list(action_keys), "stock_farm_sha256": self.driver_sha256,
        }
        (Path(ep_dir) / "episode.json").write_text(json.dumps(ep, indent=2) + "\n", encoding="utf-8")

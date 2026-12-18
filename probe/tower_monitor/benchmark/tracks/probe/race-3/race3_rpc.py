"""Variable-cadence capture over a separate RPC method and explicit RNG domains."""

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
from time import perf_counter_ns
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parents[2]
CAPTURE = BENCHMARK / "collection" / "capture"
sys.path.insert(0, str(CAPTURE))
from contract import Episode, check_hidden, check_policy_info, canonical_chunk, integer, pair_digest

METHOD = "race3_capture_infer"
INFO = "race3_capture_info"
SCHEMA = "tower-pi05-variable-cadence/v1"
HEADER = "_tower_variable_capture"


def make_query(identity, episode_uuid, call_index, step, stream):
    if stream not in ("drive", "shadow", "rebuild", "branch", "shadow-stock-noise", "branch-stock-noise"):
        raise ValueError("Invalid RPC stream")
    integer(step, "observation step", 0, 1200)
    integer(call_index, "call index", 0, 1200)
    if len(episode_uuid) != 32 or any(c not in "0123456789abcdef" for c in episode_uuid):
        raise ValueError("Invalid episode UUID")
    if stream == "rebuild" and call_index * 50 != step:
        raise ValueError("Rebuild stream expects original q50 sampling indices")
    if stream == "branch" and step % 50 == 0:
        raise ValueError("Branch noise is reserved for off-grid drive queries")
    if stream in ("shadow-stock-noise", "branch-stock-noise") and (step % 50 == 0 or call_index != step // 50):
        raise ValueError("The paired off-grid query uses the original active chunk's stock seed index")
    return identity.query(episode_uuid, call_index, step) | {"schema": SCHEMA, "stream": stream}


def parse_query(raw):
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ValueError("Expected race-3 query header")
    read = make_query(Episode.from_dict(raw), raw["episode_id"], raw["query_index"], raw["query_step"], raw["stream"])
    if read != raw:
        raise ValueError("Unrecognized fields in race-3 query header")
    return read


def observation_digest(encoded):
    parts = {"prompt": hashlib.sha256(json.dumps(encoded["prompt"], ensure_ascii=False).encode()).hexdigest()}
    fields = {"state": np.asarray(encoded["state"], dtype="<f4")} | dict(encoded["images"])
    for name, values in sorted(fields.items()):
        block = np.ascontiguousarray(values)
        digest = hashlib.sha256(json.dumps([name, block.dtype.str, block.shape]).encode())
        digest.update(block)
        parts[name] = digest.hexdigest()
    aggregate = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
    return aggregate, parts


class TimedPolicy:
    def __init__(self, stock):
        self.stock = stock
        self.force_noise = os.environ.get("RACE3_EXPLICIT_NOISE", "0") == "1"

    def reset(self):
        return self.stock.reset()

    def race3_capture_info(self):
        return {"schema": SCHEMA, "stock": self.stock.capture_info(), "explicit_noise": self.force_noise,
                "drive_rng": "stock sequential index", "shadow_rng": "stock q floor index, fold_in shadow domain and step",
                "branch_rng": "stock q floor index, separate fold_in domain and step for executed off-grid commands",
                "shadow_stock_noise_rng": "repeat the currently issued stock q50 chunk noise for a paired off-grid observation"}

    def race3_capture_infer(self, observations):
        import jax
        from sampler import extra_sample_rng, query_rng

        start = perf_counter_ns()
        q = parse_query(observations.get(HEADER))
        if q["stream"] in ("shadow-stock-noise", "branch-stock-noise") and not self.force_noise:
            raise ValueError("The paired off-grid RPC requires the shared prior to be explicitly passed to π0.5")
        rng_index = q["query_index"]
        if q["stream"] in ("shadow", "branch"):
            rng_index = q["query_step"] // 50
        rng = query_rng(q["policy_seed"], rng_index)
        if q["stream"] == "shadow":
            rng = extra_sample_rng(rng, q["query_step"] + 1)
        if q["stream"] == "branch":
            rng = jax.random.fold_in(jax.random.fold_in(rng, np.uint32(0x4252414E)), np.uint32(q["query_step"] + 1))
        key = np.asarray(jax.random.key_data(rng), dtype=np.uint32).tolist()
        encoded = self.stock._encode_observation(observations)
        obs_sha256, obs_parts = observation_digest(encoded)
        sample_key = jax.random.split(rng)[1]
        diagnostic_noise = np.asarray(jax.random.normal(sample_key, (1, 50, 32)))
        noise_sha256 = hashlib.sha256(diagnostic_noise.astype("<f4", copy=False)).hexdigest()
        sample_start = perf_counter_ns()
        actions, _, hidden = self.stock._sampler.infer(encoded, rng, noise=diagnostic_noise if self.force_noise else None)
        commands = self.stock._unpack_actions(actions)
        chunk = canonical_chunk(commands)
        hidden = check_hidden(hidden)
        found = pair_digest(q, chunk, hidden)
        stop = perf_counter_ns()
        return {"query": q, "actions": commands, "hidden": hidden, "pair_sha256": found,
                "server_compute_ms": (stop - start) / 1e6, "server_model_ms": (stop - sample_start) / 1e6,
                "rng_index": rng_index, "query_key_uint32": key, "encoded_observation_sha256": obs_sha256,
                "observation_components_sha256": obs_parts, "noise_sha256": noise_sha256, "explicit_noise": self.force_noise}


def invoke(client, observation, header):
    start_utc = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    start = perf_counter_ns()
    frame = client._run(client._client.call(METHOD, observation | {HEADER: header}, trial_id=client.trial_id,
                   action_case_id=client.action_case_id, repeat_index=client.repeat_index, step=header["query_step"]))
    receipt = perf_counter_ns()
    result = frame.payload.get("result")
    if (frame.payload.get("ok") is not True or not isinstance(result, dict) or result.get("query") != header
            or frame.step != header["query_step"] or frame.trial_id != client.trial_id
            or frame.evaluation_id != client._client.config.evaluation_id or frame.action_case_id != client.action_case_id
            or frame.repeat_index != client.repeat_index or not frame.request_id):
        raise ValueError(f"RPC failure or mismatched race-3 reply at step {header['query_step']}")
    chunks, hidden = canonical_chunk(result["actions"]), check_hidden(result["hidden"])
    if pair_digest(header, chunks, hidden) != result["pair_sha256"]:
        raise ValueError("RPC reply digest mismatch")
    available = perf_counter_ns()
    audit = {"query": header, "observed_at": header["query_step"], "available_at": header["query_step"],
             "rpc_id": frame.request_id, "pair_sha256": result["pair_sha256"], "rng_index": result["rng_index"],
             "clock": "simulation waits on synchronous RPC", "started_utc": start_utc,
             "send_monotonic_ns": start, "receive_monotonic_ns": receipt, "validated_monotonic_ns": available,
             "client_rpc_ms": (receipt - start) / 1e6, "client_ready_ms": (available - start) / 1e6,
             "server_compute_ms": result["server_compute_ms"], "server_model_ms": result["server_model_ms"],
             "encoded_observation_sha256": result.get("encoded_observation_sha256"),
             "observation_components_sha256": result.get("observation_components_sha256"),
             "query_key_uint32": result.get("query_key_uint32"), "noise_sha256": result.get("noise_sha256"),
             "explicit_noise": result.get("explicit_noise")}
    return result["actions"], chunks, hidden, audit


def server_info(client):
    out = client.call(func_name=INFO)
    if out.get("schema") != SCHEMA:
        raise ValueError("Unexpected live policy protocol")
    check_policy_info(out["stock"])
    if out["stock"]["sample_k"] != 1:
        raise ValueError("This race-3 protocol uses one action sample per query")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("serve", "ready"))
    p.add_argument("port", type=int)
    a = p.parse_args()
    integer(a.port, "port", 1, 65535)
    if a.mode == "ready":
        from client_server.ws.model_client import WsModelClient

        with WsModelClient(url=f"ws://127.0.0.1:{a.port}", evaluation_id="race3-ready",
                           trial_id="race3-ready", max_connect_attempts=1, connect_timeout_s=2,
                           handshake_timeout_s=3, request_timeout_s=4) as client:
            print(json.dumps(server_info(client), sort_keys=True), flush=True)
        return
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from server import make_model

    logging.basicConfig(level=logging.INFO)
    model = TimedPolicy(make_model())
    print(json.dumps(model.race3_capture_info(), sort_keys=True), flush=True)
    asyncio.run(PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=a.port)).serve_forever())


if __name__ == "__main__":
    main()

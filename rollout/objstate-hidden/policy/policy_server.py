#!/usr/bin/env python3
"""Serve the warm historical Pi0.5 model with same-forward hidden sidecars."""

import argparse
import asyncio
from copy import copy
import json
import logging
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.protocol.exceptions import ErrorCode, WsError
from client_server.ws.protocol.messages import MessageType
from XPolicyLab.utils.process_data import decode_obs_images

from sidecar import Episode, clock, write_query


class EpisodeCapture:
    def __init__(self, stock_model, sampler, new_rng, work, task):
        self.stock_model = stock_model
        self.sampler = sampler
        self.new_rng = new_rng
        self.work = work
        self.task = task
        self.episode = None
        self.next_query = 0

    def reset(self):
        self.episode = None
        episode = Episode.load(self.work, self.task)
        hidden = episode.probe_path / "hidden"
        if hidden.exists() and any(hidden.iterdir()):
            raise ValueError(f"Episode probe path already contains hidden captures: {hidden}")
        self.stock_model.policy._rng = self.new_rng(episode.policy_seed)
        self.stock_model.reset()
        self.episode = episode
        self.next_query = 0
        logging.info("Reset trained policy for %s and seed %d", episode.identity, episode.policy_seed)

    def update_obs(self, observation):
        return self.stock_model.update_obs(observation)

    def capture_action(self, frame, timing, observation):
        episode = self.episode
        if episode is None:
            raise WsError(ErrorCode.INVALID_FRAME, "Reset the episode before querying the policy")
        identity = frame.payload.get("probe_query")
        index = self.next_query
        expected = episode.query_identity(index)
        if (
            not isinstance(identity, dict)
            or identity.keys() != expected.keys()
            or any(type(identity[key]) is not type(value) or identity[key] != value for key, value in expected.items())
            or (frame.message_type == MessageType.CALL and frame.step != index)
        ):
            raise WsError(
                ErrorCode.INVALID_FRAME,
                f"Expected probe_query {expected!r}, got {identity!r} (step {frame.step})",
            )
        if not episode.probe_path.parent.is_dir():
            raise FileNotFoundError(episode.probe_path.parent)
        if observation is not None:
            self.stock_model.update_obs(observation)

        # Let the historical adapter perform its normal observation slicing and
        # action unpacking. Its query-local copy records the packed output of
        # the one OpenPI policy call that supplies the simulator's action.
        adapter = copy(self.stock_model)
        captured = None

        def infer(obs, **kwargs):
            nonlocal captured
            if captured is not None:
                raise RuntimeError("One captured action RPC must run exactly one policy inference")
            outputs, hidden = self.sampler.infer(obs, **kwargs)
            captured = (outputs["actions"], hidden)
            return outputs

        adapter.policy = SimpleNamespace(infer=infer)
        policy = self.stock_model.policy
        rng = policy._rng
        try:
            result = adapter.get_action()
            timing = timing | clock("action_ready")
            if captured is None:
                raise RuntimeError("Action RPC did not invoke the instrumented policy")
            actions, hidden = captured
            chunk, timing = write_query(
                episode,
                index,
                rpc={
                    "request_id": frame.request_id,
                    "evaluation_id": frame.evaluation_id,
                    "trial_id": frame.trial_id,
                    "step": frame.step,
                    "type": frame.message_type.value,
                },
                timing=timing,
                hidden=hidden,
                actions=actions,
            )
        except Exception:
            # A failed capture produced no controller-visible action. Keep the
            # historical RNG at the same cursor for this logical query.
            policy._rng = rng
            raise
        self.next_query += 1
        return result, {"probe_query": expected, "probe_timing": timing, "probe_chunk": chunk}


class ProbePolicyServer(PolicyServer):
    async def _handle_call(self, frame):
        name = frame.payload.get("func_name")
        if name == "get_action":
            if frame.payload.get("obs") is not None:
                raise WsError(ErrorCode.INVALID_FRAME, "get_action must use a preceding update_obs")
            return await self._handle_action(frame, MessageType.CALL_RESULT)
        if name != "update_obs" or "probe_query" in frame.payload:
            raise WsError(ErrorCode.INVALID_FRAME, "Probe trials support CALL.update_obs and CALL.get_action")
        return await super()._handle_call(frame)

    async def _handle_infer(self, frame):
        return await self._handle_action(frame, MessageType.INFER_RESULT)

    async def _handle_action(self, frame, response_type):
        timing = clock("request_received")
        atomic = frame.message_type == MessageType.INFER
        observation = None
        if atomic:
            observation = frame.payload.get("observation")
            if observation is None:
                raise WsError(ErrorCode.INVALID_FRAME, "infer payload missing observation")
            try:
                observation = await asyncio.to_thread(decode_obs_images, observation)
            except ValueError as exc:
                raise WsError(ErrorCode.INVALID_FRAME, str(exc)) from exc

        start = time.perf_counter()
        try:
            result, probe = await self._call_model_method(self.model.capture_action, frame, timing, observation)
        except WsError:
            raise
        except Exception as exc:
            raise WsError(ErrorCode.INFER_FAILED if atomic else ErrorCode.CALL_FAILED, str(exc)) from exc
        payload = {"actions": result} if atomic else {"ok": True, "result": result}
        payload.update(probe, latency_ms=(time.perf_counter() - start) * 1000.0)
        return self._reply(frame, response_type, payload)


def load_policy(source, checkpoint, task):
    import yaml
    from XPolicyLab.policy.Pi_05.model import Model

    with (source / "XPolicyLab/policy/Pi_05/deploy.yml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config.update(
        bench_name="RoboDojo",
        task_name=task,
        ckpt_name="RoboDojo-sim-arx_x5-joint-0",
        env_cfg_type="arx_x5",
        seed=0,
        policy_name="Pi_05",
        checkpoint_path=str(checkpoint),
        action_type="joint",
        action_dim=14,
    )
    model = Model(config)
    if model.policy._is_pytorch_model:
        raise RuntimeError("Expected the JAX Pi_05 checkpoint")
    return model


async def serve(model, work):
    server = ProbePolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
    await server.start()
    ready = work / "ready-port"
    pending = ready.with_suffix(".tmp")
    pending.write_text(server.url.rsplit(":", 1)[1] + "\n", encoding="utf-8")
    pending.replace(ready)
    try:
        await asyncio.Future()
    finally:
        await server.stop()


def verify_equivalence(model, sampler, observation_path, noise_path, rng):
    import numpy as np
    from client_server.ws.protocol.codec import decode_frame
    from XPolicyLab.policy.Pi_05.model import slice_stacked_obs

    # The observation file is one msgpack map with an `observation` field
    # using the same codec and camera representation as WS INFER.
    obs = decode_frame(observation_path.read_bytes())["observation"]
    model.update_obs(decode_obs_images(obs))
    encoded = slice_stacked_obs(model.observation_window, 0)
    with noise_path.open("rb") as handle:
        noise = np.load(handle, allow_pickle=False)
    model_shape = (model.policy._model.action_horizon, model.policy._model.action_dim)
    if (
        not isinstance(noise, np.ndarray)
        or noise.dtype != np.float32
        or noise.shape not in (model_shape, (1, *model_shape))
    ):
        raise ValueError(f"Equivalence noise must be a float32 .npy array of shape {model_shape} (optional batch of one)")
    return sampler.verify_equivalence(encoded, rng=rng, noise=noise)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("task")
    parser.add_argument("work", type=Path)
    parser.add_argument("--equivalence-observation", type=Path)
    parser.add_argument("--equivalence-noise", type=Path)
    parser.add_argument("--equivalence-seed", type=int, default=0)
    args = parser.parse_args()
    if (args.equivalence_observation is None) != (args.equivalence_noise is None):
        parser.error("equivalence requires both the observation msgpack and noise .npy files")
    if not 0 <= args.equivalence_seed < 2**32:
        parser.error("equivalence seed must be a uint32 integer")

    import jax

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hidden.sampler import PolicySampler

    model = load_policy(args.source, args.checkpoint, args.task)
    sampler = PolicySampler(model.policy)
    if args.equivalence_observation is not None:
        summary = verify_equivalence(
            model, sampler, args.equivalence_observation, args.equivalence_noise, jax.random.key(args.equivalence_seed)
        )
        print(json.dumps(summary, allow_nan=False))
        return int(not summary["bitwise_equal"])
    asyncio.run(serve(EpisodeCapture(model, sampler, jax.random.key, args.work, args.task), args.work))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())

"""CPU tests using current OpenPI and RoboDojo modules with a small JAX model."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from uuid import uuid4

import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np
from client_server.ws.model_client import WsModelClient
from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from openpi.models.model import IMAGE_KEYS
from openpi.models.pi0 import Pi0
from openpi.policies.policy import Policy
from XPolicyLab.policy.Pi_05.model import encode_obs, unpack_robot_state
from XPolicyLab.utils.process_data import decode_obs_images, encode_image_bit, get_robot_action_dim_info

from contract import (
    ACTION_DIM, ACTION_KEYS, ACTION_WIDTHS, CAMERAS, CHECKPOINT_NAME, CHECKPOINT_STEP, FLOW_STEPS,
    HIDDEN_DIM, HORIZON, NATIVE_DIM, NORM_REPO, PROTOCOL, REQUEST_FIELD, RNG_SCHEME, TASK, TRAIN_CONFIG,
    Episode, canonical_chunk,
)
from recorder import EpisodeRecorder
from sampler import PolicySampler, query_rng
from server import CaptureModel
from validate import validate_episode


class TinyExpert(nnx.Module):
    class module:
        embed_dtype = "bfloat16"

    def __call__(self, tokens, *, mask, positions, kv_cache=None, adarms_cond=None):
        prefix, suffix = tokens
        if suffix is None:
            return [prefix, None], jnp.mean(prefix, axis=1, keepdims=True)
        hidden = jnp.tanh(suffix + kv_cache + adarms_cond[1]).astype(jnp.bfloat16)
        return [None, hidden], None


class TinyPi05(nnx.Module):
    sample_actions = Pi0.sample_actions
    action_horizon = HORIZON
    action_dim = NATIVE_DIM

    def __init__(self):
        rngs = nnx.Rngs(4)
        self.PaliGemma = nnx.Dict(llm=TinyExpert())
        self.action_in_proj = nnx.Linear(NATIVE_DIM, HIDDEN_DIM, rngs=rngs)
        self.action_out_proj = nnx.Linear(HIDDEN_DIM, NATIVE_DIM, rngs=rngs)

    def embed_prefix(self, obs):
        color = obs.images[IMAGE_KEYS[0]][:, 0, 0, 0]
        value = (obs.state[:, 0] + color)[:, None, None]
        return (jnp.broadcast_to(value, (len(color), 2, HIDDEN_DIM)),
                jnp.ones((len(color), 2), bool), jnp.zeros(2, bool))

    def embed_suffix(self, obs, actions, time):
        return (self.action_in_proj(actions), jnp.ones(actions.shape[:2], bool),
                jnp.arange(HORIZON) == 0, time[:, None, None])


def to_model_inputs(obs):
    return {"state": np.pad(obs["state"], (0, NATIVE_DIM - ACTION_DIM)),
            "image": {key: img.transpose(1, 2, 0) for key, img in zip(IMAGE_KEYS, obs["images"].values())},
            "image_mask": {key: np.array(True) for key in IMAGE_KEYS}}


def to_actions(outputs):
    return {"actions": outputs["actions"][:, :ACTION_DIM] * np.float32(1.25)}


def raw_observation():
    image = np.full((224, 224, 3), 120, np.uint8)
    return {"state": {key: np.zeros(width, np.float32) for key, width in zip(ACTION_KEYS, ACTION_WIDTHS)},
            "vision": {key: {"color": encode_image_bit(image)} for key in CAMERAS},
            "instruction": "Build a tower."}


def make_capture(sampler, k):
    stock = SimpleNamespace(action_type="joint", robot_action_dim_info=get_robot_action_dim_info("arx_x5"))
    info = {
        "protocol": PROTOCOL, "task": TASK, "checkpoint_name": CHECKPOINT_NAME,
        "checkpoint_step": CHECKPOINT_STEP, "checkpoint_path": "/test/59999", "train_config_name": TRAIN_CONFIG,
        "norm_repo": NORM_REPO, "rng": RNG_SCHEME, "denoise_steps": FLOW_STEPS,
        "action_horizon": HORIZON, "action_dim": ACTION_DIM, "native_action_dim": NATIVE_DIM,
        "hidden_dim": HIDDEN_DIM, "action_type": "joint", "sample_k": k, "prng_impl": "threefry2x32",
        "policy_sha256": {"test_fixture": "0" * 64}, "checkpoint_sha256": {"test_fixture": "0" * 64},
        "server_id": uuid4().hex,
    }
    return CaptureModel(stock, sampler, encode_obs, unpack_robot_state, info)


class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "cpu":
            raise RuntimeError("set CUDA_VISIBLE_DEVICES= and JAX_PLATFORMS=cpu for these tests")
        cls.sampler = PolicySampler(Policy(TinyPi05(), transforms=[to_model_inputs], output_transforms=[to_actions]))

    def test_stock_loop_and_sequential_keys(self):
        episode_seed = 2**32 - 1
        key = jax.random.key(np.uint32(episode_seed))
        for index in range(12):
            np.testing.assert_array_equal(jax.random.key_data(query_rng(episode_seed, index)), jax.random.key_data(key))
            key, _ = jax.random.split(key)
        model = make_capture(self.sampler, 1)
        obs = model._encode_observation(decode_obs_images(raw_observation()))
        rng = query_rng(episode_seed, 2)
        noise = np.random.default_rng(1).standard_normal((HORIZON, NATIVE_DIM), dtype=np.float32)
        stock, native_stock, _ = self.sampler.infer(obs, rng, noise=noise, hidden=False)
        captured, native_captured, hidden = self.sampler.infer(obs, rng, noise=noise)
        np.testing.assert_array_equal(native_stock, native_captured)
        np.testing.assert_array_equal(stock, captured)
        self.assertEqual(hidden.shape, (HIDDEN_DIM,))
        self.assertGreater(float(np.linalg.norm(hidden)), 0)

    def test_websocket_recording_and_validation(self):
        model = make_capture(self.sampler, 3)

        async def run():
            server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
            await server.start()
            try:
                await asyncio.to_thread(self._record_and_check, server.url)
            finally:
                await server.stop()

        asyncio.run(run())

    def _record_and_check(self, url):
        episode = Episode("r03", 1, 54, 2**32 - 1)
        other = Episode("r04", 1, 54, 42)
        collector = EpisodeRecorder(episode, "0" * 64)
        parallel = EpisodeRecorder(other, "0" * 64)
        repeat = EpisodeRecorder(episode, "0" * 64)
        obs = raw_observation()
        config = dict(url=url, action_case_id="build_tower_case", repeat_index=3)
        with (WsModelClient(**config, evaluation_id="cpu-test", trial_id="cell-a") as client,
              WsModelClient(**config, evaluation_id="cpu-test-other", trial_id="cell-b") as client_other):
            client.call(func_name="reset")
            chunk0 = canonical_chunk(collector.infer(client, obs, 0, 0))
            alternate = canonical_chunk(parallel.infer(client_other, obs, 0, 0))
            client_other.call(func_name="reset")
            chunk1 = canonical_chunk(collector.infer(client, obs, 1, HORIZON))
            repeated = canonical_chunk(repeat.infer(client_other, obs, 0, 0))
        self.assertFalse(np.array_equal(chunk0, alternate))
        np.testing.assert_array_equal(chunk0, repeated)
        self.assertFalse(np.array_equal(collector.samples[0][0], collector.samples[0][1]))
        baseline = make_capture(self.sampler, 1)
        for index, (chunk, hidden) in enumerate(zip(collector.chunks, collector.hidden)):
            query = episode.query(uuid4().hex, index, index * HORIZON)
            flat = decode_obs_images(raw_observation())
            one = baseline.capture_infer({**flat, REQUEST_FIELD: query})
            np.testing.assert_array_equal(chunk, canonical_chunk(one["actions"]))
            np.testing.assert_array_equal(hidden, one["hidden"])

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = root / "record"
            record.mkdir()
            for q in range(2):
                for cam in CAMERAS:
                    (record / f"q{q:04d}_{cam}.jpg").write_bytes(b"synthetic fixture")
            for cam in CAMERAS:
                (root / f"rollout_{cam}_fail.mp4").write_bytes(b"synthetic fixture")
            (root / "objstate.npz").write_bytes(b"synthetic fixture")
            ep = dict(task=TASK, success=False, steps=HORIZON + 3)
            collector.finish(root, record, ep, ACTION_KEYS, [chunk0, chunk1], [0, HORIZON], [0, 0], [0.0, None])
            stacked = np.concatenate([chunk0, chunk1[:3]], axis=0)
            boundaries = np.cumsum(ACTION_WIDTHS)[:-1]
            columns = {f"action_{key}": data for key, data in zip(ACTION_KEYS, np.split(stacked, boundaries, axis=1))}
            np.savez(root / "traj.npz", **columns)
            summary = validate_episode(root, expected=episode, media=True)
            self.assertEqual(summary["chunks_shape"], [2, HORIZON, ACTION_DIM])
            self.assertEqual(summary["hidden_shape"], [2, HIDDEN_DIM])
            self.assertEqual(summary["executed_steps"], HORIZON + 3)
            self.assertEqual(summary["sample_k"], 3)

            mutated_traj = {key: value.copy() for key, value in columns.items()}
            mutated_traj[f"action_{ACTION_KEYS[0]}"][1, 1] += 1
            np.savez(root / "traj.npz", **mutated_traj)
            with self.assertRaisesRegex(ValueError, "prefixes differ"):
                validate_episode(root)
            np.savez(root / "traj.npz", **columns)
            with np.load(record / "whitebox.npz", allow_pickle=False) as data:
                arrays = dict(data)
            arrays["hidden"] = arrays["hidden"][::-1]
            np.savez(record / "whitebox.npz", **arrays)
            with self.assertRaisesRegex(ValueError, "RPC pair digest mismatch"):
                validate_episode(root)


if __name__ == "__main__":
    unittest.main(verbosity=2)

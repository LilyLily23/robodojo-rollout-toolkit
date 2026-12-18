"""CPU checks for the live websocket path and sidecar storage format."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest import IsolatedAsyncioTestCase, TestCase

from ml_dtypes import bfloat16
import numpy as np

from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from client_server.ws.protocol.exceptions import ErrorCode, WsError
from client_server.ws.protocol.messages import MessageType
from XPolicyLab.policy.Pi_05.model import Model
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from policy_server import EpisodeCapture, PolicyServerConfig, ProbePolicyServer
from sidecar import ARRAY_SPECS, BF16_SHAPES, decode_bf16_bits, _storage_arrays


def hidden_fixture():
    hidden = {
        name: np.arange(np.prod(shape), dtype=np.uint16).reshape(shape).view(bfloat16)
        for name, shape in BF16_SHAPES.items()
    }
    hidden.update({
        name: np.zeros(shape, dtype=dtype)
        for name, (shape, dtype) in ARRAY_SPECS.items() if name != "predicted_actions"
    })
    return hidden


class StockStub:
    def __init__(self):
        self._rng = None

    def infer(self, obs):
        # Expose both the live policy RNG and the exact observation selected
        # by the unmodified RoboDojo adapter, with a precision sentinel.
        actions = np.arange(700, dtype=np.float64).reshape(50, 14) + self._rng + obs["state"][0] + 1e-9
        self._rng += 1
        return {"actions": actions}


class CaptureStub:
    def __init__(self, policy):
        self.policy = policy
        self.calls = []
        self.bad_capture = False
        self.hidden = hidden_fixture()

    def infer(self, obs):
        assert "probe_query" not in obs
        self.calls.append((self.policy._rng, obs["state"][0]))
        result = self.policy.infer(obs)
        if self.bad_capture:
            return result, self.hidden | {"vlm_pooled": np.zeros((1,), dtype=bfloat16)}
        return result, self.hidden


def stock_adapter(policy):
    adapter = Model.__new__(Model)
    adapter.policy = policy
    adapter.action_type = "joint"
    adapter.robot_action_dim_info = get_robot_action_dim_info("arx_x5")
    adapter.reset()
    return adapter


def observation(value):
    return {
        "state": np.full(14, value, dtype=np.float32),
        "images": {
            name: np.zeros((3, 2, 2), dtype=np.uint8)
            for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")
        },
        "instruction": "place the cube",
    }


class SidecarTest(TestCase):
    def test_all_bf16_bit_patterns_survive_archive(self):
        hidden = hidden_fixture()
        words = np.arange(2**16, dtype=np.uint16)
        hidden["vlm_pooled"].view(np.uint16).flat[: words.size] = words
        arrays = _storage_arrays(hidden, np.zeros((50, 14), dtype=np.float64))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "roundtrip.npz"
            np.savez(path, **arrays)
            with np.load(path, allow_pickle=False) as loaded:
                for name in BF16_SHAPES:
                    self.assertEqual(loaded[name].dtype.str, "<u2")
                    recovered = decode_bf16_bits(loaded[name])
                    self.assertEqual(recovered.dtype, np.dtype(bfloat16))
                    np.testing.assert_array_equal(recovered.view(np.uint16), hidden[name].view(np.uint16))


class TransportTest(IsolatedAsyncioTestCase):
    def context(self, layout, seed):
        identity = {"round": "round-03", "task": "build_tower", "selector": 0, "layout": layout}
        self.probe = self.work / f"attempt-{layout}" / "build_tower" / "selector0" / f"layout{layout}" / "probe"
        self.probe.parent.mkdir(parents=True)
        (self.work / "episode-seed").write_text(str(seed), encoding="utf-8")
        (self.work / "episode-probe.json").write_text(
            json.dumps(identity | {"dataset": "canary", "policy_seed": seed, "probe_path": str(self.probe)}),
            encoding="utf-8",
        )
        return identity

    async def asyncSetUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.identity = self.context(layout=0, seed=784)
        self.policy = StockStub()
        self.sampler = CaptureStub(self.policy)
        capture = EpisodeCapture(stock_adapter(self.policy), self.sampler, int, self.work, "build_tower")
        server = ProbePolicyServer(capture, PolicyServerConfig(host="127.0.0.1", port=0))
        await server.start()
        self.addAsyncCleanup(server.stop)
        self.client = PolicyEvalClient(PolicyEvalClientConfig(url=server.url, evaluation_id="test-eval"))
        await self.client.connect()
        self.addAsyncCleanup(self.client.close)

    async def action(self, index, *, atomic=False, request_id=None):
        identity = self.identity | {"query_idx": index}
        if atomic:
            return await self.client.request(MessageType.INFER, {"observation": observation(4), "probe_query": identity})
        return await self.client.request(
            MessageType.CALL, {"func_name": "get_action", "probe_query": identity},
            trial_id="trial", step=index, _request_id=request_id,
        )

    def check_record(self, response, index, seed, value, used_key, request_start):
        self.assertEqual(response.payload["probe_query"], self.identity | {"query_idx": index})
        chunk = self.probe / response.payload["probe_chunk"]
        self.assertEqual(chunk.name, f"query-{index:06d}")
        record = json.loads((chunk / "query.json").read_text(encoding="utf-8"))
        self.assertEqual(record["policy_seed"], seed)
        self.assertEqual(record["query_idx"], index)
        self.assertEqual(record["rpc"]["request_id"], response.request_id)
        self.assertEqual(record["rpc"]["step"], response.step)
        self.assertEqual(record["rpc"]["type"], "infer" if used_key == "actions" else "call")
        self.assertEqual(record["timing"], response.payload["probe_timing"])
        clock_values = [request_start] + [record["timing"][f"{mark}_monotonic_ns"] for mark in (
            "request_received", "action_ready", "capture_written",
        )] + [time.monotonic_ns()]
        self.assertEqual(clock_values, sorted(clock_values))

        control = StockStub()
        control._rng = seed + index
        baseline = stock_adapter(control)
        baseline.update_obs(observation(value))
        baseline_actions = baseline.get_action()
        returned = response.payload[used_key]
        self.assertEqual(len(returned), 50)
        packed = []
        for result, stock in zip(returned, baseline_actions, strict=True):
            for key in stock:
                np.testing.assert_array_equal(result[key], stock[key])
            packed.append(np.concatenate([result[key] for key in (
                "left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state",
            )]))
        with np.load(chunk / "arrays.npz", allow_pickle=False) as arrays:
            self.assertEqual(record["arrays"]["predicted_actions"]["storage_dtype"], "<f8")
            np.testing.assert_array_equal(arrays["predicted_actions"], packed)

    async def test_seeded_cursor_dual_protocol_and_deduplication(self):
        await self.client.reset(trial_id="trial")
        self.assertFalse(self.probe.exists())
        await self.client.call("update_obs", observation(1), trial_id="trial")
        with self.assertRaises(WsError) as error:
            await self.action(1)
        self.assertEqual(error.exception.code, ErrorCode.INVALID_FRAME)
        self.assertEqual(self.sampler.calls, [])

        self.sampler.bad_capture = True
        with self.assertRaises(WsError) as error:
            await self.action(0)
        self.assertEqual(error.exception.code, ErrorCode.CALL_FAILED)
        self.assertEqual(self.policy._rng, 784)
        self.assertFalse(self.probe.exists())
        self.sampler.bad_capture = False
        start = time.monotonic_ns()
        first = await self.action(0, request_id="same-query")
        self.check_record(first, 0, 784, 1, "result", start)
        duplicate = await self.action(0, request_id="same-query")
        self.assertEqual(duplicate.payload["probe_timing"], first.payload["probe_timing"])
        with self.assertRaises(WsError) as error:
            await self.action(0)
        self.assertEqual(error.exception.code, ErrorCode.INVALID_FRAME)

        # Historical per-control-step update calls between chunks must leave
        # both the logical action index and the model RNG untouched.
        await self.client.call("update_obs", observation(2), trial_id="trial", step=1)
        await self.client.call("update_obs", observation(3), trial_id="trial", step=1)
        start = time.monotonic_ns()
        second = await self.action(1)
        self.check_record(second, 1, 784, 3, "result", start)
        start = time.monotonic_ns()
        third = await self.action(2, atomic=True)
        self.check_record(third, 2, 784, 4, "actions", start)
        self.assertEqual(third.step, 0)
        self.assertEqual(self.sampler.calls, [(784, 1), (784, 1), (785, 3), (786, 4)])
        self.assertEqual(sorted(path.name for path in (self.probe / "hidden").iterdir()),
                         ["query-000000", "query-000001", "query-000002"])

        self.identity = self.context(layout=1, seed=992)
        await self.client.reset(trial_id="trial")
        start = time.monotonic_ns()
        fresh = await self.action(0, atomic=True)
        self.check_record(fresh, 0, 992, 4, "actions", start)
        self.assertEqual(self.sampler.calls[-1], (992, 4))


if __name__ == "__main__":
    import unittest

    unittest.main()

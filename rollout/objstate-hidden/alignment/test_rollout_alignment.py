"""CPU test the actual native and instrumented action loops with a short final chunk."""

import ast
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from client_server.ws.model_client import WsModelClient
from client_server.ws.protocol.client import PolicyEvalClient
from client_server.ws.protocol.messages import MessageType
from rollout_alignment import CAMERAS, TIMING_KEYS, RolloutAlignment
from run_aligned_farm import instrument


HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / "checks/legacy-driver-reference.txt"


class FakeSim:
    num_envs = 1

    def __init__(self, events):
        self.events = events
        self.take_action_cnt = [0]
        self.sim = SimpleNamespace(_sim_step_counter=500, physics_dt=0.01)
        self.video_writers = {0: {cam: SimpleNamespace(n_frames=0, fps=25.0) for cam in CAMERAS}}

    def get_obs(self):
        step = self.take_action_cnt[0]
        self.events.append(("observe", step))
        for writer in self.video_writers[0].values():
            writer.n_frames += 1
        return {"step": step}

    def take_action(self, action):
        self.events.append(("execute", action))
        self.take_action_cnt[0] += 1
        self.sim._sim_step_counter += 2
        if self.is_episode_end():
            self.get_obs()  # The native simulator writes a terminal video frame.

    def is_episode_end(self):
        return self.take_action_cnt[0] == 4


class FakeWire(PolicyEvalClient):
    def __init__(self, events):
        self.events = events
        self.calls = []
        self.action_queries = 0

    async def request(self, message_type, payload, **headers):
        self.calls.append((message_type, payload, headers))
        if payload.get("func_name") == "update_obs":
            self.events.append(("update_obs", payload["obs"]))
            return SimpleNamespace(payload={"result": None})
        # Distinct values make reordered/repeated executed actions observable.
        actions = [self.action_queries * 10 + i for i in range(3)]
        self.action_queries += 1
        if message_type == MessageType.CALL:
            self.events.append((payload["func_name"],))
            result_key = "result"
        else:
            self.events.append(("infer", payload["observation"]))
            result_key = "actions"
        response = {result_key: actions}
        if "probe_query" in payload:
            identity = payload["probe_query"]
            response.update(probe_query=identity, probe_timing=dict.fromkeys(TIMING_KEYS, 1),
                            probe_chunk=f"hidden/query-{identity['query_idx']:06d}")
        return SimpleNamespace(step=headers.get("step", 0), request_id=f"wire-{self.action_queries}", payload=response)


class FakeClient(WsModelClient):
    trial_id = "historical-farm"
    action_case_id = "historical-case"
    repeat_index = None

    def __init__(self, events):
        self._step = 0
        self._client = FakeWire(events)

    def infer(self, obs):
        return self._run(self._client.infer(obs)).payload["actions"]

    @staticmethod
    def _run(coroutine):
        return asyncio.run(coroutine)


def run_loop(source, atomic, alignment=None):
    tree = ast.parse(source)
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.While)]
    if len(loops) != 1:
        raise AssertionError("Expected exactly one native farm rollout loop")
    code = compile(ast.Module(body=loops, type_ignores=[]), str(REFERENCE), "exec")
    events = []
    env = FakeSim(events)
    env.video_writers[0]["cam_right_wrist"].n_frames = 2  # Camera-specific prior frame count.
    client = FakeClient(events)
    if alignment is not None:
        alignment.start_episode(env, alignment.probe_path.parent, "build_tower", 1, 7)
    scope = {
        "step": 0, "query_idx": 0, "hook_done": False, "env": env, "mc": client, "_probe": alignment,
        "RECORD": False, "USE_INFER": atomic, "replay_acts": None, "step_hook": None,
        "shrink_obs": lambda obs: {"shrunk": obs}, "snap_set": set(), "obj_steps": set(),
        "args": SimpleNamespace(objstate_every=1), "obj_rec": None, "cur_score": lambda env: 0,
        "acts": [], "states": [], "ees": [], "score_curve": [], "robots": [], "ARM_KEYS": [], "GRIP_KEYS": [],
    }
    exec(code, scope)
    return events, client._client.calls


class AlignmentTest(unittest.TestCase):
    def test_native_and_instrumented_execution_match(self):
        original = REFERENCE.read_text(encoding="utf-8")
        patched = instrument(REFERENCE)
        compile(patched, str(REFERENCE), "exec")
        for atomic in (False, True):
            with self.subTest(atomic=atomic), tempfile.TemporaryDirectory(dir=HERE) as directory:
                attempt = Path(directory)
                cell = attempt / "build_tower/selector1/layout7"
                cell.mkdir(parents=True)
                manifest = attempt / "episode-probe.json"
                manifest.write_text(json.dumps({"round": "round-01", "task": "build_tower", "selector": 1,
                                                "layout": 7, "policy_seed": 1234, "dataset": "probe-test",
                                                "probe_path": str(cell / "probe")}))
                alignment = RolloutAlignment(manifest)
                args = SimpleNamespace(task="build_tower", selector=1, step_hook="takeover.py", replay_traj=None,
                                       objstate=True, objstate_every=1, objstate_steps="", out=directory)
                with self.assertRaisesRegex(ValueError, "no action hooks"):
                    alignment.validate_args(args, [7])
                args.step_hook = None
                alignment.validate_args(args, [7])
                resume_state = alignment.create_env(lambda config, app, **kw: kw["resume_state"], None, None)
                self.assertEqual(resume_state, {"save_dir": str(attempt / ".robodojo-eval")})
                native_events, native_wires = run_loop(original, atomic)
                events, wires = run_loop(patched, atomic, alignment)
                self.assertEqual(native_events, events)
                self.assertEqual(len(wires), len(native_wires))
                query_indices = []
                for wire, native_wire in zip(wires, native_wires, strict=True):
                    message_type, payload, headers = wire
                    payload = dict(payload)
                    probe = payload.pop("probe_query", None)
                    self.assertEqual((message_type, payload), native_wire[:2])
                    native_headers = native_wire[2]
                    if payload.get("func_name") == "update_obs":
                        self.assertIsNone(probe)
                        self.assertEqual(headers, native_headers)
                    else:
                        self.assertIsNotNone(probe)
                        query_indices.append(probe["query_idx"])
                        # INFER uses defaults implicitly in the overlay and explicitly in the stock helper.
                        effective_headers = {"step": 0, "trial_id": None, "action_case_id": None, "repeat_index": None}
                        effective_headers.update(headers)
                        self.assertEqual(effective_headers, native_headers)
                self.assertEqual(query_indices, [0, 1])
                with self.assertRaisesRegex(RuntimeError, "Missing finalized historical RGB stream"):
                    alignment.commit({"steps": 4, "success": True}, cell)
                self.assertFalse((cell / "probe/alignment.jsonl").exists())
                for cam in CAMERAS:
                    (cell / f"rollout_{cam}_success.mp4").write_bytes(b"test finalized video")
                alignment.commit({"steps": 4, "success": True}, cell)
                rows = [json.loads(line) for line in (cell / "probe/alignment.jsonl").read_text().splitlines()]
                self.assertEqual([row["control_step"] for row in rows], [0, 3])
                self.assertEqual([(row["executed_start_step"], row["executed_end_step"]) for row in rows],
                                 [(0, 3), (3, 4)])
                self.assertEqual([row["predicted_steps"] for row in rows], [3, 3])
                self.assertEqual([row["physics_step"] for row in rows], [500, 506])
                self.assertAlmostEqual(rows[0]["sim_time_s"], 5.0)
                self.assertAlmostEqual(rows[1]["sim_time_s"], 5.06)
                self.assertEqual([row["video_frames"]["cam_head"]["frame_idx"] for row in rows], [0, 4])
                self.assertEqual([row["video_frames"]["cam_right_wrist"]["frame_idx"] for row in rows], [2, 6])
                self.assertEqual([row["request_id"] for row in rows], ["wire-1", "wire-2"])
                self.assertTrue(all(row["request_monotonic_ns"] <= row["response_monotonic_ns"] for row in rows))


if __name__ == "__main__":
    unittest.main()

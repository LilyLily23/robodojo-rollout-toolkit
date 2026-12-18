"""CPU regression of the actual farm loop with staged policy responses."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from adaptive import Cadence
from adaptive_farm import STAGE, AdaptiveAlignment, adaptive_source

sys.path.insert(0, str(STAGE / "alignment"))
import test_rollout_alignment as fixture
from rollout_alignment import TIMING_KEYS

RUN = Path(__file__).resolve().parent / "run-20261202"


class Sim(fixture.FakeSim):
    def is_episode_end(self):
        return self.take_action_cnt[0] == 77


class Wire(fixture.FakeWire):
    async def request(self, kind, payload, **header):
        if payload.get("func_name") == "update_obs":
            return await super().request(kind, payload, **header)
        self.calls.append((kind, payload, header))
        identity = payload["probe_query"]
        index = identity["query_idx"]
        chunk = f"hidden/query-{index:06d}"
        path = self.probe_path / chunk / "arrays.npz"
        path.parent.mkdir(parents=True)
        plan = np.broadcast_to(np.arange(50, dtype=np.float32)[:, None] + 100 * index, (50, 14))
        np.savez(path, predicted_actions=plan, ae_pooled=np.zeros((19, 10, 1024), dtype=np.uint16))
        key = "actions" if kind == fixture.MessageType.INFER else "result"
        response = {key: list(range(100 * index, 100 * index + 50)), "probe_query": identity,
                    "probe_timing": dict.fromkeys(TIMING_KEYS, 1), "probe_chunk": chunk}
        return SimpleNamespace(step=header.get("step", 0), request_id=f"wire-{index}", payload=response)


class AdaptiveExecutionTest(unittest.TestCase):
    def test_with_original_loop_and_transport(self):
        torch.set_num_threads(1)
        results = json.loads((RUN / "results.json").read_text())
        source = adaptive_source(fixture.REFERENCE)
        compile(source, str(fixture.REFERENCE), "exec")
        for atomic in (False, True):
            for prefix in (50, 25, None):
                with self.subTest(atomic=atomic, prefix=prefix), tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    cell = root / "build_tower/selector1/layout7"
                    cell.mkdir(parents=True)
                    metadata = root / "episode-probe.json"
                    metadata.write_text(json.dumps({"round": "round-03", "task": "build_tower", "selector": 1,
                                                    "layout": 7, "policy_seed": 123, "dataset": "probe-test",
                                                    "probe_path": str(cell / "probe")}))
                    recorder = AdaptiveAlignment(metadata, results, RUN / "SAFE-LSTM.pt", fixed_prefix=prefix)
                    if prefix is None:
                        recorder.cadence = Cadence(0., 0.)
                    execute = prefix or 10
                    wire = type("TestWire", (Wire,), {"probe_path": recorder.probe_path})
                    with patch.object(fixture, "FakeSim", Sim), patch.object(fixture, "FakeWire", wire):
                        events, _ = fixture.run_loop(source, atomic, recorder)
                    positions = list(range(0, 77, execute))
                    self.assertEqual([row["control_step"] for row in recorder.rows], positions)
                    self.assertEqual([row["executed_end_step"] for row in recorder.rows], positions[1:] + [77])
                    self.assertEqual([row["tce_overlap_steps"] for row in recorder.rows], [0] + [50 - execute] * (len(positions) - 1))
                    commands = [value for event, value in (event for event in events if event[0] == "execute")]
                    self.assertEqual(commands, [i * 100 + j for i, start in enumerate(positions)
                                                for j in range(min(77 - start, execute))])
                    for row in recorder.rows:
                        self.assertLessEqual(row["response_monotonic_ns"], row["score_ready_monotonic_ns"])
                        self.assertLessEqual(row["score_ready_monotonic_ns"], row["first_command_monotonic_ns"])

    def test_only_one_low_query_of_hysteresis(self):
        cadence = Cadence(.5, .6)
        readings = ((.7, .7), (.1, .1), (.1, .1), (.1, .8), (.9, .1))
        self.assertEqual([cadence.choose({"a25": a25, "a50": a50})[0] for a25, a50 in readings],
                         [10, 25, 50, 25, 25])


if __name__ == "__main__":
    unittest.main()

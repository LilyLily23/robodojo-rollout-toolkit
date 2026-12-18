"""Verify mixed variable-prefix execution on the original farm loop with fake RPC."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from live import V2Alignment
from adaptive_farm import STAGE, adaptive_source
from online import CadenceV2

sys.path.insert(0, str(STAGE / "alignment"))
import test_rollout_alignment as fixture
from rollout_alignment import TIMING_KEYS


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
        numbers = np.arange(50, dtype=np.float32) + 100 * index
        actions = np.repeat(numbers[:, None], 14, axis=1)
        np.savez(path, predicted_actions=actions, vlm_pooled=np.zeros((19, 4, 2048), dtype=np.uint16))
        key = "actions" if kind == fixture.MessageType.INFER else "result"
        response = {key: numbers.tolist(), "probe_query": identity,
                    "probe_timing": dict.fromkeys(TIMING_KEYS, 1), "probe_chunk": chunk}
        return SimpleNamespace(step=header.get("step", 0), request_id=f"wire-{index}", payload=response)


def verify(root):
    torch.set_num_threads(1)
    source = adaptive_source(fixture.REFERENCE)
    compile(source, str(fixture.REFERENCE), "exec")
    checks = 0
    for atomic in (False, True):
        for mode in (50, 25, "adaptive"):
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                probe_path = folder / "build_tower/selector1/layout7/probe"
                probe_path.parent.mkdir(parents=True)
                metadata = folder / "episode.json"
                metadata.write_text(json.dumps({"round": "round-03", "task": "build_tower",
                    "selector": 1, "layout": 7, "policy_seed": 7, "dataset": "v2-cpu-test",
                    "probe_path": str(probe_path)}))
                hook = V2Alignment(metadata, root, "flexible", fixed=None if mode == "adaptive" else mode)
                if mode == "adaptive":
                    params = hook.probe.release["policies"]["flexible"]["params"]
                    hook.cadence = CadenceV2({"params": params | {"near_scale": .0}, "cutoff": -1.})
                wire = type("TestWire", (Wire,), {"probe_path": probe_path})
                with patch.object(fixture, "FakeSim", Sim), patch.object(fixture, "FakeWire", wire):
                    events, _ = fixture.run_loop(source, atomic, hook)
                cut = 10 if mode == "adaptive" else mode
                queries = list(range(0, 77, cut))
                assert [q["control_step"] for q in hook.rows] == queries
                assert [q["executed_end_step"] for q in hook.rows] == queries[1:] + [77]
                assert [q["tce_overlap_steps"] for q in hook.rows] == [0] + [50 - cut] * (len(queries)-1)
                issued = [event[1] for event in events if event[0] == "execute"]
                expected = [100 * i + j for i, start in enumerate(queries) for j in range(min(77 - start, cut))]
                np.testing.assert_array_equal(issued, expected)
                history_end = queries[-1]
                expected_tail = ([0] * max(0, 50-history_end) + expected[:history_end])[-50:]
                np.testing.assert_array_equal(hook.probe.history[:, 0], expected_tail)
                assert all(x["response_monotonic_ns"] <= x["score_ready_monotonic_ns"]
                           <= x["prefix_ready_monotonic_ns"] <= x["first_command_monotonic_ns"] for x in hook.rows)
                checks += 1
    print(f"{checks} farm-loop cases passed with contiguous issued actions and verified RPC timing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    verify(parser.parse_args().release)

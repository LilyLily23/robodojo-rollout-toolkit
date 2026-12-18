"""Check the staged rollout publication boundary with an Isaac hard-exit stub."""

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from contract import Episode
from validate import validate_episode


STOCK_FARM_STUB = '''\
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from contract import ACTION_DIM, ACTION_KEYS, ACTION_WIDTHS, CAMERAS, HIDDEN_DIM, HORIZON, pair_digest
from test_capture import make_capture

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path)
args, _ = parser.parse_known_args()
episode = _capture.episode
ep_dir = episode.path(args.out)
rec_dir = ep_dir / "record"
rec_dir.mkdir(parents=True)
chunk = np.zeros((HORIZON, ACTION_DIM), dtype=np.float64)
hidden = np.ones(HIDDEN_DIM, dtype=np.float32)
query = episode.query(_capture.episode_id, 0, 0)
_capture.policy_info = make_capture(None, 1).capture_info()
_capture.requests.append(str(uuid4()))
_capture.digests.append(pair_digest(query, chunk, hidden))
_capture.chunks.append(chunk)
_capture.hidden.append(hidden)

for _ in range(1):
    if False:
        actions = mc.infer(obs)
    if True:
        ep = {"task": "build_tower", "success": False, "steps": 3}
        ACT_KEYS_ALL = ACTION_KEYS
        RECORD = True
        rec_chunks, rec_qsteps, rec_ages, rec_score = [chunk], [0], [0], [0.0]
        if RECORD and rec_chunks:
            np.savez_compressed(
                os.path.join(rec_dir, "chunks.npz"),
                chunks=np.asarray(rec_chunks, dtype=np.float64),
                query_step=np.asarray(rec_qsteps, dtype=np.int64),
                chunk_age=np.asarray(rec_ages, dtype=np.int64),
                score=np.asarray([np.nan if v is None else v for v in rec_score], dtype=np.float64),
            )
        splits = np.split(chunk[:3], np.cumsum(ACTION_WIDTHS)[:-1], axis=1)
        np.savez(ep_dir / "traj.npz", **{f"action_{key}": value for key, value in zip(ACTION_KEYS, splits)})
        np.savez(ep_dir / "objstate.npz", steps=[1, 2, 3])
        for cam in CAMERAS:
            (rec_dir / f"q0000_{cam}.jpg").write_bytes(b"fixture")
            if episode.layout == 7 or cam != CAMERAS[-1]:
                (ep_dir / f"rollout_{cam}_fail.mp4").write_bytes(b"fixture")


def hard_close():
    print("[stub] Isaac close exits process", flush=True)
    os._exit(0)


env = SimpleNamespace(close=lambda: print("[stub] env closed", flush=True))
simulation_app = SimpleNamespace(close=hard_close)
try:
    env.close()
except Exception:
    pass
simulation_app.close()
raise AssertionError("hard_close unexpectedly returned")
'''


class FarmCloseTests(unittest.TestCase):
    def test_publish_before_isaac_can_hard_exit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            driver = root / "farm_stub.py"
            driver.write_text(STOCK_FARM_STUB, encoding="utf-8")
            farm = Path(__file__).with_name("farm.py")
            output = root / "output"
            good = Episode("r03", 0, 7, 1234)
            bad = Episode("r03", 0, 8, 5678)

            def run(identity):
                return subprocess.run(
                    [sys.executable, "-Bu", str(farm), str(driver), str(output), "6410", json.dumps(asdict(identity))],
                    capture_output=True, text=True, timeout=20,
                )

            passed = run(good)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertLess(passed.stdout.index("[stub] env closed"), passed.stdout.index('"outcome": "published"'))
            self.assertLess(passed.stdout.index('"outcome": "published"'), passed.stdout.index("[stub] Isaac close"))
            self.assertEqual(validate_episode(good.path(output), expected=good, media=True)["executed_steps"], 3)

            failed = run(bad)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("missing or empty", failed.stderr)
            self.assertNotIn("[stub] Isaac close", failed.stdout)
            self.assertFalse(bad.path(output).exists())
            retained, = (output / ".capture-staging").glob("s0-l8-*")
            self.assertTrue((bad.path(retained) / "record/whitebox.npz").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)

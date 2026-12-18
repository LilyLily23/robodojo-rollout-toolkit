"""Collect action-RPC alignment without driving the simulator or codec."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import time


CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
IDENTITY_KEYS = ("round", "task", "selector", "layout", "query_idx")
TIMING_KEYS = {
    f"{event}_{clock}_ns"
    for event in ("request_received", "action_ready", "capture_written")
    for clock in ("monotonic", "unix")
}


class RolloutAlignment:
    def __init__(self, metadata_path: Path):
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key in ("round", "task", "dataset", "probe_path"):
            value = self.metadata[key]
            if not isinstance(value, str) or not value:
                raise ValueError(f"Missing probe metadata string {key}")
        for key in ("selector", "layout", "policy_seed"):
            value = self.metadata[key]
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid probe metadata integer {key}")
        self.probe_path = Path(self.metadata["probe_path"])
        if not self.probe_path.is_absolute():
            raise ValueError("Probe output path must be absolute")
        self.rows = []
        self.observation = None
        self.pending = None
        self.env = None
        self.eval_scratch = None
        self.committed = False

    def validate_args(self, args, layouts):
        expected = (self.metadata["task"], self.metadata["selector"], [self.metadata["layout"]])
        if (args.task, args.selector, layouts) != expected:
            raise ValueError("Historical driver task, selector, or layout disagrees with probe metadata")
        if args.step_hook or args.replay_traj:
            raise ValueError("The autonomous probe requires a live policy and no action hooks")
        if not args.objstate or args.objstate_every != 1 or args.objstate_steps:
            raise ValueError("The autonomous probe requires continuous --objstate capture")
        out = Path(args.out)
        if not out.is_absolute():
            raise ValueError("The probe requires an absolute private --out directory")
        cell = out / args.task / f"selector{args.selector}" / f"layout{layouts[0]}"
        if self.probe_path.resolve() != (cell / "probe").resolve():
            raise ValueError("Probe output must belong to the historical episode directory")
        self.eval_scratch = out / ".robodojo-eval"
        if (self.probe_path / "alignment.jsonl").exists():
            raise FileExistsError(self.probe_path / "alignment.jsonl")

    def create_env(self, create_eval_env, config, app):
        # EvalEnv reads this native override before sweeping/opening video writers.
        return create_eval_env(config, app, resume_state={"save_dir": str(self.eval_scratch)})

    @staticmethod
    def encode_verdict_value(value):
        from types import MethodType

        if (isinstance(value, MethodType) and value.__module__ == 'env.reward_manager.func_parser'
                and value.__qualname__.endswith('.select_label_by_zmin')):
            return {'callable': f'{value.__module__}.{value.__qualname__}'}
        raise TypeError(f'Cannot serialize verdict value of type {type(value).__name__}')

    def start_episode(self, env, ep_dir, task, selector, layout):
        if self.env is not None or env.num_envs != 1:
            raise RuntimeError("A probe simulator invocation must collect a single layout and environment")
        expected = tuple(self.metadata[key] for key in ("task", "selector", "layout"))
        if (task, selector, layout) != expected:
            raise ValueError("Historical episode does not match requested probe identity")
        if self.probe_path.resolve() != (Path(ep_dir) / "probe").resolve():
            raise ValueError("Probe output must belong to the historical episode directory")
        if int(env.take_action_cnt[0]) != 0:
            raise RuntimeError("Episode must start with zero control steps")
        self.env = env

    def _frame_counts(self):
        return {cam: writer.n_frames for cam, writer in self.env.video_writers.get(0, {}).items()}

    def observe(self, step):
        """Return the exact native observation and locate its RGB frames in the writers."""
        if self.observation is not None or self.pending is not None:
            raise RuntimeError("Previous query was not closed before capturing the next observation")
        if int(self.env.take_action_cnt[0]) != step:
            raise RuntimeError("Query observation control step disagrees with the simulator")
        before = self._frame_counts()
        obs = self.env.get_obs()
        writers = self.env.video_writers.get(0, {})
        frames = {}
        for cam in CAMERAS:
            writer = writers.get(cam)
            if writer is None or writer.n_frames != before.get(cam, 0) + 1:
                raise RuntimeError(f"Query observation produced no unique {cam} video frame at step {step}")
            fps = float(writer.fps)
            if not math.isfinite(fps) or fps <= 0:
                raise RuntimeError(f"Invalid video frame rate for {cam}")
            frames[cam] = {"frame_idx": int(writer.n_frames) - 1, "video_fps": fps}
        sim = self.env.sim
        physics_step = int(sim._sim_step_counter)
        physics_dt = float(sim.physics_dt)
        if physics_step < 0 or not math.isfinite(physics_dt) or physics_dt <= 0:
            raise RuntimeError("Invalid Isaac Lab physics clock")
        self.observation = {
            "control_step": step,
            "physics_step": physics_step,
            "physics_dt_s": physics_dt,
            "sim_time_s": physics_step * physics_dt,
            "video_frames": frames,
        }
        return obs

    def query(self, client, query_idx, *, atomic=False, obs=None):
        from client_server.ws.protocol.messages import MessageType

        if self.observation is None or query_idx != len(self.rows):
            raise RuntimeError("Action RPC must have a corresponding observation and sequential query index")
        identity = {key: self.metadata[key] for key in IDENTITY_KEYS if key != "query_idx"}
        identity["query_idx"] = query_idx
        if atomic:
            # Match the historical direct _client.infer(obs): default step and no trial headers.
            message_type = MessageType.INFER
            payload = {"observation": obs, "probe_query": identity}
            header = {}
            result_key = "actions"
            rpc = "INFER"
        else:
            # Match WsModelClient.call('get_action'), including step increments and no obs payload.
            if client._step != query_idx:
                raise RuntimeError("Native get_action step disagrees with probe query index")
            message_type = MessageType.CALL
            payload = {"func_name": "get_action", "probe_query": identity}
            header = {
                "trial_id": client.trial_id,
                "action_case_id": client.action_case_id,
                "repeat_index": client.repeat_index,
                "step": client._step,
            }
            result_key = "result"
            rpc = "CALL.get_action"

        request_monotonic_ns, request_unix_ns = time.monotonic_ns(), time.time_ns()
        response = client._run(client._client.request(message_type, payload, **header))
        response_monotonic_ns, response_unix_ns = time.monotonic_ns(), time.time_ns()
        if not atomic:
            client._step += 1
        if response.step != header.get("step", 0) or not response.request_id:
            raise RuntimeError("Policy response header does not identify the action RPC")
        reply = response.payload
        echo = reply.get("probe_query")
        timings = reply.get("probe_timing")
        chunk_path = f"hidden/query-{query_idx:06d}"
        if (
            not isinstance(echo, dict)
            or echo != identity
            or any(type(echo[key]) is not type(value) for key, value in identity.items())
        ):
            raise RuntimeError("Policy response probe identity does not match the action RPC")
        if not isinstance(timings, dict) or timings.keys() != TIMING_KEYS or any(
            type(value) is not int or value < 0 for value in timings.values()
        ):
            raise RuntimeError("Policy response is missing valid probe clocks")
        if reply.get("probe_chunk") != chunk_path:
            raise RuntimeError("Policy response does not identify its committed hidden chunk")
        actions = reply[result_key]
        if len(actions) == 0:
            raise RuntimeError("Policy returned an empty action chunk")
        self.pending = {
            "schema_version": 1,
            **identity,
            "policy_seed": self.metadata["policy_seed"],
            "dataset": self.metadata["dataset"],
            "rpc": rpc,
            "request_id": response.request_id,
            **self.observation,
            "request_monotonic_ns": request_monotonic_ns,
            "request_unix_ns": request_unix_ns,
            "response_monotonic_ns": response_monotonic_ns,
            "response_unix_ns": response_unix_ns,
            "server": timings,
            "probe_chunk": chunk_path,
            "predicted_steps": len(actions),
        }
        self.observation = None
        return actions

    def finish_query(self, step):
        row = self.pending
        if row is None or int(self.env.take_action_cnt[0]) != step:
            raise RuntimeError("Action interval has no matching RPC or diverged from the environment")
        start = row["control_step"]
        previous_end = self.rows[-1]["executed_end_step"] if self.rows else 0
        if start != previous_end or not 0 < step - start <= row["predicted_steps"]:
            raise RuntimeError("Executed action intervals must be continuous prefixes of returned chunks")
        if self.rows:
            previous = self.rows[-1]
            executed = previous_end - previous["executed_start_step"]
            if executed != previous["predicted_steps"]:
                raise RuntimeError("A partially executed chunk must be terminal")
        row["executed_start_step"] = start
        row["executed_end_step"] = step
        self.rows.append(row)
        self.pending = None

    def commit(self, episode, media_dir):
        if self.committed or self.observation is not None or self.pending is not None or not self.rows:
            raise RuntimeError("Cannot publish an incomplete or already committed alignment index")
        if self.rows[-1]["executed_end_step"] != episode["steps"]:
            raise RuntimeError("Final executed control step disagrees with the historical episode")
        tag = "success" if episode["success"] else "fail"
        for cam in CAMERAS:
            video = Path(media_dir) / f"rollout_{cam}_{tag}.mp4"
            if not video.is_file() or video.stat().st_size == 0:
                raise RuntimeError(f"Missing finalized historical RGB stream {video}")

        self.probe_path.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.probe_path, mode="w", encoding="utf-8", delete=False) as index:
                temporary = Path(index.name)
                for row in self.rows:
                    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=index)
                index.flush()
                os.fsync(index.fileno())
            temporary.replace(self.probe_path / "alignment.jsonl")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self.committed = True

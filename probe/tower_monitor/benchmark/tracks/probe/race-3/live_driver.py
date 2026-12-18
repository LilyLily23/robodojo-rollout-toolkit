#!/usr/bin/env python3
"""Run the stock simulator loop with an audited choice of action execution prefix."""

import argparse
from collections import Counter
import csv
from contextlib import suppress
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from uuid import uuid4

import numpy as np

from race3_rpc import BENCHMARK, Episode, make_query, invoke, server_info
from contract import ACTION_KEYS, CAMERAS, HORIZON, TASK, pair_digest, sha256_file
from overlay import replace_once

HERE = Path(__file__).resolve().parent
DRIVER_SHA = "589c9bef69360323d18ef9e86c1a893ef71a59ef36bab3fa888f4e30464c035f"
STRATEGIES = ("q50", "shadow25", "shadow10", "q25", "q10", "adaptive", "code-shadow", "code-replan")
ANCHORED = ("archive-replay", "archive-replan", "archive-q50", "archive-q25", "archive-q10", "archive-adaptive", "archive-code")


def demand(condition, message):
    if not condition:
        raise ValueError(message)


def whitelist(path):
    groups = json.loads(path.read_text())["selectors"]
    return {(int(selector), layout) for selector, values in groups.items() for layout in values["train"]}


def movement_slot(commands, cutoff):
    span = commands[4:] - commands[:-4]
    arms = np.linalg.norm(span[:, :12], axis=1)
    grip = np.abs(span[:, 12:]).max(axis=1)
    ordinal = arms / max(.05, float(np.percentile(arms, 80))) + grip / max(.03, float(np.percentile(grip, 80)))
    slot = int(np.argmax(ordinal[6:37])) + 10
    peak = float(ordinal[slot-4])
    if peak <= cutoff:
        return HORIZON, peak
    return min(40, max(12, slot)), peak


def command_matrix(traj):
    return np.column_stack([traj[f"action_{key}"] for key in ACTION_KEYS])


def read_gate(path, cell):
    from live_code_gate import CodeGate

    frozen = json.loads(path.read_text())
    demand(frozen["schema"] == "tower-race3-verified-code-gate/v1", "Unrecognized monitor head")
    fold = frozen["case_assignment"][cell["id"]]
    card = frozen["cards"][str(fold)]
    loc = [cell["selector"], cell["layout"]]
    demand(loc in card["held_layouts"] and loc not in card["train_layouts"], "Live cell entered monitor fitting")
    return CodeGate(card), {"card_sha256": sha256_file(path), "fold": fold,
                            "fit_score_max_delta": card["largest_oof_score_error"]}


class Recorder:
    def __init__(self, identity, strategy, motion_cutoff, tracking_cutoff, code_gate=None, code_info=None):
        self.identity = identity
        self.strategy = strategy
        self.motion_cutoff = motion_cutoff
        self.tracking_cutoff = tracking_cutoff
        self.episode_uuid = uuid4().hex
        self.chunks = []
        self.hiddens = []
        self.calls = []
        self.drive = []
        self.shadow_count = 0
        self.info = None
        self.streak = 0
        self.code_gate = code_gate
        self.code_info = code_info
        self.frames = []
        self.action_clock = []
        self.initial = None
        self.budget = 1200

    def frame(self, step, kind):
        self.frames.append((step, kind))

    def apply(self, env, action, step):
        demand(step == len(self.action_clock) + 1, "Issued command clock has a gap")
        start = perf_counter_ns()
        env.take_action(action)
        self.action_clock.append([step, start, perf_counter_ns()])

    def _one(self, client, obs, stream, index, step):
        if self.info is None:
            self.info = server_info(client)
        header = make_query(self.identity, self.episode_uuid, index, step, stream)
        demand(self.frames and self.frames[-1][0] == step, "RPC must consume a captured current frame")
        actions, chunk, hidden, row = invoke(client, obs, header)
        row.update(media_frame_index=len(self.frames)-1, media_frame_capture=self.frames[-1][1])
        if step == 0:
            self.initial = {key: np.asarray(obs["vision"][key]["color"]).copy() for key in CAMERAS}
            self.initial.update({key: np.asarray(obs["state"][key]).copy() for key in ACTION_KEYS},
                                instruction=np.asarray(obs["instruction"]))
        self.calls.append(row)
        if index == 0 or (stream == "drive" and index % 5 == 0):
            print(f"[race3] {self.strategy} {stream} index={index} q={step} {row['client_ready_ms']:.2f}ms", flush=True)
        self.chunks.append(chunk)
        self.hiddens.append(hidden)
        return actions

    def infer(self, client, obs, index, step):
        demand(index == len(self.drive), "Out-of-order drive query")
        if step == 0 and self.code_gate:
            self.code_gate.prime(obs)
        self.streak = 0
        actions = self._one(client, obs, "drive", index, step)
        audit = self.calls[-1]
        length, reason, peak = HORIZON, "shared_first_segment" if step == 0 else "full_segment", None
        if step and self.strategy in ("q25", "q10"):
            length, reason = int(self.strategy[1:]), "fixed_prefix"
        if step and self.strategy == "adaptive":
            length, peak = movement_slot(self.chunks[-1], self.motion_cutoff)
            reason = "planned_motion" if length < HORIZON else "full_segment"
        audit.update(selected_prefix=length, trigger=reason, plan_peak=peak)
        self.drive.append(len(self.calls) - 1)
        return actions

    def prefix(self, actions):
        return actions[:self.calls[self.drive[-1]]["selected_prefix"]]

    def code_requests(self, obs, q, step, tail, issued, arm, ee, rm, robots, *, allow_request=True):
        measured_grip = []
        for joint_robot in robots:
            index = rm.robot_list.index(joint_robot)
            fingers = rm.robot_key[index].data.joint_pos[0, list(joint_robot.gripper_joint_indices)]
            demand(tuple(fingers.shape) == (2,), "Unexpected gripper state telemetry")
            measured_grip.append(float(fingers.mean().item()))
        sent_arm = np.asarray([issued[key] for key in ACTION_KEYS[:2]])
        sent_grip = np.asarray([issued[key] for key in ACTION_KEYS[2:]]).reshape(2)
        return self.code_gate.request(obs, q, step, tail, np.asarray(arm), np.asarray(ee)[:, :3],
                                      np.asarray(measured_grip), sent_arm, sent_grip, allow_request=allow_request)

    def after_observation(self, client, obs, step, issued, arm, ee, rm, robots):
        row = self.calls[self.drive[-1]]
        q = row["observed_at"]
        age = step - q
        if self.strategy in ("shadow25", "shadow10"):
            interval = int(self.strategy.removeprefix("shadow"))
            if 0 < age < HORIZON and age % interval == 0:
                self._one(client, obs, "shadow", self.shadow_count, step)
                self.shadow_count += 1
        if self.code_gate and self.code_requests(obs, q, step, self.chunks[self.drive[-1]][age:], issued, arm, ee, rm, robots):
            if self.strategy == "code-replan":
                row.update(trigger="code_gate", replanned_after=age)
                return True
            self._one(client, obs, "shadow", self.shadow_count, step)
            self.shadow_count += 1
        if self.strategy != "adaptive" or q == 0 or age >= row["selected_prefix"]:
            return False
        measured = np.concatenate([np.asarray(obs["state"][key]) for key in ACTION_KEYS[:2]])
        sent = np.concatenate([np.asarray(issued[key]) for key in ACTION_KEYS[:2]])
        error = float(np.linalg.norm(measured - sent))
        self.streak = self.streak + 1 if error > self.tracking_cutoff else 0
        if age >= 12 and self.streak >= 3:
            row.update(trigger="live_tracking_error", observed_tracking_error=error, replanned_after=age)
            return True
        return False

    def finish(self, folder, metadata):
        folder = Path(folder)
        steps = metadata["steps"]
        starts = [self.calls[k]["observed_at"] for k in self.drive]
        demand(starts and starts[0] == 0 and starts == sorted(set(starts)) and starts[-1] < steps, "Invalid driven query grid")
        counts = list(np.diff(starts + [steps]).astype(int))
        for k, count in zip(self.drive, counts, strict=True):
            row = self.calls[k]
            demand(1 <= count <= row["selected_prefix"], "Executed prefix exceeds selected length")
            row["executed_count"] = int(count)
        for row in self.calls:
            if row["query"]["stream"] == "shadow":
                row.update(executed_count=0, action_discarded=True)
        calls = [row["observed_at"] for row in self.calls]
        demand(calls == sorted(set(calls)) and len({row["rpc_id"] for row in self.calls}) == len(calls), "Duplicate query clock or RPC ID")
        demand(len(self.action_clock) == steps and all((q == 0 or self.action_clock[q-1][2] <= row["send_monotonic_ns"]) and
               row["validated_monotonic_ns"] <= self.action_clock[q][1] for q,row in zip(calls,self.calls,strict=True)),
               "Policy response was not causally available before the next issued command")
        expectation = np.concatenate([self.chunks[k][:count] for k, count in zip(self.drive, counts, strict=True)])
        with np.load(folder / "traj.npz", allow_pickle=False) as traj:
            real = command_matrix(traj)
        demand(np.array_equal(real, expectation), "Issued commands do not match selected RPC chunks")
        for row, chunk, hidden in zip(self.calls, self.chunks, self.hiddens, strict=True):
            demand(pair_digest(row["query"], chunk, hidden) == row["pair_sha256"], "In-memory pair digest changed")
        policy_data = folder / "variable-whitebox.npz"
        with policy_data.open("xb") as fp:
            np.savez_compressed(fp, query_step=np.array(calls, dtype=np.int64), chunk=np.stack(self.chunks),
                                hidden=np.stack(self.hiddens), rpc_id=np.array([r["rpc_id"] for r in self.calls]),
                                stream=np.array([r["query"]["stream"] for r in self.calls]))
        verdict = metadata.get("real_verdict") or {}
        demand(verdict.get("verdict") in ("pass", "fail"), "Stock real-verdict evidence unavailable")
        commands = np.linalg.norm(np.diff(real[:, :12], axis=0), axis=1)
        at_boundary = np.array([commands[q - 1] for q in starts[1:]])
        audit = {"schema": "tower-pi05-live-execution/v1", "mode": self.strategy, "identity": asdict(self.identity),
                 "episode_uuid": self.episode_uuid, "policy": self.info, "steps": steps,
                 "episode_end": metadata["episode_end"], "real_verdict": verdict,
                 "motion_cutoff": self.motion_cutoff, "tracking_cutoff": self.tracking_cutoff,
                 "trigger_counts": dict(Counter(self.calls[k]["trigger"] for k in self.drive)),
                 "query_summaries": self.calls, "drive_queries": len(starts), "shadow_queries": self.shadow_count,
                 "action_clock": self.action_clock,
                 "command_sha256": hashlib.sha256(real.astype("<f8").tobytes()).hexdigest(),
                 "stock_sha256": DRIVER_SHA, "motion_norm_p95": float(np.percentile(commands, 95)) if len(commands) else None,
                 "replan_motion_norm_p95": float(np.percentile(at_boundary, 95)) if len(at_boundary) else None,
                 "last_query_to_end_steps": steps - calls[-1],
                 "files": {name: sha256_file(folder / name) for name in
                           ("episode.json", "objstate.npz", "traj.npz", "variable-whitebox.npz")}}
        frame_file = folder / "control-frames.csv"
        with frame_file.open("x", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("frame", "control_step", "capture"))
            writer.writerows((i, step, kind) for i, (step, kind) in enumerate(self.frames))
        audit["files"][frame_file.name] = sha256_file(frame_file)
        initial = folder / "initial-observation.npz"
        with initial.open("xb") as out:
            np.savez_compressed(out, **self.initial)
        audit["files"][initial.name] = sha256_file(initial)
        if self.code_gate:
            audit["code_gate"] = self.code_info | self.code_gate.report()
        marker = folder / "live-audit.json"
        with marker.open("x") as out:
            json.dump(audit, out, indent=2, allow_nan=False)
            out.write("\n")
        print(json.dumps({"accepted": True, "mode": self.strategy, "steps": steps, "drive_queries": len(starts),
                          "shadow_queries": self.shadow_count, "verdict": verdict["verdict"], "audit": str(marker)}), flush=True)


def overlay_source(stock):
    startup = 'simulation_app = AppLauncher(args).app'
    result = replace_once(stock, startup, startup + '\nprint("[race3] Kit launcher returned", flush=True)')
    result = replace_once(result, '            _obs_raw = env.get_obs()\n            obs = shrink_obs(_obs_raw)',
                          '            _obs_raw = env.get_obs()\n'
                          '            _cadence.frame(step, "initial" if step == 0 else "query_repeat")\n'
                          '            obs = shrink_obs(_obs_raw)')
    result = replace_once(result, "actions = mc.infer(obs)", "actions = _cadence.infer(mc, obs, query_idx, step)")
    result = replace_once(result, "            for action in actions:", "            for action in _cadence.prefix(actions):")
    result = replace_once(result, '                env.take_action(action)\n', '                _cadence.apply(env, action, step+1)\n')
    result = replace_once(result, '                if env.is_episode_end():\n                    break\n                _obs_raw = env.get_obs()',
                          '                if env.is_episode_end():\n'
                          '                    _cadence.frame(step, "post_action")\n'
                          '                    break\n'
                          '                _obs_raw = env.get_obs()')
    result = replace_once(result, 'while not hook_done and not env.is_episode_end() and step < 1200:',
                          'while not hook_done and not env.is_episode_end() and step < _cadence.budget:')
    old = '                obs = shrink_obs(_obs_raw)\n                if snap_set and step in snap_set:'
    new = ('                _cadence.frame(step, "post_action")\n'
           '                obs = shrink_obs(_obs_raw)\n'
           '                if _cadence.after_observation(mc, obs, step, action, states[-1], ees[-1], rm, robots):\n'
           '                    break\n'
           '                if snap_set and step in snap_set:')
    result = replace_once(result, old, new)
    result = replace_once(result, '        try:\n            if os.path.abspath(med_dir)',
                          '        _cadence.finish(ep_dir, ep)\n        try:\n            if os.path.abspath(med_dir)')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--layout-splits", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--code-gate", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--replan-after", type=int, default=487)
    p.add_argument("--anchor-chunk-start", type=int, default=450)
    p.add_argument("--candidate-budget", type=int)
    p.add_argument("--shadow-steps", type=int, nargs="+", default=(475, 485, 487, 488, 490, 491, 495, 499, 510))
    p.add_argument("--cell", type=int, default=0)
    p.add_argument("--mode", choices=STRATEGIES + ANCHORED)
    p.add_argument("--port", type=int)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    driver = a.driver.resolve(strict=True)
    demand(sha256_file(driver) == DRIVER_SHA, "Stock driver differs from vetted r1124 source")
    program = compile(overlay_source(driver.read_text()), str(driver), "exec")
    if a.preflight:
        print(json.dumps({"compiled": True, "stock_sha256": DRIVER_SHA}))
        return
    demand(a.layout_splits and a.plan and a.mode and a.port and a.out, "Incomplete live run configuration")
    plan = json.loads(a.plan.read_text())
    demand(plan["layout_splits_sha256"] == sha256_file(a.layout_splits), "Mismatched train layout whitelist")
    cell = plan["cells"][a.cell]
    s, l = cell["selector"], cell["layout"]
    demand((s, l) in whitelist(a.layout_splits) and cell["split"] == "train", "Refusing cell outside race-2 train whitelist")
    out = a.out.resolve()
    demand(not out.exists(), "Each mode requires a fresh output directory")
    out.mkdir(parents=True)
    os.environ.setdefault("RD_FARM_WATCHDOG_S", "1800")
    os.environ.update(RD_USE_INFER="1", RD_FARM_RECORD="1", RD_MEDIA_ROOT="", RD_OUT_TASK_TAG="",
                      ROBODOJO_EVAL_ROOT=str(out / ".robodojo-eval"), ROBODOJO_RUN_ID=f"race3_{a.mode}_{uuid4().hex[:10]}")
    episode = Episode(f"race3-{a.mode}", s, l, cell["policy_seed"])
    gate, gate_info = None, None
    if a.mode.startswith("code-") or a.mode == "archive-code":
        demand(a.code_gate is not None, "The code-gated modes require verified OOF heads")
        gate, gate_info = read_gate(a.code_gate, cell)
    if a.mode in ANCHORED:
        from anchored_control import AnchoredControl

        demand(a.archive is not None and 0 < a.replan_after < cell["steps"], "Expected accepted source and valid replan step")
        recorder = AnchoredControl(episode, a.mode, a.archive.resolve(strict=True), cell, a.replan_after, a.shadow_steps,
                                   chunk_start=a.anchor_chunk_start, motion_cutoff=plan["motion_cutoff"],
                                   tracking_cutoff=plan["tracking_cutoff"], code_gate=gate, code_info=gate_info,
                                   candidate_budget=a.candidate_budget)
    else:
        recorder = Recorder(episode, a.mode, plan["motion_cutoff"], plan["tracking_cutoff"], gate, gate_info)
    sys.argv = [str(driver), "--task", TASK, "--selector", str(s), "--layouts", str(l), "--server", str(a.port),
                "--out", str(out), "--headless", "--enable_cameras", "--objstate", "--objstate-every", "1"]
    namespace = {"__name__": "__main__", "__file__": str(driver), "_cadence": recorder}
    try:
        exec(program, namespace)
    finally:
        with suppress(Exception):
            namespace["env"].model_client.close()
    demand((episode.path(out) / "live-audit.json").is_file(), "Simulator did not produce an audited result")


if __name__ == "__main__":
    main()

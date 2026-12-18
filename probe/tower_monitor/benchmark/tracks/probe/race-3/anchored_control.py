"""Replay logged commands up to a known observation and measure a new policy branch."""

import csv
import json
import os
from pathlib import Path

import numpy as np

from contract import ACTION_KEYS, ACTION_WIDTHS, HORIZON, sha256_file
from live_driver import DRIVER_SHA, Recorder, command_matrix, demand, movement_slot


class AnchoredControl(Recorder):
    def __init__(self, identity, strategy, source, cell, replan_at, shadow_steps, *, chunk_start=450,
                 motion_cutoff=None, tracking_cutoff=None, code_gate=None, code_info=None, candidate_budget=None):
        super().__init__(identity, strategy, motion_cutoff, tracking_cutoff, code_gate, code_info)
        self.chunk_start = chunk_start
        receipt_path = source / "acceptance.json"
        receipt = json.loads(receipt_path.read_text())
        self.acceptance = {"sha256": sha256_file(receipt_path), "accepted_files": receipt["files"]}
        source_steps = cell["steps"]
        self.budget = source_steps if candidate_budget is None or strategy == "archive-replay" else candidate_budget
        self.replan_at = replan_at
        demand(source_steps <= self.budget <= 1050 and (self.budget == source_steps or receipt["verdict"] == "pass"),
               "A longer candidate horizon is reserved for continuations of accepted early successes")
        self.shadow_steps = set(shadow_steps)
        self.replay_stock_noise = os.environ.get("RACE3_REPLAY_STOCK_NOISE", "0") == "1"
        self.branch_stock_noise = os.environ.get("RACE3_BRANCH_STOCK_NOISE", "0") == "1"
        demand((receipt["selector"], receipt["layout"], receipt["policy_seed"], receipt["steps"]) ==
               (identity.selector, identity.layout, identity.policy_seed, source_steps), "Archived continuation provenance changed")
        self.source = source
        self.segments = []
        self.original_anchor = []
        self.raw_observations = {}
        traj = source / "traj.npz"
        archive = source / "record" / "chunks.npz"
        demand(sha256_file(traj) == receipt["files"]["traj.npz"]["sha256"] == cell["source_traj_sha256"] and
               sha256_file(archive) == receipt["files"]["record/chunks.npz"]["sha256"], "Expected accepted trajectory and query artifacts")
        with np.load(traj, allow_pickle=False) as data:
            self.original = command_matrix(data)
        with np.load(archive, allow_pickle=False) as data:
            queries, chunks = data["query_step"], data["chunks"]
        demand(np.array_equal(queries, np.arange(0, source_steps, HORIZON)) and
               np.array_equal(chunks.reshape(-1, 14)[:source_steps], self.original), "Archived source does not match q50 executed commands")
        self.chunks_q50 = dict(zip(queries.tolist(), chunks, strict=True))
        self.orig_query_check = {q for step in self.shadow_steps for q in (step//50*50, (step//50+1)*50) if q in self.chunks_q50}
        if strategy == "archive-replay":
            self.late_prefix = self.budget
        elif strategy == "archive-replan":
            self.late_prefix = self.replan_at
        else:
            self.late_prefix = chunk_start + HORIZON
        self.switch_reason = None
        demand(chunk_start in self.chunks_q50 and 1 <= self.late_prefix <= source_steps and all(0 < q < source_steps for q in self.shadow_steps),
               "Invalid archive replay or fixed-prefix clock")

    def capture_snapshot(self, obs, q):
        self.raw_observations[q] = {f"image_{name}": np.asarray(obs["vision"][name]["color"]).copy()
                                    for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")}
        self.raw_observations[q].update({key: np.asarray(obs["state"][key]).copy() for key in ACTION_KEYS})
        self.raw_observations[q]["instruction"] = np.asarray(obs["instruction"])

    def infer(self, client, obs, index, step):
        demand(index == len(self.segments), "Missing earlier executed segment")
        length = min(HORIZON, self.budget - step)
        if self.code_gate and step == 0:
            self.code_gate.prime(obs)
        if step < self.late_prefix:
            length = min(length, self.late_prefix-step)
            chunk = self.chunks_q50[step]
            if step == self.chunk_start and self.strategy in ("archive-q25", "archive-q10", "archive-adaptive"):
                if self.strategy == "archive-adaptive":
                    picked, peak = movement_slot(chunk, self.motion_cutoff)
                    self.switch_reason = {"method":"planned_motion", "plan_peak":peak, "selected_prefix":picked}
                else:
                    picked = int(self.strategy.split("q")[1])
                    self.switch_reason = {"method":"fixed_prefix", "selected_prefix":picked}
                length = min(length, picked)
                self.late_prefix = step+length
            actions = [{key: row[start:start+width].tolist() for key, start, width in
                        zip(ACTION_KEYS, (0,6,12,13), ACTION_WIDTHS, strict=True)} for row in chunk]
            reference = None
            if self.strategy == "archive-replay" and step in self.orig_query_check:
                self._one(client, obs, "rebuild", step//HORIZON, step)
                reference = len(self.calls)-1
                row = self.calls[reference]
                row.update(executed_count=0, action_discarded=True,
                           same_index_archived_chunk_max_abs=float(np.max(np.abs(self.chunks[reference]-chunk))))
                self.capture_snapshot(obs, step)
        else:
            stream = "drive"
            if step % HORIZON:
                stream = "branch-stock-noise" if self.branch_stock_noise else "branch"
            actions = self._one(client, obs, stream, step//HORIZON, step)
            reference = len(self.calls)-1
            if step == self.late_prefix or step in self.orig_query_check:
                self.capture_snapshot(obs, step)
            if step % HORIZON:
                # End the altered first span at the next original policy query.
                length = min(length, HORIZON-step % HORIZON)
        self.segments.append({"begin":step, "limit":length, "active_rpc":reference if step >= self.late_prefix else None,
                              "archived":step < self.late_prefix, "parity_rpc":reference if step < self.late_prefix else None})
        self.streak = 0
        return actions

    def prefix(self, actions):
        return actions[:self.segments[-1]["limit"]]

    def after_observation(self, client, obs, step, issued, arm, ee, rm, robots):
        if self.strategy == "archive-replay" and step in self.shadow_steps:
            demand(step not in self.chunks_q50, "Extra request overlaps base policy clock")
            stream="shadow-stock-noise" if self.replay_stock_noise else "shadow"
            index=step//HORIZON if self.replay_stock_noise else self.shadow_count
            self._one(client, obs, stream, index, step)
            self.calls[-1].update(executed_count=0, action_discarded=True)
            self.capture_snapshot(obs, step)
            self.shadow_count += 1
        active = self.segments[-1]
        start = active["begin"]
        age = step-start
        if self.code_gate:
            link = active["active_rpc"]
            tail = self.chunks_q50[start][age:] if link is None else self.chunks[link][age:]
            request = self.code_requests(obs, start, step, tail, issued, arm, ee, rm, robots,
                                         allow_request=start==self.chunk_start and age<active["limit"])
            if request:
                self.late_prefix = step
                self.switch_reason = {"method":"live_code_score", "selected_prefix":age}
                active["limit"] = age
                return True
        if self.strategy == "archive-adaptive" and start == self.chunk_start:
            error = float(np.linalg.norm(np.asarray(arm) - np.asarray([issued[key] for key in ACTION_KEYS[:2]])))
            self.streak = self.streak + 1 if error > self.tracking_cutoff else 0
            if age >= 12 and self.streak >= 3 and age < active["limit"]:
                self.late_prefix = step
                self.switch_reason = {"method":"live_tracking_error", "selected_prefix":age, "joint_error":error}
                active["limit"] = age
                return True
        return False

    def finish(self, folder, metadata):
        folder = Path(folder)
        steps = metadata["steps"]
        demand(steps <= self.budget and (steps == self.budget or metadata["episode_end"]), "Unequal or incomplete action budget")
        with np.load(folder / "traj.npz", allow_pickle=False) as data:
            real = command_matrix(data)
        demand(len(real) == steps and np.array_equal(real[:self.late_prefix], self.original[:min(steps,self.late_prefix)]),
               "Replayed common prefix differs from archived commands")
        head = 0
        for segment in self.segments:
            trial = segment["active_rpc"]
            stop = min(steps, head+segment["limit"])
            demand(segment["begin"] == head, "Gap or overlap in archived execution")
            segment["executed"] = stop-head
            if trial is not None:
                np.testing.assert_array_equal(real[head:stop], self.chunks[trial][:stop-head])
                self.calls[trial]["executed_count"] = stop-head
            head = stop
        demand(head == steps and len(self.calls) > 0, "Incomplete recorded commands or observations")
        shared = min(steps, len(self.original))
        changed = np.flatnonzero(np.any(real[:shared] != self.original[:shared], axis=1))
        if self.strategy == "archive-replay":
            demand(len(changed) == 0 and all(call["executed_count"] == 0 for call in self.calls), "Replay had an unexpected command change")
        elif len(changed):
            demand(changed[0] >= self.late_prefix, "Changed commands appeared before a new sampled plan")
        if len(real)>len(self.original) and not len(changed):
            raise ValueError("Original successful commands were followed but their stopping state did not reproduce")
        arrays = folder / "variable-whitebox.npz"
        with arrays.open("xb") as f:
            np.savez_compressed(f, query_step=np.array([c["observed_at"] for c in self.calls]), chunk=np.stack(self.chunks),
                                hidden=np.stack(self.hiddens),rpc_id=np.array([c["rpc_id"] for c in self.calls]),
                                stream=np.array([c["query"]["stream"] for c in self.calls]))
        raw = folder / "raw-queries"
        raw.mkdir()
        for q, obs in self.raw_observations.items():
            with (raw / f"obs-{q:04d}.npz").open("xb") as file:
                np.savez_compressed(file, **obs)
        names = ["episode.json", "traj.npz", "objstate.npz", arrays.name]
        names += [str(path.relative_to(folder)) for path in sorted(raw.iterdir())]
        video_map = folder / "control-frames.csv"
        with video_map.open("x", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("frame", "control_step", "capture"))
            writer.writerows((i, q, kind) for i, (q, kind) in enumerate(self.frames))
        names.append(video_map.name)
        verdict = metadata.get("real_verdict") or {}
        demand(verdict.get("verdict") in ("pass", "fail") and verdict["take_action_cnt"] == steps, "Missing full simulator verdict")
        output = {"schema":"tower-race3-archived-prefix/v1", "mode":self.strategy, "source":str(self.source),
                  "identity":{"round":self.identity.round,"selector":self.identity.selector,"layout":self.identity.layout,
                              "policy_seed":self.identity.policy_seed}, "source_acceptance":self.acceptance,
                  "steps":steps,"budget":self.budget,"source_commands_budget":len(self.original),
                  "episode_end":metadata["episode_end"],"real_verdict":verdict,
                  "plan":"replay full archive, leave all RPC actions discarded" if self.strategy == "archive-replay" else
                         "start on archived commands and change one prefix before resuming fresh q50",
                  "first_changed_command_step":int(changed[0]+1) if len(changed) else None,
                  "first_replan_at":self.late_prefix if self.strategy != "archive-replay" else None,
                  "anchor_chunk_start":self.chunk_start,"switch_reason":self.switch_reason,
                  "clock":self.action_clock, "query_summaries":self.calls,"segments":self.segments,"policy":self.info,
                  "stock_sha256":DRIVER_SHA,"files":{name:sha256_file(folder/name) for name in names}}
        if self.code_gate:
            output["code_gate"] = self.code_info | self.code_gate.report()
        target = folder / "live-audit.json"
        with target.open("x") as out:
            json.dump(output,out,indent=2,allow_nan=False)
            out.write("\n")
        print(f"[race3] anchored replay validated {self.strategy} steps={steps} verdict={verdict['verdict']} data={target}",flush=True)

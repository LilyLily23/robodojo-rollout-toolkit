#!/usr/bin/env python3
"""Re-encode actual archived observations and query the real policy as a parity diagnostic."""

import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

import av
import numpy as np

from opportunities import HERE, TRAIN, WHITE_LIST, allowlist, open_inputs, registered_inputs, require, sha256_file, write_json
from capture_data import checked_file
from race3_rpc import BENCHMARK, Episode, invoke, make_query, server_info

CAMERAS = {"head": ("cam_head", "cam_high"), "left_wrist": ("cam_left_wrist", "cam_left_wrist"),
           "right_wrist": ("cam_right_wrist", "cam_right_wrist")}
INSTRUCTION = "Build a tower using the wooden blocks and wooden boards."


def frame_map(timeline, episode):
    with timeline.open(newline="") as f:
        rows = list(csv.DictReader(f))
    repeats = set(episode.query.tolist()[1:])
    expected = [(0, "initial")]
    for q in range(1, episode.steps + 1):
        expected.append((q, "post_action"))
        if q in repeats:
            expected.append((q, "query_repeat"))
    require(len(rows) == len(expected), "Frame count disagrees with the accepted control-grid mapping")
    out = {}
    for frame, (row, (q, kind)) in enumerate(zip(rows, expected, strict=True)):
        require(int(row["frame"]) == frame and int(row["control_step"]) == q and row["capture"] == kind,
                f"Unexpected frame mapping at {frame}")
        out[q] = frame, kind
    return out


def decode(video, wanted, count):
    selected = {}
    with av.open(str(video)) as src:
        stream, = src.streams.video
        require(stream.average_rate == 25 and stream.frames == count, f"Invalid accepted video timing {video}")
        for i, frame in enumerate(src.decode(stream)):
            if i in wanted:
                require(frame.pts * frame.time_base == Fraction(i, 25), "Movie frame PTS differs from timeline")
                selected[i] = frame.to_ndarray(format="rgb24")
                if len(selected) == len(wanted):
                    break
    require(set(selected) == set(wanted), f"Incomplete true frames {video}")
    return selected


def provenance(path):
    return {"path": str(path), "sha256": sha256_file(path)}


def prepare(args):
    require(HERE in args.output_dir.resolve().parents, "Artifacts must stay inside race-3")
    allowed = allowlist(WHITE_LIST)
    rows = registered_inputs(TRAIN, allowed)
    row = rows[args.id]
    require(row["signals"]["policy_hidden"] is True, "Selected episode has no genuine whitebox capture")
    ep, = open_inputs({args.id: row}, TRAIN.parent)
    qsteps = sorted(set(args.steps))
    require(all(0 < q < ep.steps for q in qsteps), "Use positive, existing control steps before the trajectory end")
    cap = ep.capture
    timeline = Path(row["timeline_csv"])
    mapping = frame_map(timeline, ep)
    frames = {mapping[q][0] for q in qsteps}
    images = {q: {} for q in qsteps}
    media = {}
    for view, (original, encoded) in CAMERAS.items():
        video = Path(row["videos"][view])
        name, = [key for key in cap.receipt["decoded_frames"] if key.startswith(f"rollout_{original}_")]
        require(sha256_file(video) == cap.receipt["files"][name]["sha256"], "Review video differs from capture")
        decoded = decode(video, frames, cap.receipt["decoded_frames"][name])
        media[view] = provenance(video)
        for q in qsteps:
            images[q][encoded] = decoded[mapping[q][0]]
    traj = checked_file(cap.folder, cap.receipt, "traj.npz")
    states = {}
    with np.load(traj, allow_pickle=False) as telemetry:
        for q in qsteps:
            parts = []
            for side in ("left", "right"):
                parts.append(telemetry[f"state_{side}_arm_joint_state"][q-1])
                # The command reaches the gripper actuator through a [0,1] clip before readback.
                parts.append(np.clip(telemetry[f"action_{side}_ee_joint_state"][q-1], 0, 1))
            states[q] = np.concatenate(parts).astype(np.float32)
    args.output_dir.mkdir()
    queries = []
    for q in qsteps:
        path = args.output_dir / f"obs-{q:04d}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, state=states[q], instruction=np.array(INSTRUCTION), **images[q])
        query_rows = {"control_step": q, "frame": mapping[q][0], "capture": mapping[q][1],
                      "telemetry_row": q - 1, "path": path.name, "sha256": sha256_file(path)}
        original_query = np.flatnonzero(ep.query == q)
        if len(original_query):
            k = int(original_query[0])
            comparison = args.output_dir / f"original-{q:04d}.npz"
            with comparison.open("xb") as f:
                np.savez_compressed(f, action=ep.chunks[k], hidden=ep.hidden[k])
            query_rows.update(rebuild_index=k, original_path=comparison.name, original_sha256=sha256_file(comparison),
                              original_rpc=ep.rpc_ids[k])
        queries.append(query_rows)
    capture_policy = json.loads(checked_file(cap.folder, cap.receipt, "episode.json").read_text())["policy"]
    write_json(args.output_dir / "prepared.json", {"schema": "tower-pi05-video-observation-rebuild/v1", "id": args.id,
               "identity": {"round": f"r{ep.round:02d}", "selector": ep.selector, "layout": ep.layout,
                            "policy_seed": cap.audit["policy_seed"]}, "capture_policy": capture_policy,
               "scope": "diagnostic on compressed archived observations; not intervention or a deployable query gate",
               "inputs": {"authorized": provenance(TRAIN), "layout": provenance(WHITE_LIST), "timeline": provenance(timeline),
                          "traj": provenance(traj), "media": media, "instruction": INSTRUCTION}, "queries": queries})
    print(f"{args.id}: {len(queries)} true observations verified, {sum('rebuild_index' in r for r in queries)} q50 parity anchors")


def infer(args):
    from client_server.ws.model_client import WsModelClient

    folder = args.prepared.resolve(strict=True).parent
    require(HERE in folder.parents, "Prepared observations must stay inside race-3")
    plan = json.loads(args.prepared.read_text())
    require(plan["schema"] == "tower-pi05-video-observation-rebuild/v1", "Expected prepared true observations")
    identity = Episode.from_dict(plan["identity"])
    require((identity.selector, identity.layout) in allowlist(WHITE_LIST), "Capture outside current iteration layout whitelist")
    hiddens, actions, audit = [], [], []
    uuid = uuid4().hex
    with WsModelClient(url=f"ws://127.0.0.1:{args.port}", evaluation_id=f"race3-rebuild-{uuid}",
                       trial_id=plan["id"], request_timeout_s=240, max_connect_attempts=1) as client:
        info = server_info(client)
        origin, live = plan["capture_policy"], info["stock"]
        equal = {name: origin.get(name) == live.get(name) for name in ("checkpoint_sha256", "tokenizer_sha256",
                 "policy_sha256", "backend", "jax_version", "jaxlib_version", "threefry_partitionable")}
        require(equal["checkpoint_sha256"] and equal["tokenizer_sha256"], "Unexpected pretrained policy checkpoint")
        for i, query in enumerate(plan["queries"]):
            path = folder / query["path"]
            require(path.parent == folder and sha256_file(path) == query["sha256"], "Observation file changes")
            with np.load(path, allow_pickle=False) as data:
                obs = {"state": data["state"], "instruction": str(data["instruction"].item()),
                       "images": {value[1]: data[value[1]] for value in CAMERAS.values()}}
            step = query["control_step"]
            known = query.get("rebuild_index")
            if known is not None:
                stream,index="rebuild",known
            elif getattr(args,"stock_noise",False):
                stream,index="shadow-stock-noise",step//50
            else:
                stream,index="shadow",i
            if stream=="shadow-stock-noise":
                require(info["explicit_noise"] and "shadow_stock_noise_rng" in info,"Stock-noise audit requires an explicitly sampled active prior")
            header = make_query(identity, uuid, index, step, stream)
            _, planned, hidden, received = invoke(client, obs, header)
            received.update(action_discarded=True, frame=query["frame"], telemetry_row=query["telemetry_row"],
                            wall_available_utc=datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                            clock="offline wall-clock replay; control-step latency is only a derived scenario",
                            nominal_unpaused_available_at=step + received["client_ready_ms"] / 40.)
            if known is not None:
                expected = folder / query["original_path"]
                require(sha256_file(expected) == query["original_sha256"], "Original anchor hash changed")
                with np.load(expected, allow_pickle=False) as arr:
                    h0 = arr["hidden"]
                    action_abs = np.abs(planned - arr["action"])
                received["parity"] = {"original_rpc": query["original_rpc"], "hidden_cosine": float(h0 @ hidden / np.linalg.norm(h0) / np.linalg.norm(hidden)),
                    "hidden_rmse": float(np.sqrt(np.mean((h0 - hidden) ** 2))), "action_mae": float(action_abs.mean()),
                    "action_max_abs": float(action_abs.max()), "action_first_max_abs": float(action_abs[0].max())}
            hiddens.append(hidden)
            actions.append(planned)
            audit.append(received)
            print(f"{stream} q={step}: true policy RPC {received['client_ready_ms']:.3f} ms; {received.get('parity')}", flush=True)
    payload = folder / "reconstructed-shadow.npz"
    with payload.open("xb") as fp:
        np.savez_compressed(fp, query_step=np.array([r["observed_at"] for r in audit]), hidden=np.stack(hiddens),
                            chunks=np.stack(actions))
    write_json(folder / "inference.json", {"schema": "tower-pi05-rebuilt-rpc-evidence/v1", "id": plan["id"],
        "prepared_sha256": sha256_file(args.prepared), "policy_equal_fields": equal, "live_policy": info,
        "output_sha256": sha256_file(payload), "rpc": audit, "source_sha256": sha256_file(Path(__file__))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    pack = subs.add_parser("prepare")
    pack.add_argument("--id", required=True)
    pack.add_argument("--steps", type=int, nargs="+", required=True)
    pack.add_argument("--output-dir", type=Path, required=True)
    pack.set_defaults(fn=prepare)
    execute = subs.add_parser("infer")
    execute.add_argument("--prepared", type=Path, required=True)
    execute.add_argument("--port", type=int, required=True)
    execute.add_argument("--stock-noise", action="store_true")
    execute.set_defaults(fn=infer)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

"""Check and publish a single staged build_tower rollout on the shared volume."""

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np


VIEWS = ("head", "left_wrist", "right_wrist")
RECEIPT = "acceptance.json"


def episode_path(root, row):
    return root / "build_tower" / f"selector{row['selector']}" / f"layout{row['layout']}"


def episode_identity(row):
    return {
        "task": "build_tower",
        "round": str(row["round"]),
        "selector": int(row["selector"]),
        "layout": int(row["layout"]),
        "policy_seed": int(row["policy_seed"]),
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_movie(path, expected_frames):
    command = [
        "ffprobe", "-v", "error", "-threads", "1", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,avg_frame_rate,nb_read_frames", "-of", "json", str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
    require(not result.stderr.strip(), f"Decoder error in {path.name}: {result.stderr.strip()}")
    stream, = json.loads(result.stdout)["streams"]
    require(stream["codec_name"] == "h264", f"Expected H.264: {path.name}")
    require(Fraction(stream["avg_frame_rate"]) == 25, f"Expected 25 fps: {path.name}")
    actual = int(stream["nb_read_frames"])
    require(actual == expected_frames, f"Decoded {actual} frames in {path.name}, expected {expected_frames}")
    return actual


def audit_media_and_state(episode, row):
    meta = json.loads((episode / "episode.json").read_text())
    require(episode_identity(row) == {key: meta[key] for key in episode_identity(row)}, "Episode identity differs from plan")
    require(meta["sim_layout_seed"] == int(row["layout"]), "Simulator reset seed differs from layout")
    require(meta["episode_end"] is True, "Full episode did not end")
    verdict = meta["real_verdict"]["verdict"]
    require(verdict in ("pass", "fail"), f"Invalid build_tower verdict: {verdict}")
    steps = meta["steps"]
    require(isinstance(steps, int) and 0 < steps <= 1050, f"Invalid control-step count: {steps}")
    with np.load(episode / "objstate.npz", allow_pickle=False) as state:
        require(np.array_equal(state["step_idx"], np.arange(1, steps + 1)), "Object-state steps are incomplete")
        for key in ("rigid_pos", "rigid_quat", "rigid_linvel", "rigid_angvel", "robot_grip_pos"):
            require(len(state[key]) == steps and np.isfinite(state[key]).all(), f"Invalid object-state array: {key}")
    with np.load(episode / "record/chunks.npz", allow_pickle=False) as record:
        queries = record["query_step"]
        require(queries.ndim == 1 and 0 < len(queries) <= steps, "Missing query timing")
    videos = []
    for view in VIEWS:
        matches = list(episode.glob(f"rollout_cam_{view}_*.mp4"))
        require(len(matches) == 1, f"Expected one {view} video")
        videos.append((matches[0].name, check_movie(matches[0], steps + len(queries))))
    return meta, len(queries), dict(videos)


def fingerprint(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def publish(campaign, attempt, row, deployment):
    source = episode_path(attempt, row).resolve(strict=True)
    destination = episode_path(campaign / "episodes" / f"r{int(row['round']):02d}", row)
    require(source.is_relative_to((campaign / "attempts").resolve()) and source.is_relative_to(attempt.resolve()),
            "Episode source is outside its staged attempt")
    require(destination.resolve().is_relative_to((campaign / "episodes").resolve()), "Episode destination is outside the campaign")
    require(not destination.exists(), f"Episode has already been published: {destination}")
    meta, queries, frames = audit_media_and_state(source, row)
    required = ["episode.json", "traj.npz", "objstate.npz", "record/chunks.npz", "record/whitebox.npz", *frames]
    receipt = {
        "schema": "tower_rollout_acceptance/v1",
        **episode_identity(row),
        "split": row["split"],
        "deployment": deployment,
        "accepted_at": datetime.now(timezone.utc).isoformat(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "steps": meta["steps"],
        "verdict": meta["real_verdict"]["verdict"],
        "success_flag": meta["success"],
        "queries": queries,
        "decoded_frames": frames,
        "attempt": str(attempt.relative_to(campaign)),
        "files": {name: fingerprint(source / name) for name in required},
    }
    with (source / RECEIPT).open("x", encoding="utf-8") as file:
        json.dump(receipt, file, indent=2, allow_nan=False)
        file.write("\n")
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.rename(destination)
    return receipt


def already_accepted(campaign, row, deployments):
    destination = episode_path(campaign / "episodes" / f"r{int(row['round']):02d}", row)
    if not destination.exists():
        return False
    receipt = json.loads((destination / RECEIPT).read_text())
    require(receipt["schema"] == "tower_rollout_acceptance/v1" and receipt["deployment"] in deployments,
            f"Existing accepted rollout has another deployment: {destination}")
    require(episode_identity(row) == {key: receipt[key] for key in episode_identity(row)},
            f"Existing accepted rollout has another identity: {destination}")
    require(receipt["split"] == row["split"], f"Existing accepted rollout has another split: {destination}")
    for name, record in receipt["files"].items():
        require((destination / name).stat().st_size == record["bytes"], f"Published file size changed: {destination / name}")
    return True

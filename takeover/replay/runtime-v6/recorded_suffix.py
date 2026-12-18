"""Record one RGB frame per applied suffix action, and check the replay."""

from pathlib import Path
import shutil
import tempfile

import numpy as np

CAMERAS = {"cam_head", "cam_left_wrist", "cam_right_wrist"}
ACTION_PREFIX = "suffix_action_"


def record_suffix(env, path, expected_frames, robots, skip_obs=False, *, trace=None, capture=None, record_to=None, source_frames=None):
    with np.load(path, allow_pickle=False) as data:
        actions = {name.removeprefix(ACTION_PREFIX): data[name]
                   for name in data.files if name.startswith(ACTION_PREFIX)}
        states = {
            env.robot_manager.process_name(robot.arm_name):
                data[f"suffix_state_{env.robot_manager.process_name(robot.arm_name)}"]
            for robot in robots
        }
    if expected_frames <= 0 or not actions:
        raise ValueError(f"{path}: empty recorded suffix")
    full_length = expected_frames if source_frames is None else int(source_frames)
    if full_length < expected_frames:
        raise ValueError('The expected replay is longer than its source suffix')
    for key, values in (actions | states).items():
        if values.ndim != 2 or len(values) != full_length or not np.isfinite(values).all():
            raise ValueError(f"{path}: invalid {key} array of shape {values.shape}")

    # take_action may ask for a terminal observation internally. Drop that
    # recorder callback and write exactly one observation at the end of each
    # action, including the terminal action itself.
    emit_frame = env._stream_vision
    start = int(env.take_action_cnt[0])
    errors = np.empty(expected_frames)
    observations = {key: [] for key in states}
    poses = {key: [] for key in states}
    env._stream_vision = lambda *_args, **_kwargs: None
    try:
        for i in range(expected_frames):
            env.end_flag[0] = False
            env.take_action({key: values[i].tolist() for key, values in actions.items()})
            if int(env.take_action_cnt[0]) != start + i + 1:
                raise RuntimeError(f"Recorded suffix action {i + 1} was skipped")
            if trace is not None:
                trace.append(env)
            if not skip_obs:
                obs = capture(env) if capture else env.get_obs()
                vision = obs.get("vision", {})
                if not CAMERAS <= vision.keys() or any(
                    vision[cam].get("color") is None for cam in CAMERAS
                ):
                    raise RuntimeError(f"Camera observations missing at suffix action {i + 1}")
                emit_frame(0, obs)
            step_errors = []
            for robot in robots:
                key = env.robot_manager.process_name(robot.arm_name)
                joint = np.asarray(env.robot_manager.get_joint(robot)[0], dtype=np.float64)
                observations[key].append(joint.copy())
                pose = env.robot_manager.get_real_endpose(robot, env_idx_list=[0], is_relative=False)[0]
                poses[key].append(np.asarray(pose, dtype=np.float64).copy())
                step_errors.append(float(np.abs(joint - states[key][i]).max()))
            errors[i] = max(step_errors)
    finally:
        env._stream_vision = emit_frame

    if record_to is not None:
        tensors = {f'{ACTION_PREFIX}{key}': values[:expected_frames] for key, values in actions.items()}
        tensors.update({f'suffix_state_{key}': values for key, values in observations.items()})
        tensors.update({f'suffix_ee_{key}': values for key, values in poses.items()})
        if any(len(values) != expected_frames or not np.isfinite(values).all() for values in tensors.values()):
            raise RuntimeError('Invalid newly replayed action or realized arm state array')
        np.savez_compressed(record_to, **tensors)
    if skip_obs:
        if not np.isfinite(errors).all():
            raise RuntimeError("Replay produced non-finite joint readings")
        return {"frames": {}, "obs_skipped": True,
                "max_joint_error_rad": float(errors.max()),
                "p95_joint_error_rad": float(np.percentile(errors, 95)),
                "first_joint_error_rad": float(errors[0])}
    writers = env.video_writers.get(0, {})
    frame_counts = {cam: writer.n_frames for cam, writer in writers.items()}
    if frame_counts != dict.fromkeys(CAMERAS, expected_frames):
        raise RuntimeError(f"Expected {expected_frames} frames per camera, got {frame_counts}")
    if not np.isfinite(errors).all():
        raise RuntimeError("Replay produced non-finite joint readings")
    return {"frames": frame_counts, "max_joint_error_rad": float(errors.max()),
            "p95_joint_error_rad": float(np.percentile(errors, 95)),
            "first_joint_error_rad": float(errors[0])}


def save_videos(env, out_dir, attempt):
    out = Path(out_dir)
    videos = sorted(f"attempt{attempt}_{cam}_success.mp4" for cam in CAMERAS)
    # EvalEnv finalizes via os.replace, so its first destination must share
    # a filesystem with the encoder temporary files.
    with tempfile.TemporaryDirectory(dir=env._stream_dir) as tmp_dir:
        tmp = Path(tmp_dir)
        env.save_video(0, str(tmp / f"attempt{attempt}.mp4"), "success")
        if not all((tmp / video).is_file() for video in videos):
            raise RuntimeError(f"Video finalization failed in {out_dir}")
        for video in videos:
            staging = out / (video + ".tmp")
            shutil.move(str(tmp / video), staging)
            staging.replace(out / video)
    return videos

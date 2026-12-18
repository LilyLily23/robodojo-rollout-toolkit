"""Offline dense inference on the sealed R3/R4 camera and control streams."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import socket
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import av
import numpy as np


SCHEMA = "pi05-dense-replay-v1"
CHECKPOINT = "RoboDojo-sim-arx_x5-joint-0/59999"
CAMERAS = dict(cam_head="cam_high", cam_left_wrist="cam_left_wrist", cam_right_wrist="cam_right_wrist")
ARMS = ("left", "right")
GRIP_SCALE = (-0.01, 0.044)
GRIP_BACKSTEP_S = 0.0032
SEED_DOMAIN = 0x44524E53


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_plan(path):
    data = path.read_bytes()
    rows = list(map(json.loads, data.splitlines()))
    require(len(rows) == len({r["id"] for r in rows}) == 2040, "Invalid plan count or duplicate IDs")
    for row in rows:
        name, n = row["id"], row["steps"]
        require(re.fullmatch(r"round-0[34]/[a-z_]+/selector[0-2]/layout\d+", name), name)
        added = [t for t in range(1, n) if t % 50 and (t % 10 == 0 or t % 25 == 0)]
        require(row["original_steps"] == list(range(0, n, 50)) and row["frames"] == n + len(row["original_steps"]), name)
        require(row["added_steps"] == added and row["added_state_rows"] == [t-1 for t in added]
                and row["added_video_frames"] == [t+t//50 for t in added], name)
    require(sum(len(r["added_steps"]) for r in rows) == 112195, "Unexpected added grid size")
    return rows, sha256(data).hexdigest()


def reconstructed_state(episode, n):
    with np.load(episode/"objstate.npz", allow_pickle=False) as obj:
        require(np.array_equal(obj["step_idx"], np.arange(1, n+1)), f"{episode}: object state step index")
        names = json.loads(str(obj["robot_names"]))
        indices = [names.index(f"{arm}_arm_joint_state") for arm in ARMS]
        pos = obj["robot_grip_pos"][:, indices, 0].astype(np.float64)
        vel = obj["robot_grip_vel"][:, indices, 0].astype(np.float64)
        arms = obj["robot_arm_pos"][:, indices, :6]
    lo, hi = GRIP_SCALE
    measured = (pos - GRIP_BACKSTEP_S * vel - lo) / (hi - lo)
    parts = []
    with np.load(episode/"traj.npz", allow_pickle=False) as traj:
        for i, arm in enumerate(ARMS):
            angles = traj[f"state_{arm}_arm_joint_state"].astype(np.float32)
            command = traj[f"action_{arm}_ee_joint_state"]
            require(angles.shape == (n, 6) and np.array_equal(angles, arms[:, i]) and command.shape == (n, 1),
                    f"{episode}: invalid robot trajectory for {arm}")
            estimated = np.clip(np.clip(command[:, 0], 0, 1), measured[:, i]-0.2, measured[:, i]+0.2)
            parts += [angles, estimated[:, None]]
    state = np.concatenate(parts, axis=1).astype("<f4")
    require(np.isfinite(state).all(), f"{episode}: invalid reconstructed state")
    return state


def references(episode, plan, processor):
    items = list(map(json.loads, (episode/"probe/alignment.jsonl").read_bytes().splitlines()))
    require([x["control_step"] for x in items] == plan["original_steps"], f"{episode}: original grid")
    prompt = None
    anchors = {}
    for index, row in enumerate(items):
        step = row["control_step"]
        chunk = f"hidden/query-{index:06d}"
        require(row["query_idx"] == index and row["policy_seed"] == plan["policy_seed"]
                and row["probe_chunk"] == chunk and row["video_frames"].keys() == CAMERAS.keys()
                and all(v["frame_idx"] == step+index and v["video_fps"] == 25 for v in row["video_frames"].values()),
                f"{episode}: original alignment at {step}")
        path = episode/"probe"/chunk/"arrays.npz"
        with np.load(path, allow_pickle=False) as arrays:
            ids, mask = arrays["token_ids"], arrays["token_mask"]
            text = processor.decode(ids[mask].tolist())
        match = re.match(r"^Task: (.*), State:", text)
        require(match and (prompt is None or prompt == match[1]), f"{episode}: ambiguous instruction: {text!r}")
        prompt = match[1]
        anchors[step] = (ids, mask, path)
    return prompt, anchors


def frames(container, target_indices, expected_count, camera):
    stream = container.streams.video[0]
    stream.codec_context.thread_count = 1
    require(stream.average_rate == 25 and stream.codec_context.name == "h264", f"{camera}: expected 25 fps H.264")
    count = 0
    for index, frame in enumerate(container.decode(stream)):
        count += 1
        if index in target_indices:
            yield index, np.ascontiguousarray(frame.to_ndarray(format="rgb24").transpose(2, 0, 1))
    require(count == expected_count, f"{camera}: {count} decoded frames, expected {expected_count}")


def video_inputs(episode, steps, expected_count):
    indices = {t+t//50: t for t in steps}
    with ExitStack() as stack:
        streams = []
        for camera, alias in CAMERAS.items():
            paths = list(episode.glob(f"rollout_{camera}_*.mp4"))
            require(len(paths) == 1, f"{episode}: expected exactly one {camera} video")
            streams.append((alias, frames(stack.enter_context(av.open(str(paths[0]))), indices, expected_count, camera)))
        remaining = iter(sorted(indices))
        for bundle in zip(*(iterator for _, iterator in streams), strict=True):
            index = next(remaining, None)
            require(all(i == index for i, _ in bundle), f"{episode}: unsynchronized decode")
            yield indices[index], {name: rgb for (name, _), (_, rgb) in zip(streams, bundle, strict=True)}
        require(next(remaining, None) is None, f"{episode}: missing frames")


def write_episode(destination, arrays, receipt):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".pending-") as tmp:
        tree = Path(tmp)
        archive = tree/"arrays.npz"
        with archive.open("xb") as out:
            np.savez_compressed(out, **arrays)
            out.flush()
            import os
            os.fsync(out.fileno())
        with archive.open("rb") as stream:
            receipt.update(bytes=archive.stat().st_size, sha256=file_digest(stream, "sha256").hexdigest())
        document = tree/"receipt.json"
        with document.open("x", encoding="utf-8") as out:
            out.write(json.dumps(receipt, ensure_ascii=False, allow_nan=False, sort_keys=True)+"\n")
            out.flush()
            os.fsync(out.fileno())
        for path in (archive, document, tree):
            path.chmod(0o777)
        require(not destination.exists(), f"{destination}: concurrent publication")
        tree.rename(destination)


def receipt_identity(plan, digest):
    return {"schema": SCHEMA, "id": plan["id"], "steps": plan["added_steps"],
            "policy_seed": plan["policy_seed"], "plan_sha256": digest,
            "video_frames": plan["added_video_frames"], "state_rows": plan["added_state_rows"]}


def completed(destination, plan, digest):
    if not destination.exists():
        return False
    archive = destination/"arrays.npz"
    row = json.loads((destination/"receipt.json").read_bytes())
    require(all(row[k] == v for k, v in receipt_identity(plan, digest).items()), f"{destination}: conflicting receipt")
    with archive.open("rb") as stream:
        require(archive.stat().st_size == row["bytes"] and file_digest(stream, "sha256").hexdigest() == row["sha256"],
                f"{destination}: corrupt existing archive")
    return True


def one_episode(raw, plan, digest, sampler, processor, storage, jax, output, canary):
    begin = perf_counter()
    episode = raw/plan["id"]
    state = reconstructed_state(episode, plan["steps"])
    prompt, anchors = references(episode, plan, processor)
    added = set(plan["added_steps"][:4] if canary else plan["added_steps"])
    # Audit original anchors with the same input transforms, but rerun only
    # selected anchors in the canary. Never replace a real action query.
    compared = {step for step in anchors if step > 0}
    validation_images = {name: np.zeros((3, 224, 224), np.uint8) for name in CAMERAS.values()}
    tokens_agree = 0
    for step in sorted(compared):
        ids, mask, _ = anchors[step]
        actual = sampler.policy._input_transform({"state": state[step-1], "images": validation_images, "prompt": prompt})
        tokens_agree += int(np.array_equal(ids, actual["tokenized_prompt"]) and np.array_equal(mask, actual["tokenized_prompt_mask"]))

    comparison_steps = set(sorted(compared)[:1]) if canary else set()
    if canary:
        added |= {t for t in (10, 25) if t in plan["added_steps"]}
    result = {}
    comparisons = []
    times = []
    seed = jax.random.key(plan["policy_seed"])
    replay_key = jax.random.fold_in(seed, SEED_DOMAIN)
    for step, images in video_inputs(episode, added | comparison_steps, plan["frames"]):
        obs = {"state": state[step-1], "images": images, "prompt": prompt}
        if step in comparison_steps:
            key = seed
            for _ in range(step//50):
                key = jax.random.split(key)[0]
        else:
            key = jax.random.fold_in(replay_key, step)
        start = perf_counter()
        action, hidden = sampler.infer(obs, rng=key)
        times.append(perf_counter() - start)
        for name, value in {**hidden, "predicted_actions": action["actions"]}.items():
            require(np.isfinite(value.astype(np.float32)).all(), f"{episode}:{step}: {name} not finite")
        arrays = storage(hidden, action["actions"])
        if step in comparison_steps:
            with np.load(anchors[step][2], allow_pickle=False) as ref:
                metrics = {}
                for name, value in hidden.items():
                    if value.dtype.name != "bfloat16":
                        continue
                    a = ref[name].view(value.dtype).astype(np.float32).ravel()
                    b = value.astype(np.float32).ravel()
                    metrics[name] = {"cosine": float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b))),
                                     "mean_abs": float(np.abs(a-b).mean())}
                comparisons.append({"step": step, "hidden": metrics,
                                    "tokens_exact": bool(np.array_equal(arrays["token_ids"], ref["token_ids"]))})
            continue
        for name, value in arrays.items():
            result.setdefault(name, []).append(value)
    report = {"id": plan["id"], "instruction": prompt, "state_anchor_tokens_exact": tokens_agree,
              "state_anchor_tokens_total": len(compared), "comparisons": comparisons,
              "additions": len(added), "median_query_s": float(np.median(times)) if times else None,
              "seconds": round(perf_counter()-begin, 2)}
    if not canary:
        steps = plan["added_steps"]
        require(len(result["vlm_pooled"]) == len(steps), f"{episode}: incomplete hidden grid")
        arrays = {name: np.stack(values) for name, values in result.items()}
        result.clear()
        arrays.update(control_step=np.array(steps, dtype="<i4"),
                      video_frame=np.array(plan["added_video_frames"], dtype="<i4"),
                      state_row=np.array(plan["added_state_rows"], dtype="<i4"),
                      replay_state=state[np.asarray(plan["added_state_rows"])],
                      grid_10=np.array([t%10 == 0 for t in steps]),
                      grid_25=np.array([t%25 == 0 for t in steps]))
        receipt = receipt_identity(plan, digest) | report | {"checkpoint": CHECKPOINT, "worker": socket.gethostname(),
                   "source": "offline_reconstructed_observation", "executed": False,
                   "input_video": "three H.264 RGB decoded streams", "rng_domain": SEED_DOMAIN,
                   "gripper_scale": GRIP_SCALE, "gripper_backstep_s": GRIP_BACKSTEP_S}
        write_episode(output/plan["id"], arrays, receipt)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("raw-root", "plan", "output-root", "repo", "checkpoint", "legacy"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--episode", action="append")
    parser.add_argument("--canary", action="store_true", help="Small inference check; never write production output")
    args = parser.parse_args()
    require(0 <= args.shard < args.shards, "Invalid shard")
    plan, digest = read_plan(args.plan)
    rows = plan[args.shard::args.shards]
    if args.episode:
        rows = [r for r in rows if r["id"] in args.episode]
        require(len(rows) == len(set(args.episode)), "Requested episode missing from shard")
    if not args.canary:
        output = args.output_root.resolve(strict=True)
        raw = args.raw_root.resolve(strict=True)
        require(output == args.output_root and output != raw and raw not in output.parents, "Refuse to write inside original raw")
        rows = [r for r in rows if not completed(output/r["id"], r, digest)]
    else:
        require(args.episode is not None or len(rows) <= 12, "Canary requires an explicit sample")
        output = None
    if not rows:
        return
    sys.path[:0] = [str(args.legacy), str(args.legacy/"policy"), str(args.repo), str(args.repo/"XPolicyLab")]
    import jax
    from hidden.sampler import PolicySampler
    from hidden.text_capture import TextCapture
    from policy_server import load_policy
    from sidecar import _storage_arrays

    model = load_policy(args.repo, args.checkpoint, "build_tower")
    sampler = PolicySampler(model.policy)
    text = TextCapture()
    text.wrap(model.policy._input_transform)({"state": np.zeros(14, np.float32),
        "images": {name: np.zeros((3, 224, 224), np.uint8) for name in CAMERAS.values()}, "prompt": "test"})
    require(text.processor is not None, "Could not recover stock tokenizer")
    for row in rows:
        one_episode(args.raw_root, row, digest, sampler, text.processor, _storage_arrays, jax, output, args.canary)


if __name__ == "__main__":
    main()

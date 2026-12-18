"""Check offline observation construction against archived live query sidecars."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import av
import jax
import numpy as np

CAMERAS = {"cam_head": "cam_high", "cam_left_wrist": "cam_left_wrist", "cam_right_wrist": "cam_right_wrist"}
ARMS = ("left", "right")


def get_prompt(reference, processor):
    text = processor.decode(reference["token_ids"][reference["token_mask"]].tolist())
    match = re.match(r"^Task: (.*), State:", text)
    if match is None:
        raise ValueError(f"Cannot decode archived instruction: {text!r}")
    return match[1]


def video_frames(path, targets):
    found = {}
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        for idx, frame in enumerate(src.decode(stream)):
            if idx in targets:
                found[idx] = np.ascontiguousarray(frame.to_ndarray(format="rgb24").transpose(2, 0, 1))
            if idx == max(targets):
                break
    if found.keys() != targets:
        raise ValueError(f"Missing video frames: {path}")
    return found


METHODS = ("action_clipped", "limit_post", "limit_back_half", "limit_back", "limit_back_2", "limit_back_3", "limit_previous")

def capture_state(traj, gripper, row, method):
    parts = []
    for i, side in enumerate(ARMS):
        arm = traj[f"state_{side}_arm_joint_state"][row]
        a = traj[f"action_{side}_ee_joint_state"][row, 0]
        g, v = map(float, gripper[row, i]); prev = float(gripper[max(0,row-1),i,0])
        val = np.clip(a, 0, 1)
        points = {"limit_post": g, "limit_back_half": g-.002*v, "limit_back": g-.004*v,
                  "limit_back_2": g-.008*v, "limit_back_3": g-.012*v, "limit_previous": prev}
        values = {name: np.clip(val, pos/.044-.2, pos/.044+.2) for name,pos in points.items()}
        values["action_clipped"] = val
        parts.extend((arm, [values[method]]))
    return np.concatenate(parts).astype(np.float32)


def metric(a, b):
    a, b = a.astype(np.float32).reshape(-1), b.astype(np.float32).reshape(-1)
    cos = np.dot(a,b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return {"cosine": float(cos), "mean_abs": float(np.mean(np.abs(a-b))),
            "max_abs": float(np.max(np.abs(a-b)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    stage = Path(__file__).resolve().parent
    legacy = stage.parent / "probe-2round"
    source = root / "projects/RoboDojo"
    sys.path[:0] = [str(legacy), str(legacy/"policy"), str(source), str(source/"XPolicyLab")]
    from policy_server import load_policy
    from hidden.sampler import PolicySampler
    from hidden.text_capture import TextCapture
    task = "build_tower"
    checkpoint = source/"XPolicyLab/policy/Pi_05/checkpoints/RoboDojo-sim-arx_x5-joint-0/59999"
    model = load_policy(source, checkpoint, task)
    sampler = PolicySampler(model.policy)
    raw = root/"delivery_20261201/raw"
    counts = Counter()
    cases = []
    for example in json.loads((stage/"input_audit.json").read_bytes())["samples"]:
        ep = raw/example["episode"]
        rows = [json.loads(line) for line in (ep/"probe/alignment.jsonl").read_bytes().splitlines()]
        cameras = {alias: next(ep.glob(f"rollout_{cam}_*.mp4")) for cam,alias in CAMERAS.items()}
        first = {alias: video_frames(path, {0})[0] for alias,path in cameras.items()}
        text = TextCapture()
        text.wrap(model.policy._input_transform)({"state": np.zeros(14,np.float32), "images": first, "prompt": "test"})
        if text.processor is None:
            raise RuntimeError("Missing policy tokenizer")
        with np.load(ep/"objstate.npz",allow_pickle=False) as f:
            names = json.loads(str(f["robot_names"]))
            indices = [names.index(f"{arm}_arm_joint_state") for arm in ARMS]
            gripper = np.stack((f["robot_grip_pos"][:,indices,0],f["robot_grip_vel"][:,indices,0]),axis=-1)
        with np.load(ep/"traj.npz",allow_pickle=False) as f:
            traj = dict(f)
        case = {"id": example["episode"], "prompts": set(), "matches": Counter(), "anchors": 0}
        for row in rows[1:]:
            step = row["control_step"]
            with np.load(ep/"probe"/row["probe_chunk"]/"arrays.npz",allow_pickle=False) as ref:
                prompt = get_prompt(ref,text.processor)
                case["prompts"].add(prompt)
                for method in METHODS:
                    state = capture_state(traj,gripper,step-1,method)
                    actual = model.policy._input_transform({"state":state,"images":first,"prompt":prompt})
                    agree = all(np.array_equal(ref[k], actual["tokenized_prompt" if k=="token_ids" else "tokenized_prompt_mask"]) for k in ("token_ids","token_mask"))
                    case["matches"][method] += agree
                case["anchors"] += 1
        case["prompts"] = sorted(case["prompts"])
        counts.update(case["matches"])
        cases.append(case)
        print(json.dumps(case, ensure_ascii=False), flush=True)
    best = counts.most_common(1)[0][0]
    total = sum(case["anchors"] for case in cases)
    print(json.dumps({"token_matches": counts, "total": total, "candidate": best}), flush=True)
    comparisons = []
    for case in cases:
        ep = raw/case["id"]
        rows = [json.loads(line) for line in (ep/"probe/alignment.jsonl").read_bytes().splitlines()]
        row = rows[1]
        steps = (10,25,50)
        frame_map = {t: t+t//50 for t in steps}
        files = {alias: next(ep.glob(f"rollout_{cam}_*.mp4")) for cam,alias in CAMERAS.items()}
        cameras = {alias:video_frames(path,set(frame_map.values())) for alias,path in files.items()}
        with np.load(ep/"objstate.npz",allow_pickle=False) as obj, np.load(ep/"traj.npz",allow_pickle=False) as f:
            names=json.loads(str(obj["robot_names"]))
            indices = [names.index(f"{arm}_arm_joint_state") for arm in ARMS]
            gripper = np.stack((obj["robot_grip_pos"][:,indices,0],obj["robot_grip_vel"][:,indices,0]),axis=-1)
            traj = dict(f)
        if len(case["prompts"]) != 1:
            raise RuntimeError(f"Nonconstant prompt: {case}")
        for step in steps:
            obs = {"state":capture_state(traj,gripper,step-1,best), "images":{k:v[frame_map[step]] for k,v in cameras.items()}, "prompt":case["prompts"][0]}
            key = jax.random.key(row["policy_seed"])
            if step == 50:
                key = jax.random.split(key)[0]  # Replay the live query-1 pre-split cursor.
            else:
                key = jax.random.fold_in(jax.random.fold_in(key, 0x44524E53), step)
            actions, hid = sampler.infer(obs,rng=key)
            assert all(np.isfinite(v.astype(np.float32)).all() for v in hid.values())
            assert actions["actions"].shape == (50,14) and np.isfinite(actions["actions"]).all()
            result = {"id": case["id"], "step":step, "frame":frame_map[step], "grid":list(s for s in (10,25) if step%s==0)}
            if step == 50:
                with np.load(ep/"probe"/row["probe_chunk"]/"arrays.npz",allow_pickle=False) as ref:
                    for k in ("token_ids","token_mask","instruction_token_mask","state_token_mask","modality_valid_counts","denoise_t"):
                        result.setdefault("exact", {})[k] = bool(np.array_equal(ref[k],hid[k]))
                    result["hidden"] = {k:metric(ref[k].view(hid[k].dtype),hid[k]) for k in ("vlm_pooled","ae_pooled","ae_final_tokens","ae_selected_tokens")}
                    result["action"] = metric(ref["predicted_actions"],actions["actions"])
            comparisons.append(result)
            print(json.dumps(result,allow_nan=False), flush=True)
    report = {"state_method":best, "anchor_token_matches":dict(counts), "num_anchors":total,"cases":cases,"comparisons":comparisons}
    out = stage/"canary-limiter-audit.json.pending"
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    out.replace(stage/"canary-limiter-audit.json")


if __name__ == "__main__":
    main()

"""Send one simulated observation through the real XPolicyLab websocket API."""

import json
import sys
import time
import uuid

import numpy as np
from client_server.ws.model_client import WsModelClient


def make_vision(height, width):
    cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    colors = (73, 135, 197)
    vision = {}
    for channel, (camera, color) in enumerate(zip(cameras, colors)):
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:, :, channel] = color
        image[height // 4 : height // 2, width // 4 : width // 2, :] = 215
        vision[camera] = {"color": image}
    return vision


def probe_pi05(client, instruction):
    joint = np.zeros(6, dtype=np.float32)
    grip = np.asarray([0.05], dtype=np.float32)
    obs = {
        "vision": make_vision(224, 224),
        "instruction": instruction,
        "state": {
            "left_arm_joint_state": joint,
            "right_arm_joint_state": joint,
            "left_ee_joint_state": grip,
            "right_ee_joint_state": grip,
        },
    }
    client.call(func_name="reset")
    client.call(func_name="update_obs", obs=obs)
    return client.call(func_name="get_action"), 50, {
        "left_arm_joint_state": 6,
        "right_arm_joint_state": 6,
        "left_ee_joint_state": 1,
        "right_ee_joint_state": 1,
    }, {}


def probe_wallx(client, task, instruction, context):
    from XPolicyLab.policy.WallX.memory_client import KFMemClientState

    state = KFMemClientState(context)
    state.reset(client.call(func_name="reset"))
    assert state.rng_state is not None, "CUDA reset did not return client RNG state"
    vision = make_vision(480, 640)
    now = 4
    for frame in range(now + 1):
        state.record_frame(frame, vision["cam_head"]["color"])
    obs = {
        "vision": vision,
        "instruction": instruction,
        "task_id": task,
        "sim_frame": now,
        "state": {
            "left_ee_pose": [0.30, 0.10, 0.90, 1.0, 0.0, 0.0, 0.0],
            "right_ee_pose": [0.30, -0.10, 0.90, 1.0, 0.0, 0.0, 0.0],
            "left_ee_joint_state": [0.05],
            "right_ee_joint_state": [0.05],
        },
        "kfmem_client_state_v1": state.request_state(now),
        "kfmem_history": state.history(now),
    }
    result = client.call(func_name="infer", obs=obs)
    state.accept_result(result["kfmem_state"])
    assert state.prev_sim_frame == now
    return result["actions"], 32, {
        "left_ee_pose": 7,
        "right_ee_pose": 7,
        "left_ee_joint_state": 1,
        "right_ee_joint_state": 1,
    }, {"kfmem_frame": state.prev_sim_frame, "kfmem_ring_plan": state.ring_plan}


def main():
    policy, host, port, task = sys.argv[1:]
    instruction = task.replace("_", " ")
    probe_id = "migration-smoke-" + uuid.uuid4().hex[:8]
    client = WsModelClient(
        url=f"ws://{host}:{port}", evaluation_id=probe_id, trial_id=probe_id,
        request_timeout_s=180.0, max_connect_attempts=1, connect_timeout_s=4.0,
        ws_ping_timeout_s=180.0,
    )
    start = time.monotonic()
    try:
        if policy == "pi05":
            actions, length, dimensions, extra = probe_pi05(client, instruction)
        else:
            actions, length, dimensions, extra = probe_wallx(client, task, instruction, probe_id)
        assert isinstance(actions, list) and len(actions) == length, type(actions)
        rows = []
        for action in actions:
            assert isinstance(action, dict) and action.keys() == dimensions.keys(), action
            parts = [np.asarray(action[key], dtype=np.float64) for key in dimensions]
            assert [part.shape for part in parts] == [(dim,) for dim in dimensions.values()]
            rows.append(np.concatenate(parts))
        values = np.stack(rows)
        assert np.isfinite(values).all(), "Actions include NaN or Inf"
        print(json.dumps({
            "policy": policy, "task": task, "shape": values.shape, "fields": dimensions,
            "min": float(values.min()), "max": float(values.max()),
            "elapsed_s": round(time.monotonic() - start, 3), **extra,
        }, sort_keys=True))
    finally:
        client.close()


if __name__ == "__main__":
    main()

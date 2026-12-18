#!/usr/bin/env python3
"""wallx_probe2.py — WallX server 官方协议 probe：reset → 每 replan 步一次 infer（携带 kfmem 状态）。
用法: PYTHONPATH=<shared XPolicyLab>:<s4_ops>:<ops> python s4_ops/wallx_probe2.py 6020 [--chunks 3]
"""
import json
import sys
import time

import numpy as np

XPL = "/mnt/public/hhx/projects/RoboDojo/XPolicyLab"
WX = "/mnt/public/hhx/timing_value_rd/wallx_run/XPolicyLab/policy/WallX"
sys.path.insert(0, "/mnt/public/hhx/timing_value_rd/ops")
sys.path.insert(0, XPL)
sys.path.insert(0, WX)
from latency_probe import ProbeClient  # noqa: E402
from memory_client import KFMemClientState  # noqa: E402

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 6020
CHUNKS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
REPLAN = 16
CHUNK = 32


class Frames:
    def __init__(self):
        self.i = 0

    def next(self):
        self.i += 1
        rng = np.random.default_rng(self.i)
        return {"vision": {c: {"color": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)} for c in CAMS},
                "state": {"left_ee_pose": np.r_[rng.normal(0, 0.1, 3), [1.0, 0, 0, 0]].astype(np.float32),
                          "right_ee_pose": np.r_[rng.normal(0, 0.1, 3), [1.0, 0, 0, 0]].astype(np.float32),
                          "left_ee_joint_state": np.array([1.0], np.float32),
                          "right_ee_joint_state": np.array([1.0], np.float32)},
                "instruction": "fold the clothes"}


def main():
    print(f"=== WallX official-protocol probe :{PORT} chunks={CHUNKS} ===")
    c = ProbeClient(url=f"ws://127.0.0.1:{PORT}", evaluation_id="a100-wallx", trial_id="probe-infer",
                    request_timeout_s=600.0, connect_timeout_s=20.0,
                    max_connect_attempts=2, max_connect_seconds=60.0)
    ctx = f"xpl-probe-{int(time.time())}"
    state = KFMemClientState(ctx)
    r = c.call_frame("reset")
    _rp = r.payload.get("result") if isinstance(r.payload, dict) and "result" in r.payload else r.payload
    state.reset(_rp)
    print("  reset ok")
    frames = Frames()
    _obs0 = frames.next()  # 先用一帧把 frame_ids 从 0 开始占位
    state.record_frame(0, _obs0["vision"]["cam_head"]["color"])
    for chunk_i in range(CHUNKS):
        # 记录 replan 帧（模拟 16 步执行）
        for _ in range(REPLAN):
            obs = frames.next()
            state.record_frame(frames.i - 1, obs["vision"]["cam_head"]["color"])
        observation = {
            **obs,
            "task_id": "fold_clothes",
            "sim_frame": frames.i - 1,
            "kfmem_client_state_v1": state.request_state(frames.i - 1),
            "kfmem_history": state.history(frames.i - 1),
        }
        t0 = time.perf_counter()
        try:
            res = c.call_frame("infer", observation)
        except Exception as exc:
            print(f"  chunk{chunk_i} infer FAIL: {type(exc).__name__}: {exc}")
            break
        wall = (time.perf_counter() - t0) * 1000
        payload = res.payload.get("result") if isinstance(res.payload, dict) and "result" in res.payload else res.payload
        actions = payload.get("actions")
        lat = payload.get("latency_ms")
        n = len(actions) if isinstance(actions, list) else None
        keys = list(actions[0].keys()) if n else None
        print(f"  chunk{chunk_i}: len={n} latency_ms={None if lat is None else round(lat,1)} wall={wall:.0f}ms keys={keys}")
        if n:
            a = np.concatenate([np.atleast_1d(actions[j][k]).ravel().astype(float) for j in range(n) for k in keys])
            print(f"    dims={{{', '.join(f'{k}:{len(np.atleast_1d(actions[0][k]))}' for k in keys)}}} min={a.min():.3f} max={a.max():.3f} std={a.std():.4f}")
            state.accept_result(payload["kfmem_state"])
    try:
        c.call_frame("reset")
    except Exception:
        pass
    try:
        c.close()
    except Exception:
        pass
    print("done")


if __name__ == "__main__":
    main()

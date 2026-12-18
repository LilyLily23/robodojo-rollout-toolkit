#!/usr/bin/env python3
"""wallx_probe.py — WallX server 真推理 probe：EE16 action dict + chunk 32 + 延迟。
obs 与 RoboDojo env 原生一致：vision 3×HWC uint8 RGB；state=EE16（left/right_ee_pose(7)+left/right_ee_joint_state(1)）。
"""
import sys
import time

import numpy as np

XPL = "/media/star/Work/Sim/projects/RoboDojo/XPolicyLab"
sys.path.insert(0, XPL)
sys.path.insert(0, "/media/star/Work/Sim/timing_value_rd/ops")
sys.path.insert(0, "/media/star/Work/Sim/timing_value_rd/ops")
from latency_probe import ProbeClient  # noqa: E402

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 6020
CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def make_obs(seed=0, instruction="fold the clothes"):
    rng = np.random.default_rng(seed)
    return {"vision": {c: {"color": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)} for c in CAMS},
            "state": {
                "left_ee_pose": np.r_[rng.normal(0, 0.2, 3), [1.0, 0, 0, 0]].astype(np.float32),
                "right_ee_pose": np.r_[rng.normal(0, 0.2, 3), [1.0, 0, 0, 0]].astype(np.float32),
                "left_ee_joint_state": np.array([1.0], np.float32),
                "right_ee_joint_state": np.array([1.0], np.float32),
            },
            "instruction": instruction}


def call(c, fn, obs=None):
    t0 = time.perf_counter()
    try:
        r = c.call_frame(fn, obs)
        return True, (time.perf_counter() - t0) * 1000, r.payload
    except Exception as exc:
        return False, (time.perf_counter() - t0) * 1000, f"{type(exc).__name__}: {exc}"


def main():
    print(f"=== WallX probe :{PORT} ===")
    c = ProbeClient(url=f"ws://127.0.0.1:{PORT}", evaluation_id="a100-wallx", trial_id="probe1",
                    request_timeout_s=300.0, connect_timeout_s=20.0,
                    max_connect_attempts=2, max_connect_seconds=60.0)
    obs = make_obs(0)
    ok, ms, _ = call(c, "reset")
    print(f"  reset ok={ok} {ms:.0f}ms")
    ok, ms, _ = call(c, "update_obs", obs)
    print(f"  update_obs ok={ok} {ms:.0f}ms")
    for i in range(3):
        ok, ms, g = call(c, "get_action", obs)
        if not ok:
            print(f"  get_action#{i} FAIL {ms:.0f}ms {g}")
            break
        res = g.get("result")
        n = len(res) if isinstance(res, list) else None
        keys = list(res[0].keys()) if n else None
        lat = g.get("latency_ms")
        print(f"  get_action#{i}: ok len={n} latency={None if lat is None else round(lat,1)}ms wall={ms:.0f}ms keys={keys}")
        if n:
            dims = {k: len(np.atleast_1d(res[0][k])) for k in keys}
            a = np.concatenate([np.atleast_1d(res[j][k]).ravel().astype(float) for j in range(n) for k in keys])
            print(f"     action dims={dims} min={a.min():.3f} max={a.max():.3f} std={a.std():.4f}")
            for _ in range(n):  # chunk 内每 action 一条 obs
                ok, _m, p = call(c, "update_obs", obs)
                if not ok:
                    print(f"     in-chunk update_obs failed: {p}")
                    break
    ok, ms, _ = call(c, "reset")
    print(f"  final reset ok={ok} {ms:.0f}ms")
    try:
        c.close()
    except Exception:
        pass
    print("done")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""A100 本地纯推理延迟探针（TimingValue-RD）。

直连 127.0.0.1:<port>（不经 WAN），用项目自带 `WsModelClient` 的协议层，
对 VPP2 / Pi_05 各跑 N 次 `update_obs` + `get_action`，分别统计：

  - get_action 的服务端 latency_ms  ← **纯推理耗时**（一次 action chunk 的模型时间；
                                      VPP2 replan_steps=24，单步 ≈ get_action_ms/24）
  - update_obs 的服务端 latency_ms  ← obs 编码 / 历史记录（CPU）耗时
  - 客户端侧 wall：update_obs 与 get_action 两次 RTT 各自耗时 + 成对总耗时
  - 推理期间 GPU util / mem-util / power / SM clock 的峰值与均值

安全设计（不打扰在跑的 worker）：
  - VPP2：每次探测用唯一 `_vpp2_client_id`；adapter 按 client 隔离 virtual env 与观测历史
    （policy/VPP2/model.py `_bind_client` / `_virtual_env_idx`），不会污染 worker 的 history。
    不调用全局 `reset()`，只对该 client 调 `reset_client()`；结束再调一次释放 virtual env。
  - Pi_05：adapter 无 per-client 状态隔离，成对发 update_obs+get_action（窗口 ~ms 级），
    只在 Lead 授权的 6011 上短测；不调用 `reset()`。
  - 全程不 kill / 不重启任何 server。

用法（A100）：
  PYTHONPATH=/media/star/Work/Sim/projects/RoboDojo/XPolicyLab \
  /mnt/public/hhx/miniconda3/envs/vpp2/bin/python \
    /mnt/public/hhx/timing_value_rd/ops/latency_probe.py \
      --port 6025 --policy vpp2 --task stack_blocks --n 20 \
      --out /mnt/public/hhx/timing_value_rd/logs/latency_6025.json

  # 或用包装器：bash ops/run_latency_probe.sh 6025 vpp2 stack_blocks 20
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import uuid

import numpy as np

XPL_ROOT = "/media/star/Work/Sim/projects/RoboDojo/XPolicyLab"
if XPL_ROOT not in sys.path:
    sys.path.insert(0, XPL_ROOT)

from client_server.ws.model_client import WsModelClient  # noqa: E402

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
VPP2_CLIENT_ID_FIELD = "_vpp2_client_id"


# ---------------------------------------------------------------- stats utils
def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0}
    a = sorted(vals)

    def q(p):
        k = (len(a) - 1) * p
        lo = int(k)
        hi = min(lo + 1, len(a) - 1)
        return a[lo] + (a[hi] - a[lo]) * (k - lo)

    return {
        "n": len(a),
        "min": a[0],
        "p50": q(0.50),
        "p90": q(0.90),
        "max": a[-1],
        "mean": sum(a) / len(a),
    }


def fmt_stats(s, unit="ms"):
    if not s or s.get("n", 0) == 0:
        return "n/a"
    return (
        f"p50={s['p50']:.1f}{unit} p90={s['p90']:.1f}{unit} "
        f"max={s['max']:.1f}{unit} mean={s['mean']:.1f}{unit}"
    )


# ------------------------------------------------------------- websocket glue
class ProbeClient(WsModelClient):
    """WsModelClient + 原始 frame 访问（payload 里带服务端 latency_ms）。"""

    def call_frame(self, func_name, obs=None):
        """同 WsModelClient.call 的通用分支，但返回完整 Frame（保留 latency_ms）。"""
        response = self._run(
            self._client.call(
                func_name,
                obs,
                trial_id=self.trial_id,
                action_case_id=self.action_case_id,
                repeat_index=self.repeat_index,
                step=self._step,
            )
        )
        if func_name in {"get_action", "get_action_batch"}:
            self._step += 1
        return response


# ---------------------------------------------------------------- obs builder
def make_images(height, width, seed=0):
    """合成 3 路相机图（内容与耗时无关：VPP2 内部 resize 到固定尺寸，Pi_05 亦然）。"""
    rng = np.random.default_rng(seed)
    return {
        cam: rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        for cam in CAMERAS
    }


def make_obs(policy, task, images, client_id):
    vision = {cam: {"color": images[cam]} for cam in CAMERAS}
    instruction = task.replace("_", " ")
    if policy == "vpp2":
        # VPP2: action_type=ee, pose 7 维/臂 + 夹爪 1 维（pose_dim_info arm_dim=[7,7]）
        obs = {
            "vision": vision,
            "state": {
                "left_ee_pose": np.zeros(7, np.float32),
                "left_ee_joint_state": np.zeros(1, np.float32),
                "right_ee_pose": np.zeros(7, np.float32),
                "right_ee_joint_state": np.zeros(1, np.float32),
            },
            "task_instruction": instruction,
            "env_idx": 0,
            VPP2_CLIENT_ID_FIELD: client_id,
        }
        return obs
    if policy == "pi05":
        # Pi_05: action_type=joint, dual_x5 arm_dim=[6,6] + 夹爪 [1,1] → 打包 14 维
        return {
            "vision": vision,
            "state": {
                "left_arm_joint_state": np.zeros(6, np.float32),
                "left_ee_joint_state": np.zeros(1, np.float32),
                "right_arm_joint_state": np.zeros(6, np.float32),
                "right_ee_joint_state": np.zeros(1, np.float32),
            },
            "instruction": instruction,
            "env_idx": 0,
        }
    raise ValueError(f"unknown policy: {policy}")


# ---------------------------------------------------------------- gpu sampler
class GpuSampler(threading.Thread):
    def __init__(self, gpu: int, interval: float = 0.12):
        super().__init__(daemon=True, name="gpu-sampler")
        self.gpu = gpu
        self.interval = interval
        self.samples = []  # (util.gpu, util.mem, power.draw, clocks.sm)
        self._stopped = threading.Event()

    def run(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.sm",
            "--format=csv,noheader,nounits",
            "-i",
            str(self.gpu),
        ]
        while not self._stopped.is_set():
            try:
                out = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=10
                ).stdout.strip()
                if out:
                    vals = [float(x) for x in out.split(",")]
                    self.samples.append(tuple(vals))
            except Exception:
                pass
            self._stopped.wait(self.interval)

    def stop(self):
        self._stopped.set()


def gpu_summary(sampler):
    if not sampler or not sampler.samples:
        return {"n": 0}
    arr = np.asarray(sampler.samples, dtype=np.float64)
    return {
        "n": int(arr.shape[0]),
        "util_gpu_max": float(arr[:, 0].max()),
        "util_gpu_mean": float(arr[:, 0].mean()),
        "util_mem_max": float(arr[:, 1].max()),
        "util_mem_mean": float(arr[:, 1].mean()),
        "power_max_w": float(arr[:, 2].max()),
        "power_mean_w": float(arr[:, 2].mean()),
        "sm_clock_max_mhz": float(arr[:, 3].max()),
    }


def detect_gpu(port: int):
    """端口 → 监听 pid → CUDA app 的 GPU UUID → GPU index。失败返回 None。"""
    try:
        out = subprocess.run(
            ["ss", "-tlnpH"], capture_output=True, text=True, timeout=10
        ).stdout
    except Exception:
        return None
    pid = None
    for line in out.splitlines():
        # 形如: LISTEN 0 100 127.0.0.1:6025 0.0.0.0:* users:(("python",pid=1771576,fd=64))
        if re.search(r"127\.0\.0\.1:%d\b" % port, line):
            m = re.search(r"pid=(\d+)", line)
            if m:
                pid = m.group(1)
                break
    if pid is None:
        return None
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        gpus = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except Exception:
        return None
    uuid = None
    for line in apps.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[1] == pid:
            uuid = parts[0]
            break
    if uuid is None:
        return None
    for line in gpus.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[1] == uuid:
            return int(parts[0])
    return None


# ---------------------------------------------------------------------- probe
def summarize_result(result):
    """记录 action 返回值的类型/形状，确认推理真的跑了。"""
    try:
        if isinstance(result, dict):
            keys = list(result.keys())[:8]
            shapes = {}
            for k in keys:
                v = result[k]
                shapes[k] = list(np.shape(v)) if hasattr(v, "__len__") else None
            return {"type": "dict", "keys": keys, "shapes": shapes}
        if isinstance(result, (list, tuple)):
            first = result[0] if result else None
            if isinstance(first, dict):
                return {
                    "type": "list[dict]",
                    "len": len(result),
                    "keys": list(first.keys())[:8],
                }
            return {"type": type(result).__name__, "len": len(result)}
        return {"type": type(result).__name__}
    except Exception as exc:  # pragma: no cover - 诊断用
        return {"type": "uninspectable", "error": str(exc)}


def run_probe(args):
    client_id = f"a100probe:{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
    url = f"ws://{args.host}:{args.port}"
    gpu = args.gpu if args.gpu is not None else detect_gpu(args.port)

    print(f"[probe] {url} policy={args.policy} task={args.task} "
          f"n={args.n} warmup={args.warmup} gpu={gpu} client_id={client_id}")

    t_conn = time.perf_counter()
    client = ProbeClient(
        url=url,
        evaluation_id="a100latencyprobe",
        trial_id=f"probe-{client_id}",
        request_timeout_s=args.request_timeout_s,
        connect_timeout_s=15.0,
        max_connect_attempts=2,
        max_connect_seconds=60.0,
    )
    connect_ms = (time.perf_counter() - t_conn) * 1000.0

    images = make_images(args.height, args.width)
    obs = make_obs(args.policy, args.task, images, client_id)
    get_action_obs = {VPP2_CLIENT_ID_FIELD: client_id} if args.policy == "vpp2" else None
    label = {"vpp2": "VPP2", "pi05": "Pi_05"}[args.policy]
    samples = []
    sampler = None
    result_info = None
    try:
        if args.policy == "vpp2":
            # 只重置本 client 的 episode 状态（绝不动全局 reset，避免影响 worker）
            client.call_frame("reset_client", {VPP2_CLIENT_ID_FIELD: client_id})

        for _ in range(args.warmup):
            up = client.call_frame("update_obs", obs)
            ga = client.call_frame("get_action", get_action_obs)
            result_info = summarize_result(ga.payload.get("result"))
            warm_detail = (
                f"warmup update_obs={up.payload.get('latency_ms', float('nan')):.1f}ms "
                f"get_action={ga.payload.get('latency_ms', float('nan')):.1f}ms"
            )
            print(f"  {warm_detail} result={result_info.get('type')}")

        if gpu is not None:
            sampler = GpuSampler(gpu)
            sampler.start()

        t0_all = time.perf_counter()
        for i in range(args.n):
            t0 = time.perf_counter()
            up = client.call_frame("update_obs", obs)
            t1 = time.perf_counter()
            ga = client.call_frame("get_action", get_action_obs)
            t2 = time.perf_counter()
            result_info = summarize_result(ga.payload.get("result"))
            samples.append({
                "i": i,
                "update_obs_ms": float(up.payload.get("latency_ms", float("nan"))),
                "get_action_ms": float(ga.payload.get("latency_ms", float("nan"))),
                "update_wall_ms": (t1 - t0) * 1000.0,
                "get_wall_ms": (t2 - t1) * 1000.0,
                "pair_wall_ms": (t2 - t0) * 1000.0,
            })
        wall_s = time.perf_counter() - t0_all
    finally:
        if sampler is not None:
            sampler.stop()
            sampler.join(timeout=5)
        try:
            if args.policy == "vpp2":
                client.call_frame("reset_client", {VPP2_CLIENT_ID_FIELD: client_id})
        except Exception as exc:
            print(f"  [warn] cleanup reset_client failed: {exc}")
        try:
            client.close()
        except Exception:
            pass

    up_stats = stats([s["update_obs_ms"] for s in samples])
    ga_stats = stats([s["get_action_ms"] for s in samples])
    pair_stats = stats([s["pair_wall_ms"] for s in samples])
    get_wall_stats = stats([s["get_wall_ms"] for s in samples])
    gpu_stats = gpu_summary(sampler)

    print()
    print(f"=== {label} :{args.port}  gpu{gpu if gpu is not None else '?'}  "
          f"task={args.task}  n={len(samples)}  wall={wall_s:.1f}s ===")
    print(f"  update_obs (服务端)  {fmt_stats(up_stats)}")
    print(f"  get_action (服务端)  {fmt_stats(ga_stats)}   <-- 纯推理（一次 chunk）")
    print(f"  get_action (客户端 wall) {fmt_stats(get_wall_stats)}")
    print(f"  update+get (成对 wall)   {fmt_stats(pair_stats)}")
    if args.policy == "vpp2" and ga_stats.get("n"):
        sc = args.replan_steps
        print(f"  VPP2 单步推理 ≈ get_action/{sc}: "
              f"p50={ga_stats['p50']/sc:.1f}ms p90={ga_stats['p90']/sc:.1f}ms")
    if gpu_stats.get("n"):
        print(f"  GPU util: max={gpu_stats['util_gpu_max']:.0f}% "
              f"mean={gpu_stats['util_gpu_mean']:.0f}% | mem-util max="
              f"{gpu_stats['util_mem_max']:.0f}% | power max="
              f"{gpu_stats['power_max_w']:.0f}W | SM clk max="
              f"{gpu_stats['sm_clock_max_mhz']:.0f}MHz | samples={gpu_stats['n']}")
    else:
        print("  GPU util: n/a")
    if result_info:
        print(f"  action result: {result_info}")

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "url": url,
        "port": args.port,
        "policy": args.policy,
        "label": label,
        "task": args.task,
        "gpu": gpu,
        "n": len(samples),
        "warmup": args.warmup,
        "image_shape": [args.height, args.width, 3],
        "client_id": client_id,
        "connect_ms": connect_ms,
        "wall_s": wall_s,
        "samples": samples,
        "stats": {
            "update_obs_ms": up_stats,
            "get_action_ms": ga_stats,
            "get_action_client_wall_ms": get_wall_stats,
            "pair_wall_ms": pair_stats,
            "vpp2_per_step_ms": (
                {k: v / args.replan_steps for k, v in ga_stats.items() if isinstance(v, float)}
                if args.policy == "vpp2" else None
            ),
        },
        "gpu": gpu_stats,
        "action_result": result_info,
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        print(f"  saved -> {args.out}")
    return payload


def main():
    p = argparse.ArgumentParser(description="A100 local pure-inference latency probe")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--policy", choices=["vpp2", "pi05"], required=True)
    p.add_argument("--task", default="stack_blocks")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--replan-steps", type=int, default=24, help="VPP2 每次 get_action 产出的动作数")
    p.add_argument("--gpu", type=int, default=None, help="不填则自动从端口 pid 反查")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--request-timeout-s", type=float, default=900.0,
                   help="单次请求超时（wedge 诊断用 60）")
    p.add_argument("--out", default="")
    return run_probe(p.parse_args())


if __name__ == "__main__":
    sys.exit(0 if main() else 0)

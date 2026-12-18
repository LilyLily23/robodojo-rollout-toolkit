"""Shared env bootstrap for the objstate canary / probe scripts.

Mirrors exactly what ``timing_value_rd/farm_rollout.py`` and
``timing_value_rd/takeover_wallx.py`` do to build the RoboDojo eval env, so the
canary measures the *same* scene path as production.  Keep in sync with those
two scripts (env_cfg construction + process_config + zero-delay camera args).

Usage
-----
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)      # adds --headless etc.
    boot.add_args(parser)                          # adds --task/--selector/--layout
    args = parser.parse_args()
    app = boot.launch(args)
    env, keys = boot.build_env(args)
"""

from __future__ import annotations

import importlib
import os
import sys
import time
from datetime import datetime

ROOT = os.environ.get("RD_ROOT", "/media/star/Work/Sim/projects/RoboDojo")
TIMING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "XPolicyLab"), ROOT, TIMING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class NullModelClient:
    """Stand-in for the policy WS client: replay / record-only runs need none."""

    def call(self, func_name=None, obs=None, **kwargs):
        return None

    def infer(self, obs=None, **kwargs):
        return None


def add_args(parser):
    parser.add_argument("--task", required=True)
    parser.add_argument("--selector", type=int, default=0, help="Eval_Layout dir index")
    parser.add_argument("--layout", type=int, default=0, help="layout index inside the selector")
    parser.add_argument("--traj", default=None, help="farm traj.npz to replay")
    parser.add_argument("--out", default="/media/star/Work/Sim/timing_value_rd/_objstate_wip/out")


def _apply_kit_env_overrides(args):
    _rd_kit_args = os.environ.get("RD_KIT_ARGS", "").strip()
    if _rd_kit_args:
        args.kit_args = ((getattr(args, "kit_args", None) or "") + " " + _rd_kit_args).strip()


def launch(args):
    """Boot Kit (must be called after args are parsed, before isaac imports)."""
    import faulthandler
    _wd = int(os.environ.get("RD_BOOT_WATCHDOG_S", "0") or "0")
    if _wd > 0:  # stack watchdog: dump every thread's traceback so hangs are diagnosable
        faulthandler.dump_traceback_later(_wd, repeat=True)
    _apply_kit_env_overrides(args)
    os.chdir(ROOT)
    os.environ.setdefault("ROBODOJO_RUN_ID", "objstate_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    from isaaclab.app import AppLauncher

    add_zero_delay_kit_args(args)
    return AppLauncher(args).app


def build_env(args, policy_name="Pi_05", additional_info="objstate", seed=None,
              n_envs=1, device_id=0, null_client=True):
    """Build the EvalEnv exactly like farm_rollout/takeover_wallx do."""
    from env.global_configs import BENCHMARK, ROOT_DIR, ENV_CONFIG_PATH

    sys.path.insert(0, os.path.join(ROOT, "XPolicyLab"))
    sys.path.insert(0, ROOT)
    sys.path.insert(0, TIMING_DIR)

    task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    from utils.load_file import load_yaml
    from omegaconf import OmegaConf

    eval_seed = int(args.selector if seed is None else seed)
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "arx_x5.yml"))
    eval_cfg.update(
        dict(
            task_name=args.task, num_envs=n_envs, device_id=device_id, eval_batch=False,
            policy_name=policy_name, additional_info=additional_info, seed=eval_seed,
            physx_monitor_enabled=False, eval_num=1,
        )
    )
    port = int(os.environ.get("RD_OBJSTATE_SERVER_PORT", "6011"))
    deploy_cfg = dict(
        policy_name=policy_name, port=port, host="127.0.0.1", protocol="ws",
        policy_server_url=f"ws://127.0.0.1:{port}",
        evaluation_id=os.environ["ROBODOJO_RUN_ID"],
        trial_id=f"{args.task}-objstate", action_case_id=f"{args.task}_case", repeat_index=None,
    )
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
            "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
            "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
            "task_env": load_yaml(
                task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), args.task)
            ),
            "eval_cfg": eval_cfg,
            "deploy_cfg": deploy_cfg,
        }
    )
    OmegaConf.update(env_cfg, "sim.scene.num_envs", n_envs, force_add=True)
    OmegaConf.update(env_cfg, "camera.default_frequency",
                     eval_cfg["observation"].get("collect_freq", 25), force_add=True)
    env_cfg.sim.seed = [0]
    try:
        from utils.pipeline_utils import process_config as _process_config
        env_cfg, _task_eval_num = _process_config(env_cfg, task_name=args.task)
        print(f"[boot] task_config applied (eval_num={_task_eval_num})", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[boot] process_config unavailable/failed: {exc}", flush=True)

    import src.eval_client.eval_env as ee

    if null_client:
        # create_eval_env() constructs a WsModelClient eagerly, whose __init__
        # blocks retrying a policy server (180 x 30 s).  Replay / record-only /
        # restore-only runs need no server, so swap in a stub *before* the env
        # is built.
        class _NullWsClient:
            def __init__(self, *a, **kw):
                pass

            def call(self, func_name=None, obs=None, **kwargs):
                return None

            def infer(self, obs=None, **kwargs):
                return None

        ee.WsModelClient = _NullWsClient

    t0 = time.time()
    print(f"[boot] building env task={args.task} selector={eval_seed} ...", flush=True)
    if _app_singleton[0] is None:
        raise RuntimeError("boot.set_app(app) must be called after boot.launch()")
    env = ee.create_eval_env(env_cfg, _app_singleton[0])
    print(f"[boot] env built in {time.time() - t0:.0f}s", flush=True)
    if null_client:
        env.model_client = NullModelClient()
    rm = env.robot_manager
    robots = [r for r in rm.robot_list if r.type == "target"]
    keys = {
        "arm_keys": [rm.process_name(r.arm_name) for r in robots],
        "grip_keys": [rm.process_name(r.gripper_name) for r in robots],
        "robots": robots,
        "robot_manager": rm,
        "eval_cfg": eval_cfg,
        "deploy_cfg": deploy_cfg,
    }
    return env, keys


_app_singleton = [None]


def set_app(app):
    _app_singleton[0] = app


def load_traj_actions(path, arm_keys, grip_keys):
    """torch-free re-implementation of takeover_wallx.load_prefix (numpy)."""
    import numpy as np

    z = np.load(path)
    n = z[f"action_{arm_keys[0]}"].shape[0]
    acts = []
    for i in range(n):
        acts.append({k: z[f"action_{k}"][i].tolist() for k in list(arm_keys) + list(grip_keys)})
    return acts, z


def save_obs_frame(obs, path, cam="cam_head"):
    """Write the RGB colour image of `cam` to a lossless PNG (for the gate)."""
    import cv2
    import numpy as np

    vision = (obs or {}).get("vision") or {}
    data = vision.get(cam) or {}
    color = data.get("color")
    if color is None:
        raise KeyError(f"obs has no vision.{cam}.color (have {list(vision)})")
    img = np.asarray(color)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR))
    return img.shape

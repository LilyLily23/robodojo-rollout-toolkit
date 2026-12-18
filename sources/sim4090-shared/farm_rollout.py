#!/usr/bin/env python
"""TimingValue-RD farm rollout worker (S1 pilot + S2 failure-seed farm).

One Isaac process per (task, selector). Loops over layout indices, one episode
per layout: reset(layout_idx) -> VLA0 (policy server) rollout to episode end.
Per episode logs:
  episode.json  meta (success, final score, steps, score curve, wall)
  traj.npz      per-step replay anchor: actions sent to take_action (arm joint
                targets + gripper) plus realized joint state and EE pose
  rollout.mp4   streamed camera video
Episode = (task, selector, layout_idx); replay = resend logged actions
(G1 determinism verified bit-exact cross-process).

Known pitfalls honored: run_reward() after reset (spurious-success fix),
collect_freq kept at 25, EULA env var.
"""
import argparse
import faulthandler
import importlib
import json
import os
import sys
import time
from datetime import datetime

# hard watchdog: an Isaac/PhysX wedge under multi-worker contention must kill
# the process (wrapper script moves on; the layout is retried on a later pass,
# resume-aware) instead of burning a core forever. 1800s > longest legit
# episode (~10 min) under 3-worker load; env build takes <2 min.
faulthandler.dump_traceback_later(1800, repeat=True, exit=True)

ROOT = os.environ.get("RD_ROOT", "/media/star/Work/Sim/projects/RoboDojo")
sys.path.insert(0, os.path.join(ROOT, "XPolicyLab"))
sys.path.insert(0, ROOT)

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--selector", type=int, default=0, help="Eval_Layout dir 0/1/2")
parser.add_argument("--layouts", default="0-4", help="layout idx list e.g. 0-4 or 0,3,7")
parser.add_argument("--server", type=int, required=True, help="policy server port")
parser.add_argument("--out", default="/media/star/Work/Sim/timing_value_rd/farm")
parser.add_argument("--save-frames", action="store_true", help="also dump jpg frames every 25 steps")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

# Optional Kit overrides via env (e.g. pin the renderer/physics GPU on a node
# whose 8 GPUs are shared with other tenants; the x1pro "known good" launch
# script always pins these, RoboDojo historically did not):
#   RD_KIT_ARGS="--/renderer/activeGpu=1 --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false ..."
_rd_kit_args = os.environ.get("RD_KIT_ARGS", "").strip()
if _rd_kit_args:
    args.kit_args = ((getattr(args, "kit_args", None) or "") + " " + _rd_kit_args).strip()

if "-" in args.layouts:
    a, b = args.layouts.split("-")
    layouts = list(range(int(a), int(b) + 1))
else:
    layouts = [int(x) for x in args.layouts.split(",") if x != ""]

os.chdir(ROOT)
os.environ.setdefault("ROBODOJO_RUN_ID", "farm_" + datetime.now().strftime("%Y%m%d_%H%M%S"))

from env.global_configs import BENCHMARK, ROOT_DIR, ENV_CONFIG_PATH

task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

add_zero_delay_kit_args(args)
simulation_app = AppLauncher(args).app

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from obs_shrink import shrink_obs  # transport-level obs downscale (RD_OBS_SHRINK)
from omegaconf import OmegaConf

from utils.load_file import load_yaml

eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "arx_x5.yml"))
eval_cfg.update(
    dict(
        task_name=args.task, num_envs=1, device_id=0, eval_batch=False,
        policy_name="Pi_05", additional_info="farm", seed=args.selector,
        physx_monitor_enabled=False, eval_num=1,
    )
)

deploy_cfg = dict(
    policy_name="Pi_05", port=args.server, host="127.0.0.1", protocol="ws",
    policy_server_url=f"ws://127.0.0.1:{args.server}",
    evaluation_id=os.environ["ROBODOJO_RUN_ID"],
    trial_id=f"{args.task}-farm", action_case_id=f"{args.task}_case", repeat_index=None,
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
OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
OmegaConf.update(env_cfg, "camera.default_frequency", eval_cfg["observation"].get("collect_freq", 25), force_add=True)
env_cfg.sim.seed = [0]

# Apply per-task overrides from task config (support-arm robot configs etc.);
# same rationale as in takeover_rollout.py.
try:
    from utils.pipeline_utils import process_config as _process_config
    env_cfg, _task_eval_num = _process_config(env_cfg, task_name=args.task)
    print(f"[farm] task_config applied (eval_num={_task_eval_num})", flush=True)
except Exception as _pc_err:
    print(f"[farm] process_config unavailable/failed: {_pc_err}", flush=True)

import src.eval_client.eval_env as ee

# request-level timeout: a wedged WS call (lost tunnel stream) must fail the
# episode and move on instead of hanging until the process watchdog.
_OrigWsClient = ee.WsModelClient
class _TimedWsClient(_OrigWsClient):
    def __init__(self, **kw):
        kw.setdefault("request_timeout_s", 180)
        kw.setdefault("max_connect_attempts", 12)
        # Keepalive pings share the single SSH channel with the multi-MB obs
        # frames, so on a congested uplink (bufferbloat) a tiny ping can be
        # head-of-line blocked far beyond the default 20 s -> "keepalive ping
        # timeout" -> needless reconnect storm that resets the policy history.
        # A generous timeout plus a longer interval removes that failure mode;
        # genuinely dead tunnels are still caught by request_timeout_s=180.
        kw.setdefault("ws_ping_interval_s", 30.0)
        kw.setdefault("ws_ping_timeout_s", 300.0)
        super().__init__(**kw)
ee.WsModelClient = _TimedWsClient


print(f"[farm] building env task={args.task} selector={args.selector} ...", flush=True)
_t0 = time.time()
env = ee.create_eval_env(env_cfg, simulation_app)
print(f"[farm] env built in {time.time() - _t0:.0f}s", flush=True)
rm = env.robot_manager
robots = [r for r in rm.robot_list if r.type == "target"]

ARM_KEYS = [rm.process_name(r.arm_name) for r in robots]
GRIP_KEYS = [rm.process_name(r.gripper_name) for r in robots]
task_out = os.path.join(args.out, args.task, f"selector{args.selector}")
os.makedirs(task_out, exist_ok=True)

# resume support: skip layout dirs that already have episode.json
todo = [i for i in layouts if not os.path.exists(os.path.join(task_out, f"layout{i}", "episode.json"))]
print(f"[farm] {args.task}: {len(todo)}/{len(layouts)} layouts to run (resume-aware)", flush=True)


def cur_score(env):
    """Score in 0-100; run_eval pattern: call env.get_score() to populate, then
    read reward_manager.get_score()."""
    if hasattr(env, "get_score"):
        env.get_score()
        vals = env.reward_manager.get_score()
        if vals is not None:
            return float(vals[0])
    return None


def save_traj(path, acts, states, ees):
    n = len(acts)
    out = {}
    for j, k in enumerate(ARM_KEYS):
        out[f"action_{k}"] = np.array([a[k] for a in acts], dtype=np.float64) if n else np.zeros((0, 0))
        out[f"state_{k}"] = np.array([s[j] for s in states], dtype=np.float64) if n else np.zeros((0, 0))
    for j, k in enumerate(GRIP_KEYS):
        out[f"action_{k}"] = np.array([a[k] for a in acts], dtype=np.float64) if n else np.zeros((0, 0))
    for j, k in enumerate(ARM_KEYS):
        out[f"ee_{k}"] = np.array([e[j] for e in ees], dtype=np.float64) if n else np.zeros((0, 0))
    np.savez_compressed(path, **out)


# ---------------------------------------------------------------------------
# Optional rollout recorder for the DAgger-trigger study (RD_FARM_RECORD=1).
# Writes, per episode: record/obs/q{k}_{cam}.jpg (3 cams, downscaled) at every
# pi0 query + record/chunks.npz with the full 16-dim action chunks, query steps
# and chunk ages. Disabled by default -> identical to the original farm output.
# ---------------------------------------------------------------------------
RECORD = os.environ.get("RD_FARM_RECORD", "0").strip().lower() not in ("", "0", "false", "no")
# Optional local media root: the shared yrfs is nearly full, so mp4 videos and the
# per-query obs record go to a node-local disk while small metadata (episode.json /
# traj.npz) stays in --out (shared) for cross-node coordination.
MEDIA_ROOT = os.environ.get("RD_MEDIA_ROOT", "").strip()


def media_dir_for(ep_dir):
    """Map a shared ep_dir to its node-local media dir (same relative layout)."""
    if not MEDIA_ROOT:
        return ep_dir
    rel = os.path.relpath(ep_dir, args.out)
    out = os.path.join(MEDIA_ROOT, rel)
    os.makedirs(out, exist_ok=True)
    return out
ACT_KEYS_ALL = list(ARM_KEYS) + list(GRIP_KEYS)


def _chunk_row(action):
    row = []
    for k in ACT_KEYS_ALL:
        row.extend(list(map(float, np.atleast_1d(np.asarray(action[k], dtype=np.float64)))))
    return row


def _save_obs_jpgs(rec_dir, q, obs):
    os.makedirs(rec_dir, exist_ok=True)
    try:
        import cv2
        vision = (obs or {}).get("vision") or {}
        for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            cam_data = vision.get(cam) or {}
            color = cam_data.get("color")
            if color is None:
                continue
            img = np.asarray(color)
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            h, w = img.shape[:2]
            if w > 320:
                img = cv2.resize(img, (320, int(h * 320 / w)), interpolation=cv2.INTER_AREA)
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(rec_dir, f"q{q:04d}_{cam}.jpg"), bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
    except Exception as e:
        print(f"[farm] obs record failed: {e}", flush=True)


for li in todo:
    ep_dir = os.path.join(task_out, f"layout{li}")
    os.makedirs(ep_dir, exist_ok=True)
    t0 = time.time()
    try:
        env.reset(seed=[li])
        mc = env.model_client
        # RewardManager spurious-success fix: populate check_list before rollout
        if hasattr(env, "run_reward"):
            env.run_reward()
    except Exception as e:
        print(f"[farm] layout{li} reset failed: {e}", flush=True)
        continue

    acts, states, ees, score_curve = [], [], [], []
    med_dir = media_dir_for(ep_dir)
    rec_dir = os.path.join(med_dir, "record") if RECORD else None
    rec_chunks, rec_qsteps, rec_ages, rec_score = [], [], [], []
    query_idx = 0
    step = 0
    try:
        while not env.is_episode_end() and step < 1200:
            obs = shrink_obs(env.get_obs())
            if RECORD:
                _save_obs_jpgs(os.path.join(rec_dir, "obs"), query_idx, obs)
            mc.call(func_name="update_obs", obs=obs)
            actions = mc.call(func_name="get_action")
            if RECORD:
                rec_chunks.append([_chunk_row(a) for a in actions])
                rec_qsteps.append(step)
                rec_ages.append(0)
                rec_score.append(cur_score(env) if step % 5 == 0 else None)
            query_idx += 1
            for action in actions:
                env.take_action(action)
                # replay anchor: exactly what was sent
                acts.append({k: list(map(float, np.atleast_1d(action[k]))) for k in ARM_KEYS + GRIP_KEYS})
                states.append([np.asarray(rm.get_joint(r)[0], dtype=np.float64).tolist() for r in robots])
                ees.append(
                    [
                        np.asarray(rm.get_real_endpose(r, env_idx_list=[0], is_relative=False)[0], dtype=np.float64).tolist()
                        for r in robots
                    ]
                )
                step += 1
                if step % 25 == 0:
                    score_curve.append([step, cur_score(env)])
                if env.is_episode_end():
                    break
                obs = shrink_obs(env.get_obs())
                mc.call(func_name="update_obs", obs=obs)
        final_score = cur_score(env)
        ep = {
            "task": args.task, "selector": args.selector, "layout": li,
            "success": bool(env.success[0]), "episode_end": bool(env.end_flag[0]),
            "steps": int(env.take_action_cnt[0]), "final_score": float(final_score) if final_score is not None else None,
            "score_curve": score_curve, "wall_s": round(time.time() - t0, 1),
            "server_port": args.server,
        }
        with open(os.path.join(ep_dir, "episode.json"), "w") as f:
            json.dump(ep, f, indent=2)
        save_traj(os.path.join(ep_dir, "traj.npz"), acts, states, ees)
        if RECORD and rec_chunks:
            np.savez_compressed(
                os.path.join(rec_dir, "chunks.npz"),
                chunks=np.asarray(rec_chunks, dtype=np.float64),
                query_step=np.asarray(rec_qsteps, dtype=np.int64),
                chunk_age=np.asarray(rec_ages, dtype=np.int64),
                score=np.asarray([np.nan if v is None else v for v in rec_score], dtype=np.float64),
            )
        try:
            if os.path.abspath(med_dir) == os.path.abspath(ep_dir):
                env.save_video(0, os.path.join(med_dir, "rollout.mp4"), "success" if ep["success"] else "fail")
            else:
                # save on the meta filesystem first (EXDEV-safe), then move to local disk
                import glob as _glob
                import shutil as _shutil
                _base = os.path.join(ep_dir, "rollout.mp4")
                env.save_video(0, _base, "success" if ep["success"] else "fail")
                for _f in _glob.glob(_base[:-4] + "_cam_*.mp4"):
                    _dst = os.path.join(med_dir, os.path.basename(_f))
                    try:
                        _shutil.move(_f, _dst)
                    except Exception as _e:
                        print(f"[farm] video move failed {_f} -> {_dst}: {_e}", flush=True)
        except Exception as e:
            print(f"[farm] layout{li} save_video failed: {e}", flush=True)
        print(f"[farm] layout{li}: success={ep['success']} steps={ep['steps']} score={ep['final_score']} wall={ep['wall_s']}s", flush=True)
    except Exception as e:
        print(f"[farm] layout{li} rollout error: {e}", flush=True)
        import traceback
        traceback.print_exc()

try:
    env.close()
except Exception:
    pass
simulation_app.close()
print(f"[farm] {args.task} done: {len(todo)} episodes", flush=True)

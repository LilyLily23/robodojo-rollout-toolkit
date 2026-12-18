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
# Local single-group farm overrides this to ~90 min (fewer restart gaps, no
# episode lost every 30 min); the supervisor still catches wedges by watching
# episode-file progress.
_WATCHDOG_S = int(os.environ.get("RD_FARM_WATCHDOG_S", "1800"))
faulthandler.dump_traceback_later(_WATCHDOG_S, repeat=True, exit=True)

# Clean periodic process refresh: a long-lived Isaac process slows down over
# time (~2 min/episode -> 4 min after 25 min uptime on the local 4090), so the
# local farm exits *between episodes* after RD_FARM_MAX_UPTIME_S and lets the
# supervisor start a fresh process (no episode is lost, unlike the watchdog).
_PROC_T0 = time.time()
_MAX_UPTIME_S = int(os.environ.get("RD_FARM_MAX_UPTIME_S", "0") or "0")
# per-worker GPU watchdog: with 3 workers sharing one 4090 a worker that grows
# past RD_FARM_MAX_GPU_MB is restarted by itself after its current episode (the
# pool restarts it) instead of waiting for the group's clean-refresh slot.
_MAX_GPU_MB = int(os.environ.get("RD_FARM_MAX_GPU_MB", "0") or "0")


def _own_gpu_mem_mb():
    try:
        import subprocess
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"], text=True)
        me = os.getpid()
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == me:
                return int(parts[1])
    except Exception:
        return None
    return None

ROOT = os.environ.get("RD_ROOT", "/media/star/Work/Sim/projects/RoboDojo")
# Optional round tag: output task dir becomes "<task>_<tag>" so FLORA ids derived
# from path look like "<task>_r10_s0_l5" (driver regex _s(\d+)_l(\d+)$ still parses).
OUT_TASK_TAG = os.environ.get("RD_OUT_TASK_TAG", "").strip()
sys.path.insert(0, os.path.join(ROOT, "XPolicyLab"))
sys.path.insert(0, ROOT)

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--selector", type=int, default=0, help="Eval_Layout dir 0/1/2")
parser.add_argument("--layouts", default="0-4", help="layout idx list e.g. 0-4 or 0,3,7")
parser.add_argument("--server", type=int, required=True, help="policy server port")
parser.add_argument("--out", default="/media/star/Work/Sim/timing_value_rd/farm")
parser.add_argument("--save-frames", action="store_true", help="also dump jpg frames every 25 steps")
# ---- object-state recording (takeover without replay) -------------------
# Writes `<ep>/objstate.npz` next to traj.npz: every object's full physics
# state per step, so a takeover can teleport the scene instead of replaying the
# prefix against a re-instantiated (randomised, re-settled) scene.
parser.add_argument("--objstate", action="store_true",
                    help="record per-step object state to objstate.npz")
parser.add_argument("--objstate-every", type=int, default=1,
                    help="record every N env steps (default: every step)")
parser.add_argument("--objstate-particles-every", type=int, default=1,
                    help="record fluid particle positions every N recorded steps")
parser.add_argument("--objstate-steps", default="",
                    help="comma list: only record these exact steps (e.g. the takeover grid "
                         "'180,270,360,450'). Empty = record according to --objstate-every. "
                         "Use this for production runs to keep objstate.npz small.")
parser.add_argument("--snap-steps", default="",
                    help="comma list of steps to dump lossless cam_head PNGs (canary gate)")
parser.add_argument("--replay-traj", default=None,
                    help="offline mode: replay this traj.npz's logged actions instead of "
                         "querying the policy server (bit-exact replay, no VLA server needed)")
parser.add_argument("--step-hook", help="local Python file supplying make_step_hook(layout, path)")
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

import objstate as _objstate  # per-step object-state recording (--objstate)
try:  # authoritative task verdict (never the fake `success` flag)
    import real_verdict as _rv
except Exception as _rv_e:  # noqa: BLE001
    _rv = None
    print(f"[farm] real_verdict unavailable: {_rv_e}", flush=True)

_VERDICT_CACHE = {}


def real_verdict_read(env):
    """Read the real verdict ONCE (get_reward(final_check=True) pops)."""
    if "v" in _VERDICT_CACHE:
        return _VERDICT_CACHE["v"]
    v = None
    if _rv is not None:
        try:
            v = _rv.read(env)
        except Exception as e:  # noqa: BLE001
            v = {"verdict": "error", "reason": f"{type(e).__name__}: {e}"}
    _VERDICT_CACHE["v"] = v
    return v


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
    def infer(self, obs):
        """Atomic update_obs + get_action in ONE server request.

        The server's INFER handler holds its model lock across the whole
        update_obs -> get_action sequence, so several environment workers can
        share one policy server without the global `observation_window` being
        overwritten by another worker in between (which is what the two
        separate CALL requests allow). Enabled via RD_USE_INFER=1.
        """
        frame = self._run(self._client.infer(obs))
        payload = getattr(frame, "payload", None) or {}
        if isinstance(payload, dict):
            return payload.get("actions")
        return payload

ee.WsModelClient = _TimedWsClient

# --replay-traj: no policy server. create_eval_env() builds a WsModelClient
# eagerly (its __init__ blocks retrying the server), so swap the class out
# BEFORE the env is built, not just the instance afterwards.
REPLAY_MODE = bool(getattr(args, "replay_traj", None))
if REPLAY_MODE:
    class _NullWsClient:
        def __init__(self, *a, **kw):
            pass

        def call(self, func_name=None, obs=None, **kwargs):
            return None

        def infer(self, obs=None, **kwargs):
            return None

    ee.WsModelClient = _NullWsClient
    print("[farm] replay mode: policy server replaced by a null stub", flush=True)


USE_INFER = os.environ.get("RD_USE_INFER", "0") == "1"
print("[farm] atomic infer=%s (RD_USE_INFER)" % ("on" if USE_INFER else "off"), flush=True)

print(f"[farm] building env task={args.task} selector={args.selector} ...", flush=True)
_t0 = time.time()
env = ee.create_eval_env(env_cfg, simulation_app)
print(f"[farm] env built in {time.time() - _t0:.0f}s", flush=True)
rm = env.robot_manager
robots = [r for r in rm.robot_list if r.type == "target"]

ARM_KEYS = [rm.process_name(r.arm_name) for r in robots]
GRIP_KEYS = [rm.process_name(r.gripper_name) for r in robots]
task_dir = args.task + (f"_{OUT_TASK_TAG}" if OUT_TASK_TAG else "")
task_out = os.path.join(args.out, task_dir, f"selector{args.selector}")
os.makedirs(task_out, exist_ok=True)

# resume support: skip layout dirs that already have episode.json.
# A layout whose scene fails to load ("All scene Unstable Error!") never writes
# episode.json, so it would be retried on every resume pass and could stall a
# step forever. Retries are transient-friendly (layout3 failed once, then
# succeeded), but after RD_UNSTABLE_SKIP_N hard failures mark it done.
UNSTABLE_SKIP_N = int(os.environ.get("RD_UNSTABLE_SKIP_N", "3"))


def _unstable_fails(i):
    try:
        with open(os.path.join(task_out, f"layout{i}", "UNSTABLE_FAILS")) as f:
            return int((f.read() or "0").strip())
    except Exception:
        return 0


def _layout_done(i):
    # never-idle r2 redo passes set RD_FARM_FORCE_RERUN=1: same layout, new
    # trajectory -> consistent meta/media overwrite inside the SEPARATE r2 tree.
    if os.environ.get("RD_FARM_FORCE_RERUN", "") not in ("", "0", "false", "no", "False"):
        return False
    d = os.path.join(task_out, f"layout{i}")
    return os.path.exists(os.path.join(d, "episode.json")) or _unstable_fails(i) >= UNSTABLE_SKIP_N


todo = [i for i in layouts if not _layout_done(i)]
_skipped = [i for i in layouts if not os.path.exists(os.path.join(task_out, f"layout{i}", "episode.json")) and _unstable_fails(i) >= UNSTABLE_SKIP_N]
print(f"[farm] {args.task}: {len(todo)}/{len(layouts)} layouts to run (resume-aware, unstable-skipped={_skipped})", flush=True)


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


def _save_obs_png(path, obs, cam="cam_head"):
    """Dump the full-resolution cam_head frame losslessly (canary gate reference)."""
    try:
        import cv2
        color = ((obs or {}).get("vision", {}).get(cam) or {}).get("color")
        if color is None:
            return False
        img = np.asarray(color)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        cv2.imwrite(path, cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR))
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[farm] png dump failed {path}: {e}", flush=True)
        return False


def load_replay_actions(path):
    """`--replay-traj`: rebuild the per-step action dicts exactly like save_traj wrote them."""
    z = np.load(path)
    n = z[f"action_{ARM_KEYS[0]}"].shape[0]
    out = []
    for i in range(n):
        out.append({k: z[f"action_{k}"][i].tolist() for k in ARM_KEYS + GRIP_KEYS})
    return out


def load_step_hook(path):
    import runpy

    return runpy.run_path(os.path.abspath(path))["make_step_hook"]


class _NullModelClient:
    """Replay mode needs no policy server (reset() still calls model_client.reset)."""

    def call(self, func_name=None, obs=None, **kwargs):
        return None

    def infer(self, obs=None, **kwargs):
        return None


# ---- --objstate / --replay-traj switches ---------------------------------
OBJSTATE = bool(args.objstate) or os.environ.get(
    "RD_OBJSTATE", "0").strip().lower() not in ("", "0", "false", "no")
replay_acts = load_replay_actions(args.replay_traj) if args.replay_traj else None
hook_factory = load_step_hook(args.step_hook) if args.step_hook else None
if hook_factory and (not OBJSTATE or args.objstate_every != 1 or args.objstate_steps):
    raise ValueError("--step-hook requires continuous --objstate capture")
if replay_acts is not None:
    print(f"[farm] replay mode: {len(replay_acts)} logged actions from {args.replay_traj} "
          f"(no policy server)", flush=True)
    env.model_client = _NullModelClient()


for li in todo:
    ep_dir = os.path.join(task_out, f"layout{li}")
    os.makedirs(ep_dir, exist_ok=True)
    step_hook = hook_factory(li, ep_dir) if hook_factory else None
    t0 = time.time()
    try:
        env.reset(seed=[li])
        mc = env.model_client
        # RewardManager spurious-success fix: populate check_list before rollout
        _VERDICT_CACHE.clear()
        if _rv is not None:
            try:
                _rv.arm(env)
            except Exception as _ae:  # noqa: BLE001
                print(f"[farm] real_verdict arm failed: {_ae}", flush=True)
                if hasattr(env, "run_reward"):
                    env.run_reward()
        elif hasattr(env, "run_reward"):
            env.run_reward()
    except Exception as e:
        print(f"[farm] layout{li} reset failed: {e}", flush=True)
        if "nstable" in str(e):  # "All scene Unstable Error!" -> count for skip
            n = _unstable_fails(li) + 1
            try:
                with open(os.path.join(ep_dir, "UNSTABLE_FAILS"), "w") as f:
                    f.write(str(n))
            except Exception:
                pass
            print(f"[farm] layout{li} unstable reset fail #{n}/{UNSTABLE_SKIP_N}", flush=True)
        continue

    acts, states, ees, score_curve = [], [], [], []
    med_dir = media_dir_for(ep_dir)
    rec_dir = os.path.join(med_dir, "record") if RECORD else None
    rec_chunks, rec_qsteps, rec_ages, rec_score = [], [], [], []
    # ---- object-state recorder (--objstate) --------------------------------
    obj_rec = None
    obj_ms = []
    if OBJSTATE:
        # every arm (target + scripted support arms such as make_kong's franka):
        # the restored scene must match the rollout completely
        _all_arms = [r for r in rm.robot_list if getattr(r, "robot_type", None) == "arm"]
        obj_rec = _objstate.ObjStateRecorder(
            env.scene_manager, env_idx=0, robot_manager=rm, robots=_all_arms,
            particle_every=args.objstate_particles_every, env=env,
        )
        print(
            f"[farm] objstate: {len(obj_rec.posed)} posed (rigid+dynamic, "
            f"{len(obj_rec.index['rigid'])} rigid) / {len(obj_rec.art)} articulation / "
            f"{len(obj_rec.garment)} garment / {len(obj_rec.fluid)} fluid / "
            f"{len(obj_rec.robot_names)} robot, every {args.objstate_every} step(s)",
            flush=True,
        )
    snap_set = {int(x) for x in str(args.snap_steps).split(",") if str(x).strip()}
    obj_steps = {int(x) for x in str(args.objstate_steps).split(",") if str(x).strip()}
    query_idx = 0
    step = 0
    hook_done = False
    try:
        while not hook_done and not env.is_episode_end() and step < 1200:
            _obs_raw = env.get_obs()
            obs = shrink_obs(_obs_raw)
            if RECORD:
                _save_obs_jpgs(rec_dir, query_idx, obs)
            if snap_set and step in snap_set:
                _save_obs_png(os.path.join(ep_dir, f"frame_step{step:04d}_ref.png"), _obs_raw)
            if replay_acts is not None:
                if step >= len(replay_acts):
                    break
                actions = [replay_acts[step]]
            elif USE_INFER:
                actions = mc.infer(obs)
            else:
                mc.call(func_name="update_obs", obs=obs)
                actions = mc.call(func_name="get_action")
            if RECORD:
                rec_chunks.append([_chunk_row(a) for a in actions])
                rec_qsteps.append(step)
                rec_ages.append(0)
                rec_score.append(cur_score(env) if step % 5 == 0 else None)
            query_idx += 1
            for action in actions:
                if step_hook:
                    action = step_hook.before_action(step + 1, action)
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
                _rec_this = (step in obj_steps) if obj_steps else (
                    step % max(1, args.objstate_every) == 0)
                if obj_rec is not None and _rec_this:
                    _tc = time.perf_counter()
                    obj_rec.capture(step)
                    obj_ms.append((time.perf_counter() - _tc) * 1000.0)
                if step % 25 == 0:
                    score_curve.append([step, cur_score(env)])
                if step_hook:
                    hook_done = step_hook.after_action(step, obj_rec, action, states[-1], ARM_KEYS)
                if env.is_episode_end():
                    break
                _obs_raw = env.get_obs()
                if hook_done:
                    break
                obs = shrink_obs(_obs_raw)
                if snap_set and step in snap_set:
                    _save_obs_png(os.path.join(ep_dir, f"frame_step{step:04d}_ref.png"), _obs_raw)
                if not USE_INFER:
                    mc.call(func_name="update_obs", obs=obs)
        final_score = cur_score(env)
        ep = {
            "task": args.task, "selector": args.selector, "layout": li,
            "success": bool(env.success[0]), "episode_end": bool(env.end_flag[0]),
            "steps": int(env.take_action_cnt[0]), "final_score": float(final_score) if final_score is not None else None,
            "score_curve": score_curve, "wall_s": round(time.time() - t0, 1),
            "server_port": args.server,
            "real_verdict": real_verdict_read(env),
        }
        if step_hook:
            ep["step_hook"] = step_hook.report()
        with open(os.path.join(ep_dir, "episode.json"), "w") as f:
            json.dump(ep, f, indent=2)
        save_traj(os.path.join(ep_dir, "traj.npz"), acts, states, ees)
        # ---- object state (takeover without replay) ------------------------
        if obj_rec is not None and obj_rec.steps:
            _size = obj_rec.save(
                os.path.join(ep_dir, "objstate.npz"),
                meta={
                    "task": args.task, "selector": args.selector, "layout": li,
                    "replay_traj": args.replay_traj,
                    "record_every": int(args.objstate_every),
                    "objstate_steps": sorted(obj_steps) if obj_steps else None,
                    "robot_keys": list(ARM_KEYS) + list(GRIP_KEYS),
                },
            )
            if obj_ms:
                print(f"[farm] objstate layout{li}: capture mean={np.mean(obj_ms):.2f}ms "
                      f"p95={np.percentile(obj_ms, 95):.2f}ms max={np.max(obj_ms):.2f}ms "
                      f"n={len(obj_ms)} size={_size/1e6:.2f}MB", flush=True)
        final_score = cur_score(env)
        ep = {
            "task": args.task, "selector": args.selector, "layout": li,
            "success": bool(env.success[0]), "episode_end": bool(env.end_flag[0]),
            "steps": int(env.take_action_cnt[0]), "final_score": float(final_score) if final_score is not None else None,
            "score_curve": score_curve, "wall_s": round(time.time() - t0, 1),
            "server_port": args.server,
            "real_verdict": real_verdict_read(env),
        }
        if step_hook:
            ep["step_hook"] = step_hook.report()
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
        if _MAX_UPTIME_S and time.time() - _PROC_T0 > _MAX_UPTIME_S:
            print(f"[farm] clean uptime refresh: {int(time.time() - _PROC_T0)}s >= "
                  f"{_MAX_UPTIME_S}s -> exit for a fresh process", flush=True)
            os._exit(0)
        if _MAX_GPU_MB:
            _gm = _own_gpu_mem_mb()
            if _gm and _gm > _MAX_GPU_MB:
                print(f"[farm] gpu watchdog: own gpu mem {_gm}MiB > {_MAX_GPU_MB}MiB "
                      f"-> clean exit for a fresh process", flush=True)
                os._exit(0)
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

#!/usr/bin/env python
"""TimingValue-RD WallX expert rollout (t=0 or 0.5L takeover) -- single or BATCH.

Replay a logged VLA0 failure prefix (farm traj.npz, exact actions, G1
determinism verified bit-exact), then hand over to the expert policy server at
step floor(T * L_task) and roll to episode end.

Two modes:
  single (default): one cell, exactly as before (`--selector/--layout/--t/--traj`)
  batch (`--cells-file FILE`): one Isaac app/env is built ONCE and then reused
    for every cell in FILE (one `task selector layout t traj` row per line).
    This removes the 40-60 s Kit/env build that used to dominate the fixed cost
    of every single cell (+~20 % throughput). Per-cell artefacts are identical
    to single mode; cells are claimed/released on disk so a crashed or killed
    batch never leaves a hybrid cell, and a dead owner's claim is recovered by
    the next process (same rule as run_tcurve.sh).

env.model_client IS the expert client (deploy_cfg points at the expert port);
the VLA0 prefix needs no server because replay is pure action resend.

Records: success, score_at_T (progress at handover), replay-consistency check
(realized joint state at switch vs the farmed prefix's logged state), full
traj (prefix + expert suffix), video.
"""
import argparse
import faulthandler
import importlib
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

# expert suffix can be slow (agent planning); per-process hard cap handled by
# the caller's `timeout`; the per-request WS timeout is below.
faulthandler.dump_traceback_later(240, repeat=True, exit=False)

import real_verdict as real_verdict_mod  # noqa: E402  (the real task verdict)

ROOT = os.environ.get("RD_ROOT", "/media/star/Work/Sim/projects/RoboDojo")
sys.path.insert(0, os.path.join(ROOT, "XPolicyLab"))
sys.path.insert(0, ROOT)

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--selector", type=int, default=0)
parser.add_argument("--layout", type=int, default=0)
parser.add_argument("--traj", default=None, help="farm traj.npz of the failed rollout")
parser.add_argument("--t", type=float, default=0.0, help="takeover fraction 0..1 of L_task")
parser.add_argument("--L", type=int, required=True, help="task nominal episode length (step cap)")
parser.add_argument("--server", type=int, required=True, help="EXPERT policy server port")
parser.add_argument("--attempt", type=int, default=1)
parser.add_argument("--out", default="/media/star/Work/Sim/timing_value_rd/takeover")
parser.add_argument("--cells-file", default=None,
                    help="batch mode: file with rows 'selector layout t traj' (task fixed by --task)")
parser.add_argument("--max-cells", type=int, default=0,
                    help="batch mode: stop after N cells (0 = whole file)")
parser.add_argument("--claim", action="store_true",
                    help="batch mode: claim/release each cell on disk (mkdir .claim) and skip "
                         "cells whose live owner exists; stale dead-owner claims are reclaimed "
                         "and their leftover attempt files cleaned")
# ---- takeover mode (2026-11-13: replay is the default) -------------------
# replay  (default): resend the logged prefix actions into the freshly reset
#         scene, then hand over to the expert.  This is the mode the historical
#         431-success delivery_20261107 and the b3 smoke used.
# restore (opt-in): teleport objects + robot from objstate.npz, no prefix resend.
#         Kept for diagnosis only: it hands the expert a single frozen frame, so
#         KFMem (capacity 22 / stride 48) has no motion history, and rigid poses
#         carry no velocities/contact state.  Measured 0/11 on build_tower.
# In replay mode the per-cell `objstate` / `restore_step` columns of a cells file
# are IGNORED (the prefix comes from `traj`), so one 7-column cells file drives
# both modes.
parser.add_argument("--mode", choices=("replay", "restore"), default="restore",
                    help="replay (default) = resend the prefix actions from --traj; "
                         "restore = objstate teleport (no prefix replay)")
# ---- object-state restore mode (takeover without replay) -----------------
# New mode: instead of replaying the logged prefix into a re-instantiated
# (randomised, re-settled) scene, teleport every object + the robot to the exact
# state recorded by `farm_rollout.py --objstate`, then hand over to the expert.
# The prefix actions are NOT resent (that is the whole point: replay cannot
# reproduce object poses because the scene is re-instantiated on reset).
parser.add_argument("--restore-objstate", default=None,
                    help="path to objstate.npz (recorded by farm_rollout.py --objstate); "
                         "enables restore mode (prefix replay is skipped)")
parser.add_argument("--restore-step", type=int, default=None,
                    help="takeover step recorded in objstate.npz (= switch_step = round(t*L))")
parser.add_argument("--restore-settle", type=int, default=0,
                    help="physics steps after the teleport before expert inference (default 0: the "
                         "restored state is already a legal rollout state, and suffix frame 0 must "
                         "stay aligned with the rollout's switch frame)")
parser.add_argument("--restore-skip", default="",
                    help="comma list of object types NOT to restore (e.g. 'garment,fluid'). "
                         "Default: restore everything recorded. Cloth restore is verified to work "
                         "on this build (fold_clothes canary 0.09%% strong-diff vs 2.60%% replay), "
                         "so only use this for debugging.")
parser.add_argument("--rerender", action="store_true",
                    help="§417 mode: after restore+anchor-replay+warm-to-convergence, "
                         "replay the recorded suffix actions from --rerender-suffix-npz "
                         "instead of running the expert policy (no policy server needed)")
parser.add_argument("--rerender-manifest", default=None,
                    help="JSON list of {policy,pass,task,selector,layout,t,attempt,npz,objstate} "
                         "for the cells being re-rendered")
parser.add_argument("--estimate-fluid-velocity", action="store_true",
                    help="In offline rerenders, estimate anchor velocities from the previous fluid sample")
parser.add_argument("--refresh-surface", action="store_true",
                    help="Advance one action-free 4 ms physics substep after the anchor replay so "
                         "PhysX rebuilds the fluid Isosurface mesh that the renderer caches")
parser.add_argument("--no-obs", action="store_true",
                    help="Verdict-only replay without reading camera observations: the task "
                         "predicates read simulation state (particles, garment landmarks, "
                         "joints), not pixels, so this skips the per-step 3-camera render. "
                         "Implies --verdict-only; verified against the videos-on 2x2")
parser.add_argument("--verdict-only", action="store_true",
                    help="Replay for the real RoboDojo verdict only: skip the final mp4 "
                         "encode (the per-step frames are still streamed, so the physics "
                         "and the rendered observations are unchanged). The verdict is "
                         "written to rerender.json either way")
parser.add_argument("--rerender-attempt", type=int, default=None,
                    help="only run this attempt number (the successful one)")
parser.add_argument("--rerender-suffix-npz", default=None,
                    help="single-cell mode: suffix npz to replay")
parser.add_argument("--rerender-objstate", default=None,
                    help="single-cell mode: objstate.npz of this cell (gate reference)")
parser.add_argument("--rerender-gate-offset", type=int, default=0,
                    help="frame offset into the rollout video for the frame-0 gate")
parser.add_argument("--restore-warmup", type=int, default=8,
                    help="render-only passes after the teleport so the denoiser/TAA history "
                         "converges on the restored scene (no physics is advanced). The rollout "
                         "frame comes from a steady render stream, so without this the first "
                         "suffix frame keeps a temporal ghost of the pre-teleport scene.")
# ---- approach A: physical re-warm before the handover ---------------------
# A teleport restores poses + velocities exactly but cannot restore a PhysX
# contact (which finger touches the block, with what penetration, with what
# solver warm-start).  On build_tower s0 l0 step 307 the carried block is
# slipping at 0.43 m/s, so a teleport at 307 hands the expert a scene that is
# one solver iteration away from a different outcome.  Approach A restores at an
# earlier, quasi-static step A and resends the recorded actions A..T-1 so real
# physics (and the real renderer) rebuild the last few hundred milliseconds;
# the expert still takes over at exactly T.
parser.add_argument("--restore-pre", type=int, default=16,
                    help="how far before the switch step to look for the restore "
                         "anchor (approach A). 0 = old behaviour: restore exactly at "
                         "the switch step and replay nothing.")
parser.add_argument("--restore-anchor-mode", choices=("static", "fixed"), default="static",
                    help="static (default): walk back from T-pre to the first step whose "
                         "recorded objects are quasi-static, so the teleport reproduces "
                         "the contact geometry; fixed: anchor = T-pre.")
parser.add_argument("--restore-vel-thr", type=float, default=0.02,
                    help="quasi-static threshold on object LINEAR speed (m/s)")
parser.add_argument("--restore-ang-thr", type=float, default=0.15,
                    help="quasi-static threshold on object ANGULAR speed (rad/s); a "
                         "resting block still carries ~0.074 rad/s of solver jitter")
parser.add_argument("--restore-max-lookback", type=int, default=64,
                    help="how far back `static` may walk before falling back to the "
                         "calmest step it saw")
parser.add_argument("--dump-obs-json", default=None,
                    help="write the observation state/EE at the switch step to this JSON "
                         "(diagnostic: compares restore-mode proprio against replay-mode) ")
parser.add_argument("--dump-frames", default=None,
                    help="directory for lossless cam_head PNG dumps of the restore phases "
                         "(gate input: restored / settled frames)")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.rerender and os.environ.get('RD_REPAIR_MATERIAL_ROOT'):
    from seed_materials import seed_for_campaign
    seed_for_campaign(os.environ['RD_REPAIR_MATERIAL_ROOT'], os.environ.get('XDG_CACHE_HOME'))
if args.restore_objstate and args.mode != "restore":
    raise SystemExit("--restore-objstate requires --mode restore "
                     "(the default mode is replay, which ignores objstate entirely)")

# Optional Kit overrides via env (e.g. pin the renderer/physics GPU on a node
# whose 8 GPUs are shared with other tenants; the x1pro "known good" launch
# script always pins these, RoboDojo historically did not):
#   RD_KIT_ARGS="--/renderer/activeGpu=1 --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false ..."
# RD_TKO_RESTORE_ONLY=1 -> build env + restore + dump frames + exit (canary
# gate; no expert policy server needed).
_RESTORE_ONLY = os.environ.get("RD_TKO_RESTORE_ONLY", "0").strip().lower() not in (
    "", "0", "false", "no")
# RD_TKO_DRIFT_ONLY=1 -> restore at the anchor + re-warm + measure drift + exit.
# Needs no policy server: this is the canary that decides whether approach A
# reproduces the recorded physics at all.
_DRIFT_ONLY = os.environ.get("RD_TKO_DRIFT_ONLY", "0").strip().lower() not in (
    "", "0", "false", "no")

_rd_kit_args = os.environ.get("RD_KIT_ARGS", "").strip()
if _rd_kit_args:
    args.kit_args = ((getattr(args, "kit_args", None) or "") + " " + _rd_kit_args).strip()

os.chdir(ROOT)
os.environ.setdefault("ROBODOJO_RUN_ID", "tko_" + datetime.now().strftime("%Y%m%d_%H%M%S"))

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
        policy_name="takeover", additional_info="takeover", seed=args.selector,
        physx_monitor_enabled=False, eval_num=1,
    )
)
deploy_cfg = dict(
    policy_name="takeover", port=args.server, host="127.0.0.1", protocol="ws",
    policy_server_url=f"ws://127.0.0.1:{args.server}",
    evaluation_id=os.environ["ROBODOJO_RUN_ID"],
    trial_id=f"{args.task}-tko-l{args.layout}-t{args.t}", action_case_id=f"{args.task}_case",
    repeat_index=None,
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

# Apply per-task overrides from task/RoboDojo/config/_task.yml (scene/camera/robot
# configs).  Some tasks (e.g. make_kong) require a support-arm robot that lives in a
# different robot yml (dual_x5_and_franka_competition) than the default dual_x5, so
# the official eval path calls process_config(); our takeover/farm runners must do
# the same or those tasks fail on the first take_action.
try:
    from utils.pipeline_utils import process_config as _process_config
    env_cfg, _task_eval_num = _process_config(env_cfg, task_name=args.task)
    print(f"[tko] task_config applied (eval_num={_task_eval_num})", flush=True)
except Exception as _pc_err:
    print(f"[tko] process_config unavailable/failed: {_pc_err}", flush=True)

if args.rerender:
    # For offline suffix video only. Keep the same AA throughout the replay
    # so the renderer cannot resume temporal history from before the restore.
    OmegaConf.update(env_cfg, "sim.render.antialiasing_mode", "FXAA", force_add=True)
    from repair_capture import DENOISER, SPP, profile
    _name, _overrides, _passes = profile()
    if SPP in _overrides:
        OmegaConf.update(env_cfg, "sim.render.samples_per_pixel", _overrides[SPP], force_add=True)
        OmegaConf.update(env_cfg, "sim.render.enable_dl_denoiser", _overrides[DENOISER], force_add=True)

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

# RD_TKO_RESTORE_ONLY: no expert server. create_eval_env() builds a
# WsModelClient eagerly (its __init__ blocks retrying the server), so the class
# must be swapped BEFORE the env is built.
if _RESTORE_ONLY or args.rerender:
    class _NullWsClient:
        def __init__(self, *a, **kw):
            pass

        def call(self, func_name=None, obs=None, **kwargs):
            return None

        def infer(self, obs=None, **kwargs):
            return None

    ee.WsModelClient = _NullWsClient
    print("[tko] RESTORE_ONLY: policy server replaced by a null stub", flush=True)


print(f"[tko] building env task={args.task} ...", flush=True)
_t0 = time.time()
env = ee.create_eval_env(env_cfg, simulation_app)
_ENV_BUILD_S = time.time() - _t0
print(f"[tko] env built in {_ENV_BUILD_S:.0f}s", flush=True)
rm = env.robot_manager
robots = [r for r in rm.robot_list if r.type == "target"]
ARM_KEYS = [rm.process_name(r.arm_name) for r in robots]
GRIP_KEYS = [rm.process_name(r.gripper_name) for r in robots]
# every arm, including scripted support arms (make_kong's franka): the object
# snapshot records all of them, so the restore must teleport all of them
ALL_ROBOTS = [r for r in rm.robot_list if getattr(r, "robot_type", None) == "arm"]

if _RESTORE_ONLY or _DRIFT_ONLY or args.rerender:  # canary: no expert server
    class _NullModelClient:
        def call(self, func_name=None, obs=None, **kwargs):
            return None

        def infer(self, obs=None, **kwargs):
            return None

    env.model_client = _NullModelClient()
    print("[tko] RESTORE_ONLY: model client replaced by a null stub", flush=True)


_PROF = os.environ.get("RD_PROF", "0") == "1"
_PROF_ACC = {"obs": 0.0, "upd": 0.0, "get": 0.0, "act": 0.0, "n": 0}
_N_CELLS = 0
_tp = time.perf_counter


def _prof_report(tag=""):
    a = _PROF_ACC
    if not _PROF or a["n"] == 0:
        return
    n = a["n"]
    step_t = (a["obs"] + a["upd"] + a["get"] + a["act"]) / n
    print(
        f"[prof] {tag} n={n} per-step: obs={a['obs']/n*1000:.0f}ms "
        f"update_obs={a['upd']/n*1000:.0f}ms get_action={a['get']/n*1000:.0f}ms "
        f"take_action={a['act']/n*1000:.0f}ms sum={step_t*1000:.0f}ms "
        f"({1.0/step_t:.2f} steps/s)",
        flush=True,
    )
    for k in ("obs", "upd", "get", "act"):
        _PROF_ACC[k] = 0.0
    _PROF_ACC["n"] = 0


def cur_score(env):
    if hasattr(env, "get_score"):
        env.get_score()
        vals = env.reward_manager.get_score()
        if vals is not None:
            return float(vals[0])
    return None


def load_prefix(traj_path):
    z = np.load(traj_path)
    n = z[f"action_{ARM_KEYS[0]}"].shape[0]
    acts = []
    for i in range(n):
        a = {}
        for k in ARM_KEYS + GRIP_KEYS:
            a[k] = z[f"action_{k}"][i].tolist()
        acts.append(a)
    logged_state_at = lambda i: [z[f"state_{k}"][i] for k in ARM_KEYS]
    return acts, logged_state_at


# --------------------------------------------------------------------------
# object-state restore helpers (--restore-objstate mode)
# --------------------------------------------------------------------------
def _dump_frame(env, path, cam="cam_head"):
    """Lossless PNG of the current cam_head frame (gate input)."""
    import cv2

    obs = env.get_obs()
    color = ((obs or {}).get("vision", {}).get(cam) or {}).get("color")
    if color is None:
        print(f"[tko] frame dump {path}: no vision.{cam}.color", flush=True)
        return None
    img = np.asarray(color)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR))
    print(f"[tko] frame -> {path} {img.shape}", flush=True)
    return img.shape


def _restore_scene_to_step(env, robots, objstate_path, step, settle_steps, dump_dir=None,
                           tag="", data=None):
    """Teleport every object + the target robots to the recorded state of `step`.

    Returns ``(report, data, meta)``.  The robot joint targets are pinned to the
    restored pose before the settling steps, so the position controller holds
    the pose instead of yanking the arm back to the init state.
    """
    import objstate as _objstate

    if not os.path.exists(objstate_path):
        raise SystemExit(f"--restore-objstate not found: {objstate_path}")
    if data is None:
        data = _objstate.load_objstate(objstate_path)
    row = _objstate.step_index(data, int(step))
    rm = env.robot_manager
    # Drain any queued control so the expert's first action is applied cleanly --
    # but do NOT call control_manager.reset(): it also wipes prev_control, which
    # `update_current_missing_ctrl_info` indexes on the first take_action
    # (KeyError: 'support_arm0_joint_state' on make_kong).
    try:
        cm = rm.control_manager
        for _i in range(env.num_envs):
            while not cm.control_queue[_i].is_empty():
                cm.control_queue[_i].pop()
    except Exception:  # noqa: BLE001
        pass
    offline_fluid = args.rerender and bool(data.get("fluid_names"))
    skip_types = [x.strip().lower() for x in args.restore_skip.split(",") if x.strip()]
    restore_data = data
    fluid_archive = None
    if offline_fluid:
        if "fluid" in skip_types:
            restore_data = dict(data, fluid_names=[])
        else:
            from fluid_state import prepare_fluid_archive

            restore_data, fluid_archive = prepare_fluid_archive(env, data, int(step))
    report = _objstate.restore_objstate(
        env.scene_manager, restore_data, row, env_idx=0,
        robot_manager=rm, robots=robots, verbose=True, strict=True,
        skip_types=skip_types,
    )
    task_info = _objstate.restore_task_state(env, data, row, verbose=True)
    if task_info:
        report["task_state"] = task_info
    # render-only warm-up (no physics): the reference frame comes from a steady
    # render stream, so the first frame after the teleport needs its temporal
    # history to converge (measured 0.31 % -> 0.18 % -> 0.11 % strong-diff over
    # three renders with the state already exact)
    report["warmup_passes"] = _objstate.warm_render_state(
        env, getattr(args, "restore_warmup", 8), verbose=True)
    if args.rerender:
        from rigid_restore import restore_rigid_motion

        report["rigid_motion"] = restore_rigid_motion(env, data, row, _objstate)
        print(f"[rr] rigid motion readback after restore: {json.dumps(report['rigid_motion'])}", flush=True)
    if fluid_archive is not None:
        from fluid_state import complete_fluid_restore

        fluid_report = complete_fluid_restore(env, fluid_archive, estimate_velocity=args.estimate_fluid_velocity)
        report["types"]["fluid"] = fluid_report
        print(f"[rr] fluid restore {json.dumps(fluid_report)}", flush=True)
    # teleport error of the *robot* is reported above; freeze the controller
    frame_restored = os.path.join(dump_dir, f"{tag}step{int(step)}_restored.png") if dump_dir else None
    if frame_restored:
        _dump_frame(env, frame_restored)
    if settle_steps > 0:
        _objstate.settle(env, int(settle_steps))
        _objstate.sync_sim_to_usd(verbose=False)
        _objstate.warm_render_state(env, getattr(args, "restore_warmup", 8), verbose=False)
    if dump_dir:
        _dump_frame(env, os.path.join(dump_dir, f"{tag}step{int(step)}_settled.png"))
    return report, data


# --------------------------------------------------------------------------
# per-cell claim (batch mode only; run_tcurve.sh keeps handling claims itself
# for single-cell mode so the two never race on the same directory)
# --------------------------------------------------------------------------
def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _owner_alive(claim_dir):
    info = os.path.join(claim_dir, "info")
    try:
        with open(info) as f:
            first = f.readline().strip()
    except OSError:
        return False
    parts = first.split()
    if len(parts) >= 2 and parts[0] == "pid":
        try:
            pid = int(parts[1])
        except ValueError:
            return False
        if not _pid_alive(pid):
            return False
        # pid reuse guard: the owner must still be a takeover_wallx process
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            return False
        return "takeover_wallx" in cmd
    return False


def _clean_stale_attempts(out_dir):
    """Remove attempt*_* files of an unfinished cell.

    A cell only ever enters a queue when no best_of_3.json exists, so any
    attempt file present belongs to an earlier, unfinished run (killed batch,
    timed-out single-cell, worker restart). Keeping them would make the new
    run's attempt numbering disagree with what is on disk (e.g. best_of_3 says
    attempts=1 while attempt2/3 files from the dead run linger), which the audit
    flags as a mismatched cell. Both modes therefore clean on takeover.
    """
    n = 0
    for fn in os.listdir(out_dir):
        if fn.startswith("attempt"):
            try:
                os.remove(os.path.join(out_dir, fn))
                n += 1
            except OSError:
                pass
    if n:
        print(f"[tko] cleaned {n} stale attempt files in {out_dir}", flush=True)


def claim_cell(out_dir):
    """True if this process may run the cell. Mirrors run_tcurve.sh semantics:
    live claim -> skip; dead/stale claim -> reclaim; unfinished leftovers are
    always cleaned so the cell can never be a hybrid of two rollouts."""
    os.makedirs(out_dir, exist_ok=True)
    # A batch queue snapshot can contain cells that another worker (or another
    # node) finished AFTER the snapshot was taken. Without this check such a
    # late process would re-claim the cell and OVERWRITE an already-good
    # best_of_3.json (observed 2026-10-29: an it/t0.9 success flipped to fail by
    # a late duplicate run). best_of_3.json is the authoritative done marker.
    if os.path.exists(os.path.join(out_dir, "best_of_3.json")):
        return False
    claim = os.path.join(out_dir, ".claim")
    if os.path.isdir(claim):
        if _owner_alive(claim):
            return False
        print(f"[tko] reclaim: stale claim in {out_dir}", flush=True)
        import shutil
        shutil.rmtree(claim, ignore_errors=True)
    try:
        os.mkdir(claim)
    except OSError:
        return False
    with open(os.path.join(claim, "info"), "w") as f:
        f.write(f"pid {os.getpid()} {datetime.now().isoformat()}\n")
    _clean_stale_attempts(out_dir)
    return True


def release_cell(out_dir):
    import shutil
    shutil.rmtree(os.path.join(out_dir, ".claim"), ignore_errors=True)


# --------------------------------------------------------------------------
# one cell: sequential best-of-3 takeover (logic unchanged from single mode)
# --------------------------------------------------------------------------
def _save_episode_videos(env, fname, tag, out_dir, med_dir):
    """Save the 3-camera episode video; returns the list of local media files."""
    import glob as _glob
    import shutil as _shutil
    if os.path.abspath(out_dir) == os.path.abspath(med_dir):
        env.save_video(0, os.path.join(med_dir, fname), tag)
        return []
    base = os.path.join(out_dir, fname)
    env.save_video(0, base, tag)
    moved = []
    for f in _glob.glob(base[:-4] + "_cam_*.mp4"):
        dst = os.path.join(med_dir, os.path.basename(f))
        try:
            _shutil.move(f, dst)
            moved.append(dst)
        except Exception as e:
            print(f"[tko] video move failed {f} -> {dst}: {e}", flush=True)
    return moved


# ---------------------------------------------------------------------------
# §417 re-render: replay the recorded suffix instead of running the policy
# ---------------------------------------------------------------------------
# The delivered `attempt*_suffix.npz` already holds every action the expert sent
# (`suffix_action_*`: arm EE poses + gripper), and the suffix is deterministic
# given the restored scene, so a re-render needs no policy server and no model:
# restore -> anchor replay -> warm to convergence -> resend the actions ->
# capture the same three cameras. Physics, the npz/json contract and the success
# logic are untouched.
def _load_manifest(path):
    if not path:
        return {}
    with open(path) as f:
        man = json.load(f)
    out = {}
    for e in man:
        base = f"{e['task']}|{int(e['selector'])}|{int(e['layout'])}|{float(e['t']):g}"
        # 113 of the 620 cells share (task, selector, layout, t) across farm passes
        # (clean1 vs clean2) with *different* recorded suffixes, so the pass must be
        # part of the key or one cell silently replays another cell's actions.
        out[f"{base}|{e.get('policy')}/{e.get('pass')}"] = e
        out.setdefault(base, e)
    return out


def _manifest_entry(manifest, task, selector, layout, t, tag=None):
    base = f"{task}|{int(selector)}|{int(layout)}|{float(t):g}"
    key = f"{base}|{tag}" if tag else base
    return manifest.get(key)



# ---------------------------------------------------------------------------
# TAKEOVER CAPTURE (TAKEOVER_CAPTURE_SPEC.md v1) -- additive, RD_TKO_CAPTURE=1
# ---------------------------------------------------------------------------
_TKO_CAP = None


def _tko_snapshot(env, out_dir, entry, switch_step):
    """Dump `attempt<N>_objstate_takeover.npz` right after the restore.

    No-op unless RD_TKO_CAPTURE=1.  The scene at this point is the restored
    switch frame (this driver restores exactly at the switch row), so the dump is
    the same one the takeover drivers write, and a *replay* run then produces the
    capture that later re-renders can use.  Never raises.
    """
    global _TKO_CAP
    import objstate as _objstate

    if not _objstate.capture_enabled():
        return None
    tag = "attempt%d" % int(entry["attempt"])
    npz_path = os.path.join(str(out_dir), tag + "_objstate_takeover.npz")
    data = _objstate.load_objstate(entry["objstate"]) if entry.get("objstate") else None
    meta = {"driver": "rerender_arm4.py", "mode": "replay_suffix",
            "rel": entry.get("rel"), "suffix_npz": entry.get("npz"),
            "switch_step": int(switch_step), "anchor_step": int(switch_step),
            "task": args.task, "selector": int(args.selector), "layout": int(args.layout),
            "t": float(args.t), "task_L": int(args.L),
            "host": os.uname().nodename, "pid": os.getpid()}
    try:
        cap = _objstate.snapshot_takeover(env, int(switch_step), npz_path,
                                          robots=globals().get("robots"),
                                          archive=data, meta=meta, verbose=True)
        checks = _objstate.validate_capture(env, npz_path, robots=globals().get("robots"),
                                            archive=data, verbose=True)
        cap["checks"] = checks
        cap["checks_ok"] = bool(checks.get("position", {}).get("ok"))
        _TKO_CAP = {"path": os.path.basename(npz_path), "sha256": cap["sha256"],
                    "n_rigid": cap["n_rigid"], "n_fluid": cap["n_fluid"],
                    "n_particles": cap["n_particles"],
                    "has_velocities": cap["has_velocities"],
                    "has_isosurface": cap["has_isosurface"],
                    "velocity_modes": cap["velocity_modes"],
                    "capture_status": "ok" if cap["checks_ok"] else "capture_invalid",
                    "checks": {k: (checks.get(k) or {}).get("ok")
                               for k in ("position", "velocity", "isosurface")}}
        with open(os.path.join(str(out_dir), tag + "_capture_checks.json"), "w") as f:
            json.dump(_objstate.json_safe({"summary": _TKO_CAP, "checks": checks}), f, indent=1)
        print("[rr] objstate_takeover " + json.dumps(_objstate.json_safe(_TKO_CAP)), flush=True)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        _TKO_CAP = {"path": os.path.basename(npz_path), "status": "capture_failed",
                    "error": "%s: %s" % (type(exc).__name__, exc)}
        print("[rr] capture failed: %s" % exc, flush=True)
    return _TKO_CAP


def _refresh_liquid_surface(env):
    """Advance ONE action-free physics substep so PhysX rebuilds the Isosurface mesh.

    The renderer keeps drawing the previous frame's Isosurface, so a teleported
    particle cloud still shows the old blob.  One 4 ms substep with no action
    resends nothing and refreshes the mesh; the particle displacement it costs
    is measured here instead of assumed.
    """
    import hashlib
    import omni.physx
    from pxr import UsdGeom

    counters = {"callbacks": 0}

    def _on_step(_dt):
        counters["callbacks"] += 1

    surfaces = {}
    try:
        import objstate
        for name, _, obj in objstate.build_index(env.scene_manager, 0)["fluid"]:
            before, _, _ = obj.get_particle_positions()
            stage = obj.point_instancer.GetPrim().GetStage()
            mesh = UsdGeom.Mesh.Get(stage, obj.particle_system_path + "/Isosurface")
            surfaces[name] = {
                "obj": obj,
                "points": np.array(before, dtype=np.float32, copy=True),
                "mesh": mesh,
                "digest_before": None,
            }
            if mesh is not None:
                verts = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float32)
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int32)
                surfaces[name]["digest_before"] = hashlib.sha256(
                    verts.tobytes() + faces.tobytes()).hexdigest()[:16]
                surfaces[name]["verts"] = len(verts)
    except Exception as exc:  # noqa: BLE001
        print(f"[rr] surface refresh: could not index fluids: {exc}", flush=True)

    actions_before = int(env.take_action_cnt[0])
    counter_before = int(env.sim._sim_step_counter)
    dt = float(env.sim.sim.get_physics_dt())
    subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(_on_step)
    try:
        env.sim_step(render=False)
    finally:
        del subscription

    report = {
        "physics_substeps": counters["callbacks"],
        "dt_s": dt,
        "actions_executed": int(env.take_action_cnt[0]) - actions_before,
        "counter_delta": int(env.sim._sim_step_counter) - counter_before,
        "objects": {},
    }
    for name, entry in surfaces.items():
        after, _, _ = entry["obj"].get_particle_positions()
        delta_mm = np.linalg.norm(
            np.asarray(after, dtype=np.float32) - entry["points"], axis=1) * 1000.0
        digest_after = None
        if entry["mesh"] is not None:
            verts = np.asarray(entry["mesh"].GetPointsAttr().Get() or [], dtype=np.float32)
            faces = np.asarray(entry["mesh"].GetFaceVertexIndicesAttr().Get() or [], dtype=np.int32)
            digest_after = hashlib.sha256(verts.tobytes() + faces.tobytes()).hexdigest()[:16]
        report["objects"][name] = {
            "particles": int(len(entry["points"])),
            "rms_mm": float(np.sqrt(np.mean(delta_mm ** 2))) if len(delta_mm) else None,
            "max_mm": float(delta_mm.max()) if len(delta_mm) else None,
            "isosurface_mesh_digest_before": entry["digest_before"],
            "isosurface_mesh_digest_after": digest_after,
            "isosurface_mesh_changed": (entry["digest_before"] != digest_after),
            "isosurface_vertices": entry.get("verts"),
        }
    print(f"[rr] surface refresh {json.dumps(report)}", flush=True)
    if report["physics_substeps"] != 1 or report["actions_executed"] != 0:
        raise RuntimeError(f"Surface refresh was not exactly one action-free substep: {report}")
    return report


# --- evidence-record serialisation -------------------------------------------
# Some restore reports carry live bindings (a bound method, a handle) that json
# cannot encode. The real verdict has already been read by the time the record is
# written, so a serialisation failure would throw away a measured verdict -- the
# exact way the 39 stack_bowls cells were lost. Unsupported values are replaced
# by a marker and named on stderr; nothing that *can* be encoded is dropped.
_JSON_SAFE_HITS = []


def _json_safe(obj, _path="", _hits=None):
    if _hits is None:
        _hits = _JSON_SAFE_HITS
    if isinstance(obj, dict):
        return {str(k): _json_safe(v, f"{_path}.{k}" if _path else str(k), _hits)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, f"{_path}[{i}]", _hits) for i, v in enumerate(obj)]
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    item = getattr(obj, "item", None)          # numpy scalar
    if callable(item) and getattr(obj, "shape", ()) == ():
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            pass
    marker = f"<unserializable:{type(obj).__name__}>"
    _hits.append(f"{_path or '<root>'} = {marker}")
    return marker


def _rerender_after_restore(env, out_dir, entry, switch_step, restore_report):
    """Render the successful attempt already recorded in the delivered cell."""
    from recorded_suffix import record_suffix, save_videos
    from takeover_capture import prepare_takeover_capture
    import objstate

    t0 = time.monotonic()
    attempt = int(entry["attempt"])
    expected = int(entry["suffix_steps"])
    for video in Path(out_dir).glob(f"attempt{attempt}_cam_*_success.mp4"):
        video.unlink()
    result = Path(out_dir) / "rerender.json"
    result.unlink(missing_ok=True)

    success_before_suffix = bool(env.success[0])
    take_action_before_suffix = int(env.take_action_cnt[0])
    print(f"[rr] success_before_suffix={success_before_suffix} "
          f"take_action_cnt={take_action_before_suffix}", flush=True)
    _tko_snapshot(env, out_dir, entry, switch_step)
    render = prepare_takeover_capture(env)
    refresh = None
    if getattr(args, "refresh_surface", False):
        refresh = _refresh_liquid_surface(env)
    try:
        replay = record_suffix(env, entry["npz"], expected, robots,
                               skip_obs=bool(getattr(args, "no_obs", False)))
        success = bool(env.success[0])
        # The real RoboDojo verdict -- NOT the `success` alive flag. The predicate
        # was armed once right after env.reset() (see run_cell); read it here,
        # after the last action, and keep the whole record as evidence.
        real_verdict = real_verdict_mod.read(env)
        print(f"[rr] {real_verdict_mod.summary(real_verdict)} "
              f"success_flag={success}", flush=True)
        score = cur_score(env)
        print(f"[rr] replay success={success} score={score} quality={replay}", flush=True)
        if (getattr(args, "verdict_only", False) or getattr(args, "no_obs", False)
                or not success):
            videos = []
        else:
            videos = save_videos(env, out_dir, attempt)
    finally:
        env._abort_video_writers()

    episode = {
        "cell": entry["rel"], "attempt": attempt, "switch_step": switch_step,
        "success": success, "final_score": score, "suffix_steps": expected,
        "first_frame": "after first recorded suffix action",
        "render": render, "replay": replay, "videos": videos,
        "npz": entry["npz"], "objstate": entry["objstate"],
        "objstate_takeover": _TKO_CAP,
        "estimate_fluid_velocity": args.estimate_fluid_velocity,
        "refresh_surface": refresh,
        "success_before_suffix": success_before_suffix,
        "success_flag_reproduced": success,
        "real_verdict": real_verdict,
        "verdict_only": bool(getattr(args, "verdict_only", False)),
        "obs_skipped": bool(getattr(args, "no_obs", False)),
        "take_action_before_suffix": take_action_before_suffix,
        "objstate_module": objstate.__file__, "restore_report": restore_report,
        "wall_s": round(time.monotonic() - t0, 1),
    }
    tmp = result.with_suffix(".json.tmp")
    if _JSON_SAFE_HITS:
        del _JSON_SAFE_HITS[:]
    _episode_safe = _json_safe(episode)
    if _JSON_SAFE_HITS:
        _episode_safe["evidence_sanitized"] = list(_JSON_SAFE_HITS)
        print("[rr] json_safe replaced: " + "; ".join(_JSON_SAFE_HITS), flush=True)
    tmp.write_text(json.dumps(_episode_safe, indent=2) + "\n")
    tmp.replace(result)
    print(f"[rr] DONE attempt{attempt} frames={expected} {out_dir}", flush=True)
    if not success:
        raise RuntimeError(f"Recorded success flag was not reproduced: {entry['rel']}")
    return episode


def run_cell(cell):
    global _N_CELLS
    selector = int(cell["selector"])
    layout = int(cell["layout"])
    t = float(cell["t"])
    traj = cell["traj"]

    # B3 extension: a batch row may carry its own objstate/restore_step, which
    # overrides the process-wide --restore-objstate/--restore-step.
    # In replay mode (default) the per-cell restore columns are ignored: nothing
    # is teleported, and the prefix is replayed from `traj` instead.
    if args.mode == "restore":
        _cell_obj = cell.get("objstate") or args.restore_objstate
        _cell_step = cell.get("restore_step")
        if _cell_step is None:
            _cell_step = args.restore_step
    else:
        _cell_obj, _cell_step = None, None
    restore_mode = bool(_cell_obj)
    if restore_mode:
        if _cell_step is None:
            raise SystemExit("--restore-objstate requires --restore-step")
        switch_step = int(_cell_step)
        prefix_acts, logged_state_at = [], None
        if traj and os.path.exists(traj):
            # the actions are NOT resent: they are only kept for two diagnostics --
            # replay_consistency (realized vs logged joints) and, opt-in,
            # RD_TKO_REPLAY_NEXT=k which resends k recorded actions *after* the
            # teleport to prove the physics continues like the rollout.
            prefix_acts, logged_state_at = load_prefix(traj)
        clamped = False
    elif t <= 0:
        prefix_acts, logged_state_at = [], None
        switch_step = 0
        clamped = False
    else:
        # replay mode: the prefix MUST come from the farmed traj. Raising a
        # normal Exception (not SystemExit) keeps batch mode alive: the cell is
        # recorded as CELLFAIL and the next cell still runs.
        if not traj or not os.path.exists(str(traj)):
            raise RuntimeError(f"replay mode needs an existing traj for t={t} "
                               f"(got traj={traj!r})")
        prefix_acts, logged_state_at = load_prefix(traj)
        switch_step = min(int(round(t * args.L)), len(prefix_acts))
        clamped = switch_step < int(round(t * args.L))
    t0 = time.time()
    mc = env.model_client
    # §417 rerender: per-cell manifest entry (attempt + nominal L of the cell)
    _rr_ent = {}
    if getattr(args, "rerender", False):
        _rr_ent = _manifest_entry(globals().get("_RR_MANIFEST") or {},
                                  args.task, selector, layout, t,
                                  cell.get("tag") or "") or {}

    if args.rerender:
        if not _rr_ent or not restore_mode:
            raise ValueError("Rerender requires a matching cell manifest and restore inputs")
        if int(_rr_ent["switch_step"]) != switch_step or _rr_ent["objstate"] != _cell_obj:
            raise ValueError(f"Cell and manifest disagree for {_rr_ent['rel']}")

    # Recovery budget (user 2026-10-28): a from-scratch success needs ~0.5L steps,
    # so a takeover at t=0.9 was previously left with only 0.1L — the late-T cliff
    # was largely a budget artifact. Extend the env cap to 2L: the expert gets
    # >= L steps from the switch point at any T. T itself stays defined by the
    # original L.
    # Recovery budget (user 2026-11-11, final): the expert gets a FULL task
    # budget of L_task steps counted from the switch point, not the remainder
    # of the rollout.  step_lim is an absolute step counter from episode start,
    # so a takeover at switch_step needs step_lim = switch_step + L_task.
    # (The old 2*L and the make_kong (L - switch + 200) canary were removed:
    #  both violated this rule -- late-T takeovers were impossible by budget.)
    _cell_L = int(_rr_ent.get("L") or args.L)
    env.step_lim = (_cell_L if abs(t) < 1e-9 else int(switch_step) + int(_cell_L))
    _obs_dumped = [False]
    # Expert observation cadence. VPP2 consumes one obs per env step (RD_OBS_INTERVAL=1,
    # default). WorldScape-R2SI is a stateful 48-step-chunk policy whose server expects
    # exactly one update_obs per observation_interval (=6) steps, i.e. 8 obs per chunk;
    # sending an obs every step desynchronises its state machine and the next
    # get_action call blocks forever (observed 2026-10-29 smoke hang at step ~631).
    obs_interval = max(1, int(os.environ.get("RD_EXPERT_OBS_INTERVAL", "1")))
    # Action repeat: hold each expert action for N env steps (target is re-sent every
    # step so the position controller keeps tracking it). Needed when the expert was
    # trained at a different control rate than this env: RoboDojo steps at dt=0.004
    # (250 Hz), while WorldScape-R2SI was trained/evaluated on RoboTwin2 (~30 Hz).
    # Without repeat its 48-action chunk covers 192 ms instead of ~1.6 s and its
    # 9-frame VLM history spans 0.19 s instead of 1.6 s -> wrong subtask planning.
    # Observation uploads stay at one per action (48 per chunk), matching the
    # expert's own client convention.
    action_repeat = max(1, int(os.environ.get("RD_ACTION_REPEAT", "1")))
    # Opt-in: skip the obs upload after the final action of an expert chunk. Stateful
    # servers that enforce an exact "chunk_size obs per chunk" contract (e.g. the
    # WorldScape-R2SI RoboDojo WAM server: 24 obs / 24-action chunk) need this; the
    # VPP2/Pi_05 production line keeps its original per-step cadence (default off).
    _skip_last_obs = os.environ.get("RD_SKIP_LAST_OBS", "0").strip().lower() not in ("", "0", "false", "no")

    # B3 extension: optional per-row tag (e.g. pass clean1|clean2) namespaces the
    # output tree so identical (task,selector,layout,t) rows from different farm
    # passes never collide on disk or on the claim dir.
    _tag = cell.get("tag") or ""
    _out_base = os.path.join(args.out, _tag) if _tag else args.out
    out_dir = os.path.join(_out_base, args.task, f"selector{selector}",
                           f"layout{layout}", f"t{t:g}")
    os.makedirs(out_dir, exist_ok=True)

    # Node-local media root (yrfs is full): mp4 videos go to a node-local disk while
    # json/npz metadata stays in --out. The env's video writer creates its temp files
    # next to the *cwd's* eval_result tree, so saving straight to a different device
    # raises EXDEV; we therefore save on the out_dir filesystem and then move the
    # finished files (shutil.move handles cross-device).
    _media_root = os.environ.get("RD_MEDIA_ROOT", "").strip()
    _med_out_dir = out_dir
    if _media_root:
        try:
            _med_out_dir = os.path.join(_media_root, os.path.relpath(out_dir, args.out))
            os.makedirs(_med_out_dir, exist_ok=True)
        except Exception:
            _med_out_dir = out_dir



    attempt_results = []
    final_attempt = None
    attempts = (int(_rr_ent["attempt"]),) if args.rerender else range(1, 4)
    for attempt in attempts:
        # SCENE_FAMILY_FIX (Lead 2026-11-05): scene family is selected by eval_cfg seed;
        # make it follow this cell's selector so sel1/sel2 replays use their own scene.
        try:
            _sm = getattr(env, "seed_manager", None)
            _force_fam = os.environ.get("RD_FORCE_SCENE_FAMILY")
            _want_fam = int(_force_fam) if _force_fam not in (None, "") else int(selector)
            if _sm is not None:
                _cur = int(_sm.config.get("seed", 0))
                if _want_fam != _cur:
                    _sm.config["seed"] = _want_fam
                    _sm.init_eval()
                    _si = _sm.seed_info.get(int(layout)) or {}
                    print(f"[tko] SCENE_FAMILY_FIX: family {_cur} -> {_want_fam} layout={layout} "+f"scene_json={_si.get('scene_layout')}", flush=True)
        except Exception as _sf_err:
            print(f"[tko] SCENE_FAMILY_FIX failed: {_sf_err}", flush=True)
        env.reset(seed=[layout])
        # Arm the real RoboDojo verdict once per episode, right after reset and
        # before the replayed prefix: the live pipeline does this in run_eval()
        # and the replay never did, which is why every label it produced came
        # from the `success` alive flag instead of the task predicate.
        try:
            real_verdict_mod.arm(env)
        except Exception as _va:  # noqa: BLE001
            print(f"[rr] WARNING: could not arm the real verdict: {_va}", flush=True)

        restore_report = None
        if restore_mode:
            # --- NEW: teleport the scene instead of replaying the prefix ----
            # env.reset() only exists to build a scene; every object pose/mass
            # randomisation and the 200-step settling are then overwritten by the
            # recorded state, so the first suffix frame equals the rollout frame.
            _dump_dir = args.dump_frames
            if _dump_dir:
                _dump_dir = os.path.join(_dump_dir, f"selector{selector}_layout{layout}",
                                         f"t{t:g}")
                os.makedirs(_dump_dir, exist_ok=True)
            import objstate as _objstate
            import restore_a as _ra
            _objdata = _objstate.load_objstate(_cell_obj)
            if args.rerender:
                _anchor = int(_rr_ent["anchor_step"])
                _aplan = {"anchor_step": _anchor, "switch_step": switch_step,
                          "reason": "recorded successful attempt"}
                if _anchor < switch_step and switch_step > len(prefix_acts):
                    raise ValueError("Recorded prefix ends before the takeover")
            else:
                _anchor, _aplan = _ra.plan_anchor(
                    _objdata, switch_step,
                    pre=getattr(args, "restore_pre", 0),
                    mode=getattr(args, "restore_anchor_mode", "static"),
                    vel_thr=getattr(args, "restore_vel_thr", 0.02),
                    ang_thr=getattr(args, "restore_ang_thr", 0.15),
                    max_lookback=getattr(args, "restore_max_lookback", 64))
            print(f"[tko] restore mode: {_cell_obj} -> switch {switch_step}, anchor {_anchor} "
                  f"(settle={args.restore_settle}) {_aplan['reason']}", flush=True)
            try:
                restore_report, _objdata = _restore_scene_to_step(
                    env, ALL_ROBOTS, _cell_obj, _anchor,
                    args.restore_settle, dump_dir=_dump_dir, tag=f"attempt{attempt}_",
                    data=_objdata,
                )
            except Exception as _rst_err:
                # A restore that fails on attempt>=2 (e.g. a cloth-only scene whose
                # re-reset did not reproduce the recorded garment) must not destroy
                # the attempts already recorded for this cell: record it as a failed
                # attempt and move on, so best_of_3.json is still written.
                if args.rerender:
                    raise
                print(f"[tko] attempt{attempt} RESTORE_FAILED "
                      f"{type(_rst_err).__name__}: {_rst_err}", flush=True)
                _ep_fail = {"task": args.task, "selector": selector, "layout": layout,
                            "t": t, "L": args.L, "attempt": attempt, "success": False,
                            "status": "restore_failed",
                            "error": f"{type(_rst_err).__name__}: {_rst_err}"}
                attempt_results.append(_ep_fail)
                final_attempt = _ep_fail
                continue
            if args.rerender:
                env.take_action_cnt[0] = int(_anchor)
            restore_report["anchor_plan"] = _aplan
            # --- approach A: resend the recorded actions anchor..switch-1 ------
            _t_rewarm0 = time.time()
            if switch_step > _anchor and prefix_acts:
                _drift = _ra.replay_with_drift(
                    env, ALL_ROBOTS, _objdata, _anchor, switch_step, prefix_acts,
                    dump_dir=_dump_dir, tag=f"attempt{attempt}_", dump_frame=_dump_frame)
            else:
                _drift = {"anchor_step": _anchor, "switch_step": switch_step,
                          "per_step": [], "skipped": "no recorded actions to resend"
                          if not prefix_acts else "anchor == switch"}
            _drift["anchor_plan"] = _aplan
            _drift["rewarm_s"] = round(time.time() - _t_rewarm0, 2)
            restore_report["rewarm"] = {k: _drift.get(k) for k in
                                        ("anchor_step", "switch_step", "rewarm_s")}
            restore_report["rewarm"].update(_drift.get("summary", {}))
            _dpath = os.path.join(out_dir, f"attempt{attempt}_drift.json")
            try:
                _ra.write_drift(_drift, os.path.join(out_dir, f"attempt{attempt}_drift.json"))
            except Exception as _de:  # noqa: BLE001
                print(f"[tko] drift dump failed: {_de}", flush=True)
            print(f"[tko] approach-A re-warm: anchor={_anchor} replay={switch_step - _anchor} "
                  f"{json.dumps(_drift.get('summary', {}))}", flush=True)
            if args.rerender:
                if env.take_action_cnt[0] != switch_step:
                    raise RuntimeError("Recorded anchor actions were not all applied")
                from repair_replay import replay
                return replay(env, out_dir, _rr_ent, restore_report, robots, ALL_ROBOTS,
                              real_verdict_mod, _refresh_liquid_surface if args.refresh_surface else None)
            # --- §417 ghost fix: converge the renderer LAST --------------------
            # The approach-A replay above moved the scene again *after* the fixed 8-pass
            # warm-up inside _restore_scene_to_step(), which re-seeded the RTX temporal
            # history (measured 67 % ghost residual at frame 0). Rendering here -- after
            # the replay, immediately before the first captured frame -- is the only place
            # where the warm-up survives. No physics is advanced, and obs_pixels() does
            # not append a video frame (one frame per env step is preserved).
            # Flag: RD_TKO_WARM_CONVERGE=0 restores the old behaviour.
            if os.environ.get("RD_TKO_WARM_CONVERGE", "1").strip().lower() not in ("0", "false", "no"):
                try:
                    import objstate as _objstate_wc
                    _wc = _objstate_wc.warm_render_to_convergence(
                        env,
                        max_passes=int(os.environ.get("RD_TKO_WARM_MAX_PASSES", "120")),
                        min_passes=int(os.environ.get("RD_TKO_WARM_MIN_PASSES", "8")),
                        tol=float(os.environ.get("RD_TKO_WARM_TOL", "1.0")),
                        tol_mean=float(os.environ.get("RD_TKO_WARM_TOL_MEAN", "0.05")),
                        dump_dir=os.environ.get("RD_TKO_WARM_DUMP") or None,
                        tag=f"a{attempt}_", verbose=True)
                    if os.environ.get("RD_TKO_WARM_HIDE", "0").strip().lower() not in ("0", "false", "no"):
                        _wc["hide"] = _objstate_wc.invalidate_render_history(env, verbose=True)
                        _wc["after_hide"] = _objstate_wc.warm_render_to_convergence(
                            env, max_passes=8, min_passes=2,
                            dump_dir=os.environ.get("RD_TKO_WARM_DUMP") or None,
                            tag=f"a{attempt}_hide_", verbose=False)
                    print(f"[tko] warm-converge {json.dumps(_wc)}", flush=True)
                except Exception as _wc_err:  # noqa: BLE001
                    print(f"[tko] warm-converge failed: {_wc_err}", flush=True)
            if _DRIFT_ONLY:
                ep = {
                    "task": args.task, "selector": selector, "layout": layout,
                    "t": t, "L": args.L, "switch_step": switch_step,
                    "status": "drift_only", "mode": "restore_a",
                    "restore_objstate": _cell_obj, "anchor_plan": _aplan,
                    "restore_report": restore_report, "drift": _drift,
                    "attempt": attempt,
                }
                with open(os.path.join(out_dir, "drift_only.json"), "w") as f:
                    json.dump(ep, f, indent=1)
                print(f"[tko] DRIFT_ONLY done anchor={_anchor} "
                      f"final_err={_drift.get('summary', {}).get('final_pos_err_max_m')}", flush=True)
                _N_CELLS += 1
                return ep
            ended_early = bool(env.is_episode_end())
            prefix_states = []
        else:
            # --- replay VLA0 prefix (no policy server; pure action resend) ---
            # get_obs() every step is REQUIRED: the camera layer runs in zero-delay
            # render-sync mode (one delivered frame per capture), so skipping captures
            # wedges the render thread and Kit tears the app down.
            prefix_states = []
            ended_early = False
            for i in range(switch_step):
                env.take_action(prefix_acts[i])
                env.get_obs()
                prefix_states.append([np.asarray(rm.get_joint(r)[0], dtype=np.float64).tolist() for r in robots])
                if env.is_episode_end():
                    ended_early = True
                    break
            if args.dump_frames:
                _bd = os.path.join(args.dump_frames, f"selector{selector}_layout{layout}", f"t{t:g}")
                os.makedirs(_bd, exist_ok=True)
                _dump_frame(env, os.path.join(_bd, f"attempt{attempt}_step{switch_step}_replay.png"))
        if ended_early:
            print(f"[tko] episode ended during prefix replay at step {switch_step}", flush=True)
            ep = {
                "task": args.task, "selector": selector, "layout": layout,
                "t": t, "L": args.L, "switch_step": switch_step, "clamped": clamped,
                "status": "prefix_ended_early", "prefix_end_step": int(env.take_action_cnt[0]),
                "attempt": attempt,
            }
            with open(os.path.join(out_dir, f"attempt{attempt}_episode.json"), "w") as f:
                json.dump(ep, f, indent=2)
            attempt_results.append(ep)
            final_attempt = ep
            break  # layout itself is unfarmable from this T; retrying cannot help

        # --- replay-consistency covariate ---
        # restore mode: same quantity, but it measures the *teleport* error of the
        # robot joints against the logged state (expect ~0, vs ~0.02 rad replay).
        if switch_step > 0 and logged_state_at is not None:
            realized = [np.asarray(rm.get_joint(r)[0], dtype=np.float64) for r in robots]
            logged = [np.asarray(x, dtype=np.float64) for x in logged_state_at(switch_step - 1)]
            replay_dev = float(max(np.abs(a - b).max() for a, b in zip(realized, logged)))
        else:
            replay_dev = None
        if getattr(args, "dump_obs_json", None):
            # One observation, exactly as the expert's client would receive it.
            _o = env.get_obs() or {}
            _st = _o.get("state") or {}
            _dump = {"mode": "restore" if restore_mode else "replay",
                     "switch_step": int(switch_step), "step": int(env.take_action_cnt[0])}
            for _k, _v in _st.items():
                try:
                    _dump[str(_k)] = np.asarray(_v).reshape(-1).tolist()
                except Exception:  # noqa: BLE001
                    _dump[str(_k)] = str(type(_v))
            _path = args.dump_obs_json
            os.makedirs(os.path.dirname(os.path.abspath(_path)), exist_ok=True)
            with open(_path, "w") as _f:
                json.dump(_dump, _f, indent=1)
            print(f"[tko] obs dump -> {_path} keys={sorted(_st)}", flush=True)
        score_at_T = cur_score(env)
        print(f"[tko] attempt{attempt} switch@{switch_step} score_at_T={score_at_T} "
              f"replay_dev={replay_dev} mode={'restore' if restore_mode else 'replay'}", flush=True)

        _replay_next = int(os.environ.get("RD_TKO_REPLAY_NEXT", "0") or "0") if restore_mode else 0
        if _replay_next > 0 and prefix_acts:
            _bd = os.path.join(args.dump_frames, f"selector{selector}_layout{layout}", f"t{t:g}") \
                if args.dump_frames else None
            for _k in range(1, _replay_next + 1):
                _i = switch_step + _k - 1
                if _i >= len(prefix_acts):
                    break
                env.take_action(prefix_acts[_i])
                env.get_obs()
                if _bd:
                    os.makedirs(_bd, exist_ok=True)
                    _dump_frame(env, os.path.join(_bd, f"attempt{attempt}_step{switch_step + _k}_continued.png"))
            print(f"[tko] continuation probe: resent {_replay_next} recorded action(s) after the restore",
                  flush=True)

        if _RESTORE_ONLY:
            ep = {
                "task": args.task, "selector": selector, "layout": layout,
                "t": t, "L": args.L, "switch_step": switch_step,
                "status": "restore_only", "mode": "restore",
                "restore_objstate": _cell_obj, "restore_settle": args.restore_settle,
                "restore_report": restore_report, "replay_dev": replay_dev,
                "score_at_T": score_at_T, "dump_frames": args.dump_frames,
                "attempt": attempt,
            }
            with open(os.path.join(out_dir, "restore_only.json"), "w") as f:
                json.dump(ep, f, indent=2)
            print(f"[tko] RESTORE_ONLY done: {json.dumps({k: ep[k] for k in ('switch_step', 'replay_dev')})}",
                  flush=True)
            _N_CELLS += 1
            return ep

        # --- expert phase: WallX adapter drives the episode (infer + client-side keyframe memory) ---
        # The prefix (if any) has already been replayed; WallX deploy.py owns the
        # replan cadence (chunk=32 / replan=16) and the per-episode KFMem state.
        import importlib as _importlib
        _wx_deploy = _importlib.import_module("XPolicyLab.policy.WallX.deploy")
        suffix_acts, states, ees = [], [], []
        _infer_ms = []
        _orig_take_action = env.take_action

        _t_expert0 = time.time()

        def _rec_take_action(_action):
            _act = {k: list(map(float, np.atleast_1d(v))) for k, v in _action.items()
                    if isinstance(v, (list, tuple, np.ndarray))}
            _orig_take_action(_action)
            suffix_acts.append(_act)
            states.append([np.asarray(rm.get_joint(r)[0], dtype=np.float64).tolist() for r in robots])
            ees.append([
                np.asarray(rm.get_real_endpose(r, env_idx_list=[0], is_relative=False)[0],
                           dtype=np.float64).tolist()
                for r in robots
            ])
            if len(suffix_acts) % 100 == 0:
                print(f"[wallx_tko] step={switch_step + len(suffix_acts)} "
                      f"elapsed={time.time() - _t_expert0:.0f}s", flush=True)

        _orig_call = mc.call

        def _timed_call(func_name=None, obs=None, **kw):
            if func_name in ("infer", "infer_batch"):
                _t0 = time.perf_counter()
                try:
                    return _orig_call(func_name=func_name, obs=obs, **kw)
                finally:
                    _infer_ms.append((time.perf_counter() - _t0) * 1000.0)
            return _orig_call(func_name=func_name, obs=obs, **kw)

        env.take_action = _rec_take_action
        mc.call = _timed_call
        try:
            _wx_deploy.eval_one_episode(TASK_ENV=env, model_client=mc)
        finally:
            env.take_action = _orig_take_action
            mc.call = _orig_call
        print(f"[wallx_tko] expert done steps={len(suffix_acts)} infers={len(_infer_ms)} "
              f"infer_mean={sum(_infer_ms)/len(_infer_ms):.0f}ms" if _infer_ms else
              f"[wallx_tko] expert done steps={len(suffix_acts)}", flush=True)

        _prof_report("end")
        final_score = cur_score(env)
        ep = {
            "task": args.task, "selector": selector, "layout": layout,
            "t": t, "L": args.L, "switch_step": switch_step, "clamped": clamped,
            "step_lim": env.step_lim,
            "score_at_T": score_at_T, "replay_dev": replay_dev,
            "success": bool(env.success[0]), "steps": int(env.take_action_cnt[0]),
            "suffix_steps": len(suffix_acts), "final_score": final_score,
            "attempt": attempt, "expert_port": args.server,
            "expert": "WallX",
            "mode": "restore" if restore_mode else "replay",
            "restore_objstate": _cell_obj,
            "restore_settle": int(args.restore_settle) if restore_mode else None,
            "restore_report": restore_report,
            "infer_count": len(_infer_ms),
            "infer_ms_mean": round(sum(_infer_ms) / len(_infer_ms), 1) if _infer_ms else None,
            "infer_ms_max": round(max(_infer_ms), 1) if _infer_ms else None,
            "wallx_chunk": 32, "wallx_replan": 16,
            "wall_s": round(time.time() - t0, 1),
        }
        with open(os.path.join(out_dir, f"attempt{attempt}_episode.json"), "w") as f:
            json.dump(ep, f, indent=2)

        out = {}
        for j, k in enumerate(ARM_KEYS):
            out[f"prefix_state_{k}"] = (
                np.array([s[j] for s in prefix_states], dtype=np.float64) if prefix_states else np.zeros((0, 0))
            )
        suffix_keys = sorted({k for a in suffix_acts for k in a}) if suffix_acts else []
        for k in suffix_keys:
            out[f"suffix_action_{k}"] = (
                np.array([a.get(k, [np.nan]) for a in suffix_acts], dtype=np.float64)
            )
        for j, k in enumerate(ARM_KEYS):
            out[f"suffix_state_{k}"] = np.array([s[j] for s in states], dtype=np.float64)
            out[f"suffix_ee_{k}"] = np.array([e[j] for e in ees], dtype=np.float64) if ees else np.zeros((0, 0))
        np.savez_compressed(os.path.join(out_dir, f"attempt{attempt}_suffix.npz"), **out)
        try:
            _save_episode_videos(env, f"attempt{attempt}.mp4", "success" if ep["success"] else "fail",
                                 out_dir, _med_out_dir)
        except Exception as e:
            print(f"[tko] save_video failed: {e}", flush=True)
        print(f"[tko] DONE attempt{attempt} {json.dumps(ep)}", flush=True)
        attempt_results.append(ep)
        final_attempt = ep
        if ep["success"]:
            break

    best = {
        "task": args.task, "selector": selector, "layout": layout,
        "t": t, "L": args.L, "switch_step": switch_step,
        "success": bool(final_attempt["success"]) if final_attempt else False,
        "attempts": len(attempt_results),
        "attempt_outcomes": [
            {"attempt": a["attempt"], "success": a["success"],
             "status": a.get("status", "done"),
             "suffix_steps": a.get("suffix_steps"), "steps": a.get("steps")}
            for a in attempt_results
        ],
    }
    with open(os.path.join(out_dir, "best_of_3.json"), "w") as f:
        json.dump(best, f, indent=2)
    print(f"[tko] BEST3 {json.dumps(best)}", flush=True)
    _N_CELLS += 1
    return best


def main():
    if args.cells_file:
        cells = []
        with open(args.cells_file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t") if "\t" in line else line.split()
                if len(parts) < 4:
                    continue
                _c = {"selector": parts[0], "layout": parts[1], "t": parts[2],
                      "traj": parts[3]}
                # B3 extension: per-cell object-state restore (6/7-column rows)
                #   selector  layout  t  traj  [objstate  restore_step  [tag]]
                # objstate/restore_step are only read in restore mode; in the
                # default replay mode those two columns are ignored (and their
                # contents are not even parsed), so the same 7-column cells file
                # is valid for both modes.  `tag` is always honoured: it
                # namespaces the output tree by farm pass (clean1|clean2).
                if len(parts) >= 6 and args.mode == "restore":
                    _c["objstate"] = parts[4]
                    _c["restore_step"] = int(float(parts[5]))
                if len(parts) >= 7 and parts[6].strip():
                    _c["tag"] = parts[6].strip()
                cells.append(_c)
        if args.max_cells:
            cells = cells[: args.max_cells]
    else:
        if not args.traj and abs(float(args.t)) > 1e-9:
            raise SystemExit("--traj is required in single-cell mode for t>0")
        cells = [{"selector": args.selector, "layout": args.layout, "t": args.t, "traj": args.traj}]

    if args.rerender:
        globals()["_RR_MANIFEST"] = _load_manifest(args.rerender_manifest)
        for _c in cells:
            _e = _manifest_entry(globals()["_RR_MANIFEST"], args.task, _c["selector"],
                                 _c["layout"], _c["t"], _c.get("tag") or "") or {}
            if _e.get("attempt"):
                _c["_rr_attempt"] = int(_e["attempt"])
        print(f"[rr] manifest entries={len(globals()['_RR_MANIFEST'])}", flush=True)
    print(f"[tko] MODE {args.mode} task={args.task} cells={len(cells)} "
          f"restore_columns={'USED' if args.mode == 'restore' else 'IGNORED'} "
          f"traj={'used' if args.mode == 'replay' else 'diagnostic-only'}", flush=True)

    n_ok = n_fail = n_skip = 0
    t_batch = time.time()
    for cell in cells:
        _t = cell.get("tag") or ""
        _ob = os.path.join(args.out, _t) if _t else args.out
        out_dir = os.path.join(_ob, args.task, f"selector{int(cell['selector'])}",
                               f"layout{int(cell['layout'])}", f"t{float(cell['t']):g}")
        print(f"[tko] CELLSTART {args.task} s{cell['selector']} l{cell['layout']} "
              f"t{cell['t']} cells_done_this_proc={_N_CELLS}", flush=True)
        # B3 extension: cheap restart. A cell that already has a *final* b3
        # outcome (success, or all 3 attempts used) is not recomputed; a cell
        # whose best_of_3.json only records an infrastructure abort is retried.
        if os.environ.get("RD_TKO_SKIP_DONE", "1").strip().lower() not in ("0", "false", "no"):
            _bj = os.path.join(out_dir, "best_of_3.json")
            if os.path.exists(_bj):
                try:
                    _b = json.load(open(_bj))
                except Exception:
                    _b = None
                if _b is not None and (bool(_b.get("success")) or int(_b.get("attempts") or 0) >= 3):
                    print(f"[tko] CELLDONE {out_dir} success={_b.get('success')} "
                          f"attempts={_b.get('attempts')} -> skip", flush=True)
                    n_skip += 1
                    continue
        if args.claim and not claim_cell(out_dir):
            print(f"[tko] CELLSKIP {out_dir} (live claim elsewhere)", flush=True)
            n_skip += 1
            continue
        try:
            run_cell(cell)
            n_ok += 1
            print(f"[tko] CELLEND {out_dir}", flush=True)
        except Exception:
            n_fail += 1
            print(f"[tko] CELLFAIL {out_dir}", flush=True)
            traceback.print_exc()
        finally:
            if args.claim:
                release_cell(out_dir)

    print(f"[tko] BATCH SUMMARY cells={len(cells)} ok={n_ok} fail={n_fail} skip={n_skip} "
          f"batch_wall={time.time() - t_batch:.0f}s env_build={_ENV_BUILD_S:.0f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        try:
            env.close()
        except Exception:
            pass
        simulation_app.close()

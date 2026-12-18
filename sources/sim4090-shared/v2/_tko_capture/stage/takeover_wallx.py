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

# expert suffix can be slow (agent planning); per-process hard cap handled by
# the caller's `timeout`; the per-request WS timeout is below.
faulthandler.dump_traceback_later(240, repeat=True, exit=False)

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
# ---- object-state restore mode (takeover without replay) -----------------
# New mode: instead of replaying the logged prefix into a re-instantiated
# (randomised, re-settled) scene, teleport every object + the robot to the exact
# state recorded by `farm_rollout.py --objstate`, then hand over to the expert.
# The prefix actions are NOT resent (that is the whole point: replay cannot
# reproduce object poses because the scene is re-instantiated on reset).
parser.add_argument("--restore-objstate", default=None,
                    help="path to objstate.npz (recorded by farm_rollout.py --objstate); "
                         "enables restore mode (prefix replay is skipped)")
parser.add_argument("--restore-objstate-dir", default=None,
                    help="batch mode: root directory holding one objstate.npz per cell, laid out "
                         "as <dir>/<task>/selector<S>/layout<L>/objstate.npz (same layout as "
                         "--out of farm_rollout.py). Mutually exclusive with --restore-objstate.")
parser.add_argument("--restore-step", type=int, default=None,
                    help="takeover step recorded in objstate.npz (= switch_step = round(t*L)). "
                         "Omit it (or pass a negative value) in batch mode: it is then derived "
                         "per cell from that cell's t and --L.")
parser.add_argument("--restore-settle", type=int, default=0,
                    help="physics steps after the teleport before expert inference (default 0: the "
                         "restored state is already a legal rollout state, and suffix frame 0 must "
                         "stay aligned with the rollout's switch frame)")
parser.add_argument("--restore-skip", default="",
                    help="comma list of object types NOT to restore (e.g. 'garment,fluid'). "
                         "Default: restore everything recorded. Cloth restore is verified to work "
                         "on this build (fold_clothes canary 0.09%% strong-diff vs 2.60%% replay), "
                         "so only use this for debugging.")
parser.add_argument("--restore-warmup", type=int, default=8,
                    help="render-only passes after the teleport so the denoiser/TAA history "
                         "converges on the restored scene (no physics is advanced). The rollout "
                         "frame comes from a steady render stream, so without this the first "
                         "suffix frame keeps a temporal ghost of the pre-teleport scene.")
parser.add_argument("--dump-frames", default=None,
                    help="directory for lossless cam_head PNG dumps of the restore phases "
                         "(gate input: restored / settled frames)")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
try:
    args._objstate_auto = (str(args.restore_objstate) == "auto")
except Exception:
    args._objstate_auto = False

# Optional Kit overrides via env (e.g. pin the renderer/physics GPU on a node
# whose 8 GPUs are shared with other tenants; the x1pro "known good" launch
# script always pins these, RoboDojo historically did not):
#   RD_KIT_ARGS="--/renderer/activeGpu=1 --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false ..."
# RD_TKO_RESTORE_ONLY=1 -> build env + restore + dump frames + exit (canary
# gate; no expert policy server needed).
_RESTORE_ONLY = os.environ.get("RD_TKO_RESTORE_ONLY", "0").strip().lower() not in (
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
if _RESTORE_ONLY:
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

if _RESTORE_ONLY:  # canary: no expert server, and reset() pings the client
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
                           tag=""):
    """Teleport every object + the target robots to the recorded state of `step`.

    Returns ``(report, data, meta)``.  The robot joint targets are pinned to the
    restored pose before the settling steps, so the position controller holds
    the pose instead of yanking the arm back to the init state.
    """
    import objstate as _objstate

    if not os.path.exists(objstate_path):
        raise SystemExit(f"--restore-objstate not found: {objstate_path}")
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
    report = _objstate.restore_objstate(
        env.scene_manager, data, row, env_idx=0,
        robot_manager=rm, robots=robots, verbose=True, strict=True,
        skip_types=[x for x in str(getattr(args, "restore_skip", "") or "").split(",") if x.strip()],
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

# --------------------------------------------------------------------------
# TAKEOVER CAPTURE (TAKEOVER_CAPTURE_SPEC.md v1) -- additive, RD_TKO_CAPTURE=1
# --------------------------------------------------------------------------
_TKO_CAP = None


def _tko_capture_point(env, robots, out_dir, attempt, switch_step, anchor_step=None,
                       objdata=None, next_action=None, extra_meta=None):
    """restore done -> dump `attempt<N>_objstate_takeover.npz` -> §4 checks.

    Writes the single-frame snapshot (rigid/art/garment/fluid/robot/appearance +
    garment+fluid velocities + fluid Isosurface mesh + meta), runs the four
    TAKEOVER_CAPTURE_SPEC §4 checks and returns the block that goes into
    `attempt<N>_episode.json` as `objstate_takeover`.

    No-op (returns None) unless RD_TKO_CAPTURE=1, so the four production lines
    are byte-equivalent with the flag off.  The snapshot itself only reads the
    live scene -- it cannot perturb the rollout.
    """
    global _TKO_CAP
    import objstate as _objstate

    if not _objstate.capture_enabled():
        return None
    tag = "attempt%d" % int(attempt)
    npz_path = os.path.join(out_dir, tag + "_objstate_takeover.npz")
    meta = {
        "driver": os.path.basename(os.path.abspath(__file__)),
        "argv": list(sys.argv), "host": os.uname().nodename, "pid": os.getpid(),
        "task": args.task, "selector": int(args.selector), "layout": int(args.layout),
        "t": float(args.t), "task_L": int(args.L),
        "E_frame": int(round(float(args.t) * int(args.L))),
        "policy": os.environ.get("RD_POLICY", ""),
        "seed": os.environ.get("ROBODOJO_RUN_ID", ""),
        "switch_step": int(switch_step),
        "anchor_step": (None if anchor_step is None else int(anchor_step)),
        "restore_only": bool(_RESTORE_ONLY),
    }
    meta.update(extra_meta or {})
    try:
        cap = _objstate.snapshot_takeover(env, int(switch_step), npz_path, robots=robots,
                                          archive=objdata, meta=meta, verbose=True)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        _TKO_CAP = {"path": os.path.basename(npz_path), "status": "capture_failed",
                    "error": "%s: %s" % (type(exc).__name__, exc)}
        return _TKO_CAP
    check4 = os.environ.get("RD_TKO_CAPTURE_CHECK4", "0").strip().lower() not in (
        "", "0", "false", "no")
    try:
        checks = _objstate.validate_capture(
            env, npz_path, robots=robots, archive=objdata,
            next_action=(next_action if check4 else None), verbose=True)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        checks = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
    cap["checks"] = checks
    cap["checks_ok"] = (bool(checks.get("position", {}).get("ok"))
                        and bool(checks.get("velocity", {}).get("ok"))
                        and bool(checks.get("isosurface", {}).get("ok")))
    block = {
        "path": os.path.basename(npz_path), "sha256": cap["sha256"],
        "n_rigid": cap["n_rigid"], "n_fluid": cap["n_fluid"],
        "n_particles": cap["n_particles"], "bytes": cap["bytes"],
        "has_velocities": cap["has_velocities"],
        "has_isosurface": cap["has_isosurface"],
        "velocity_modes": cap["velocity_modes"],
        "capture_status": "ok" if cap["checks_ok"] else "capture_invalid",
        "checks": {
            "position_ok": checks.get("position", {}).get("ok"),
            "position_max_abs": checks.get("position", {}).get("max_abs_overall"),
            "velocity_ok": checks.get("velocity", {}).get("ok"),
            "isosurface_ok": checks.get("isosurface", {}).get("ok"),
            "one_step_rms_mm": checks.get("one_step", {}).get("rms_mm"),
        },
    }
    _TKO_CAP = block
    for suffix, payload in (("_capture_checks.json", {"summary": block, "checks": checks}),
                            ("_objstate_takeover.json", block)):
        p = os.path.join(out_dir, tag + suffix)
        try:
            with open(p, "w") as f:
                json.dump(_objstate.json_safe(payload), f, indent=1)
        except Exception as exc:  # noqa: BLE001
            print("[tko] capture dump failed %s: %s" % (p, exc), flush=True)
    print("[tko] objstate_takeover " + json.dumps(_objstate.json_safe(block)), flush=True)
    return block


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
    """Save the 3-camera episode video; returns the list of local media files.

    EXDEV fix (2026-11-06): env.save_video renames a tmp mp4 under the *cwd*
    (ROOT/eval_result, yrfs) onto the target path, so writing straight to a
    node-local out/media dir raises [Errno 18].  Save under ROOT (same device as
    the tmp) and shutil.move the finished files to the media dir instead.
    """
    import glob as _glob
    import shutil as _shutil
    tmpdir = os.path.join(ROOT, "eval_result", "_tko_video_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    base = os.path.join(tmpdir, fname)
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


def run_cell(cell):
    global _N_CELLS
    selector = int(cell["selector"])
    layout = int(cell["layout"])
    t = float(cell["t"])
    traj = cell["traj"]

    restore_path = "auto" if getattr(args, "_objstate_auto", False) else args.restore_objstate
    if not restore_path and args.restore_objstate_dir:
        # two layouts are accepted, in order:
        #   <root>/<task>/selector<S>/layout<L>/t<T>/objstate.npz   (per-T dirs)
        #   <root>/<task>/selector<S>/layout<L>/objstate.npz        (one per episode,
        #       which is what farm_rollout.py --out writes; the T grid is stored
        #       inside the npz via --objstate-steps)
        _base = os.path.join(args.restore_objstate_dir, args.task,
                             f"selector{selector}", f"layout{layout}")
        _cand = [os.path.join(_base, f"t{t:g}", "objstate.npz"),
                 os.path.join(_base, "objstate.npz")]
        restore_path = next((c for c in _cand if os.path.exists(c)), _cand[1])
        print(f"[tko] objstate lookup: {restore_path} "
              f"({'found' if os.path.exists(restore_path) else 'MISSING'})", flush=True)
    restore_mode = bool(restore_path)
    if restore_mode:
        # switch step: None or negative = auto from this cell's T (required for
        # batch mode, where every row has its own t); explicit = single-cell override
        if args.restore_step is None or int(args.restore_step) < 0:
            switch_step = int(round(t * args.L))
            print(f"[tko] restore-step auto -> {switch_step} (T={t} L={args.L})", flush=True)
        else:
            switch_step = int(args.restore_step)
        if str(args.restore_objstate) == "auto":
            _auto_os = os.path.join(os.path.dirname(traj), "objstate.npz") if traj else None
            if not _auto_os or not os.path.exists(_auto_os):
                raise SystemExit(f"--restore-objstate auto: missing objstate.npz ({_auto_os})")
            restore_path = _auto_os
            print(f"[tko] restore objstate auto -> {_auto_os}", flush=True)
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
        prefix_acts, logged_state_at = load_prefix(traj)
        switch_step = min(int(round(t * args.L)), len(prefix_acts))
        clamped = switch_step < int(round(t * args.L))
    t0 = time.time()
    mc = env.model_client

    # Recovery budget (user 2026-10-28): a from-scratch success needs ~0.5L steps,
    # so a takeover at t=0.9 was previously left with only 0.1L — the late-T cliff
    # was largely a budget artifact. Extend the env cap to 2L: the expert gets
    # >= L steps from the switch point at any T. T itself stays defined by the
    # original L.
    env.step_lim = args.L if abs(t) < 1e-9 else 2 * args.L
    # RESTORE_STEPLIM_CAP (2026-11-06): restore-mode episodes only need
    # (L - switch) useful suffix steps; capping at that + margin saves 30-60%
    # wall time per cell on the failure path (opt-in, production line default off).
    if os.environ.get("RD_RESTORE_STEPLIM_CAP") not in (None, "", "0") and not abs(t) < 1e-9:
        _cap2 = int(args.L - switch_step) + 250
        if 0 < _cap2 < env.step_lim:
            print(f"[tko] RESTORE_STEPLIM_CAP: {env.step_lim} -> {_cap2} (L={args.L} switch={switch_step})", flush=True)
            env.step_lim = _cap2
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

    out_dir = os.path.join(args.out, args.task, f"selector{selector}",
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
    _ma = max(1, min(3, int(os.environ.get("WALLX_MAX_ATTEMPTS", "3") or "3")))
    if _ma == 1 and not os.environ.get("WALLX_ALLOW_A1"):
        print("[tko] WARN WALLX_MAX_ATTEMPTS=1 overridden to 2 (a1 disabled by policy; set WALLX_ALLOW_A1=1 to force a1)", flush=True)
        _ma = 2
    _max_attempts = _ma
    for attempt in range(1, _max_attempts + 1):  # sequential best-of-3: stop at first success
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
                    print(f"[tko] SCENE_FAMILY_FIX: family {_cur} -> {_want_fam} layout={layout} scene_json={_si.get('scene_layout')}", flush=True)
        except Exception as _sf_err:
            print(f"[tko] SCENE_FAMILY_FIX failed: {_sf_err}", flush=True)
        env.reset(seed=[layout])
        if hasattr(env, "run_reward"):
            env.run_reward()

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
            print(f"[tko] restore mode: {restore_path} -> step {switch_step} "
                  f"(settle={args.restore_settle})", flush=True)
            restore_report, _objdata = _restore_scene_to_step(
                env, ALL_ROBOTS, restore_path, switch_step,
                args.restore_settle, dump_dir=_dump_dir, tag=f"attempt{attempt}_",
            )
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
                        env, max_passes=8, min_passes=2, verbose=False)
                print(f"[tko] warm-converge {json.dumps(_wc)}", flush=True)
            except Exception as _wc_err:  # noqa: BLE001
                print(f"[tko] warm-converge failed: {_wc_err}", flush=True)
        # --- TAKEOVER CAPTURE (spec v1): restore done -> capture -> first expert action
        _tko_next_act = None
        try:
            if prefix_acts and int(switch_step) < len(prefix_acts):
                _tko_next_act = prefix_acts[int(switch_step)]
        except Exception:  # noqa: BLE001
            _tko_next_act = None
        _tko_capture_point(env, ALL_ROBOTS, out_dir, attempt, switch_step,
                           anchor_step=(_anchor if restore_mode else None),
                           objdata=(_objdata if restore_mode else None),
                           next_action=_tko_next_act)
        if _RESTORE_ONLY:
            ep = {
                "task": args.task, "selector": selector, "layout": layout,
                "t": t, "L": args.L, "switch_step": switch_step,
                "status": "restore_only", "mode": "restore",
                "restore_objstate": restore_path, "restore_settle": args.restore_settle,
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
            "restore_objstate": restore_path,
            "restore_settle": int(args.restore_settle) if restore_mode else None,
            "restore_report": restore_report,
            "infer_count": len(_infer_ms),
            "infer_ms_mean": round(sum(_infer_ms) / len(_infer_ms), 1) if _infer_ms else None,
            "infer_ms_max": round(max(_infer_ms), 1) if _infer_ms else None,
            "wallx_chunk": 32, "wallx_replan": 16,
            "wall_s": round(time.time() - t0, 1),
        }
        if _TKO_CAP is not None:
            ep["objstate_takeover"] = _TKO_CAP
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
                cells.append({"selector": parts[0], "layout": parts[1], "t": parts[2],
                              "traj": parts[3]})
        if args.max_cells:
            cells = cells[: args.max_cells]
    else:
        if not args.traj and abs(float(args.t)) > 1e-9:
            raise SystemExit("--traj is required in single-cell mode for t>0")
        cells = [{"selector": args.selector, "layout": args.layout, "t": args.t, "traj": args.traj}]

    n_ok = n_fail = n_skip = 0
    t_batch = time.time()
    for cell in cells:
        out_dir = os.path.join(args.out, args.task, f"selector{int(cell['selector'])}",
                               f"layout{int(cell['layout'])}", f"t{float(cell['t']):g}")
        print(f"[tko] CELLSTART {args.task} s{cell['selector']} l{cell['layout']} "
              f"t{cell['t']} cells_done_this_proc={_N_CELLS}", flush=True)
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

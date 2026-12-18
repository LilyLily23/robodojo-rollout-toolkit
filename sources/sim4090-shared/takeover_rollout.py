#!/usr/bin/env python
"""TimingValue-RD S3 takeover rollout (single seed, single T) -- single or BATCH.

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
parser.add_argument("--t-units", default=os.environ.get("RD_CELLS_T_UNITS", "frac"),
                    choices=["frac", "steps"],
                    help="cells-file col3 units: fraction of L (frac) or absolute env steps (steps)")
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


print(f"[tko] building env task={args.task} ...", flush=True)
_t0 = time.time()
env = ee.create_eval_env(env_cfg, simulation_app)
_ENV_BUILD_S = time.time() - _t0
print(f"[tko] env built in {_ENV_BUILD_S:.0f}s", flush=True)
rm = env.robot_manager
robots = [r for r in rm.robot_list if r.type == "target"]
ARM_KEYS = [rm.process_name(r.arm_name) for r in robots]
GRIP_KEYS = [rm.process_name(r.gripper_name) for r in robots]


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
            return _pid_alive(int(parts[1]))
        except ValueError:
            return False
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


def prefix_len(traj_path):
    """Number of replayable prefix actions in a trajectory npz (0 if unreadable).

    n1-expert 2026-10-30: used by the clamp guard in the batch loop. A T>0 cell
    whose recorded prefix is much shorter than t*L would silently run as a
    DIFFERENT (smaller) T and land a mislabeled datapoint (seen 2026-10-30 with
    build_tower + a general_pickup traj: nominal 0.5L clamped to 0.19L).
    """
    try:
        z = np.load(traj_path, allow_pickle=True)
        for k in z.files:
            return int(len(z[k]))
    except Exception:
        pass
    return 0


def claim_cell(out_dir):
    """True if this process may run the cell. Mirrors run_tcurve.sh semantics:
    live claim -> skip; dead/stale claim -> reclaim; unfinished leftovers are
    always cleaned so the cell can never be a hybrid of two rollouts."""
    os.makedirs(out_dir, exist_ok=True)
    # n1-expert 2026-10-30: cells refused by the clamp guard must never be retried
    # by a later batch (the prefix is too short for the nominal T -> mislabeled).
    if os.path.exists(os.path.join(out_dir, ".refused_clamped")):
        return False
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
def _recover_stream_videos(med_dir, tag):
    """EXDEV fallback: copy camera mp4s straight out of the Isaac stream dir."""
    import glob as _glob
    import shutil as _shutil
    pats = [
        os.path.join("eval_result", "**", tag + "*_cam_*.mp4"),
        os.path.join("eval_result", "**", "*_cam_*.mp4"),
    ]
    got = []
    for pat in pats:
        for f in _glob.glob(pat, recursive=True):
            try:
                dst = os.path.join(med_dir, os.path.basename(f))
                os.makedirs(med_dir, exist_ok=True)
                _shutil.copy2(f, dst)
                got.append(dst)
            except Exception as e:
                print(f"[tko] recover copy failed {f}: {e}", flush=True)
        if got:
            break
    if got:
        print(f"[tko] recovered {len(got)} stream videos -> {med_dir}", flush=True)
    return got


def _save_episode_videos(env, fname, tag, out_dir, med_dir):
    """Save the 3-camera episode video; returns the list of local media files."""
    import glob as _glob
    import shutil as _shutil
    if os.path.abspath(out_dir) == os.path.abspath(med_dir):
        try:
            env.save_video(0, os.path.join(med_dir, fname), tag)
        except Exception as e:
            print(f"[tko] save_video failed: {e}", flush=True)
            return _recover_stream_videos(med_dir, tag)
        return []
    base = os.path.join(out_dir, fname)
    try:
        env.save_video(0, base, tag)
    except Exception as e:
        print(f"[tko] save_video failed: {e}", flush=True)
        return _recover_stream_videos(med_dir, tag)
    moved = []
    for f in _glob.glob(base[:-4] + "_cam_*.mp4"):
        dst = os.path.join(med_dir, os.path.basename(f))
        try:
            _shutil.move(f, dst)
            moved.append(dst)
        except Exception as e:
            print(f"[tko] video move failed {f} -> {dst}: {e}", flush=True)
    return moved


_STOP_REQUESTED = False   # Lead 2026-11-02: graceful stop -- finish current cell, then exit


def _on_term(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print("[tko] STOP_REQUESTED signal=%d -- will exit after current cell (graceful)" % signum, flush=True)


try:
    import signal as _signal
    _signal.signal(_signal.SIGTERM, _on_term)
    _signal.signal(_signal.SIGINT, _on_term)
except Exception:
    pass


_PROC_T0 = time.time()   # worker age anchor (for CELLABORT leakage analysis, Lead 2026-11-02)


def run_cell(cell):
    global _N_CELLS
    selector = int(cell["selector"])
    layout = int(cell["layout"])
    t = float(cell["t"])
    traj = cell["traj"]

    # metadata for the VLA1 training manifest: md5 of the pi0.5 traj this cell came from
    def _md5f(path):
        import hashlib
        h = hashlib.md5()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    try:
        _traj_md5 = _md5f(traj)
    except Exception:
        _traj_md5 = ""
    prefix_acts, logged_state_at = load_prefix(traj)
    # --- protocol A-ii (n1-expert 2026-10-30): deliberately perturb the last N
    # prefix joint targets by uniform(-sigma, +sigma) so the expert starts from a
    # slightly different state. If the expert's first action chunk does not change,
    # the expert is open-loop (ignores the takeover state). sigma in rad.
    _pnoise = float(os.environ.get("RD_PREFIX_NOISE", "0") or 0)
    if _pnoise > 0 and prefix_acts:
        _psteps = max(1, int(os.environ.get("RD_PREFIX_NOISE_STEPS", "5")))
        _rng = np.random.default_rng(int(os.environ.get("RD_PREFIX_NOISE_SEED", "0")))
        for _i in range(max(0, len(prefix_acts) - _psteps), len(prefix_acts)):
            _a = prefix_acts[_i]
            for _k in ARM_KEYS:
                if _k in _a:
                    _a[_k] = (_rng.uniform(-_pnoise, _pnoise, size=len(_a[_k]))
                              + np.asarray(_a[_k], dtype=np.float64)).tolist()
        print(f"[tko] A-ii prefix noise +-{_pnoise} rad on last {_psteps} steps", flush=True)
    _target_switch = int(cell.get("T_steps") or round(t * args.L))
    switch_step = min(_target_switch, len(prefix_acts))
    clamped = switch_step < _target_switch
    t0 = time.time()
    mc = env.model_client

    # Recovery budget (user 2026-10-28): a from-scratch success needs ~0.5L steps,
    # so a takeover at t=0.9 was previously left with only 0.1L — the late-T cliff
    # was largely a budget artifact. Extend the env cap to 2L: the expert gets
    # >= L steps from the switch point at any T. T itself stays defined by the
    # original L.
    # production DAgger runs can shorten the failure budget: failed takeovers otherwise
    # burn the full 2L steps (e.g. make_kong 1200). Successes always end well before L.
    _plf = float(os.environ.get("RD_STEP_LIM_FACTOR", "2.0") or 2.0)
    env.step_lim = int(round(_plf * args.L))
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

    # offset experiment: per-offset root (Lead 2026-11-01) -- out/<offset>/{task}/selector../layout../t..
    _off_map = {-20: "pre20", -10: "pre10", 0: "at", 10: "post10"}
    _off = cell.get("offset_steps")
    _exp = (cell.get("exp") or "").strip()
    _offdir = _off_map.get(int(_off)) if (_exp == "offset" and _off is not None) else None
    if _offdir:
        out_dir = os.path.join(args.out, _offdir, args.task, f"selector{selector}",
                               f"layout{layout}", f"t{t:g}")
    else:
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
    _max_attempts = max(1, int(os.environ.get("RD_MAX_ATTEMPTS", "3")))
    for attempt in range(1, 1 + _max_attempts):  # sequential best-of-N: stop at first success
        # SCENE_FAMILY_FIX (Lead 2026-11-05): scene family follows cell selector.
        try:
            _sm = getattr(env, "seed_manager", None)
            _force_fam = os.environ.get("RD_FORCE_SCENE_FAMILY")
            _want_fam = int(_force_fam) if _force_fam not in (None, "") else int(selector)
            if _sm is not None:
                _cur = int(_sm.config.get("seed", 0))
                if _want_fam != _cur:
                    _sm.config["seed"] = _want_fam
                    _sm.init_eval()
                    _si = {}
                    try:
                        _si = _sm.seed_info.get(int(layout)) or {}
                    except Exception:
                        pass
                    print(f"[tko] SCENE_FAMILY_FIX: family {_cur} -> {_want_fam} layout={layout} scene_json={_si.get('scene_layout')}", flush=True)
        except Exception as _sf_err:
            print(f"[tko] SCENE_FAMILY_FIX failed: {_sf_err}", flush=True)
        env.reset(seed=[layout])
        if hasattr(env, "run_reward"):
            env.run_reward()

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
        if ended_early:
            print(f"[tko] episode ended during prefix replay at step {i}", flush=True)
            ep = {
                "task": args.task, "selector": selector, "layout": layout,
                "t": t, "L": args.L, "switch_step": switch_step, "clamped": clamped,
                "status": "prefix_ended_early", "prefix_end_step": int(env.take_action_cnt[0]),
                "attempt": attempt,
                "exp": cell.get("exp", ""), "offset": cell.get("offset_steps"),
                "t_annot": (cell.get("t_annot_steps") / float(args.L) if cell.get("t_annot_steps") is not None else None),
                "t_annot_steps": cell.get("t_annot_steps"), "T_steps": switch_step,
            }
            with open(os.path.join(out_dir, f"attempt{attempt}_episode.json"), "w") as f:
                json.dump(ep, f, indent=2)
            attempt_results.append(ep)
            final_attempt = ep
            break  # layout itself is unfarmable from this T; retrying cannot help

        # --- replay-consistency covariate ---
        if switch_step > 0:
            realized = [np.asarray(rm.get_joint(r)[0], dtype=np.float64) for r in robots]
            logged = [np.asarray(x, dtype=np.float64) for x in logged_state_at(switch_step - 1)]
            replay_dev = float(max(np.abs(a - b).max() for a, b in zip(realized, logged)))
        else:
            replay_dev = None
        # Per-attempt client identity. The VPP2 policy server keeps observation
        # history + last_obs per client key (`_bind_client`), and `get_action`
        # CLEARS the active client when it is called without obs -- so the id must
        # also be sent on get_action, otherwise update_obs stores under the client
        # key while get_action reads the legacy (None, None) slot (stale history =>
        # expert conditioned on frames from an unrelated episode; observed as
        # t=0 expert failures with final_score=0).
        client_id = (
            f"{args.task}-s{selector}-l{layout}-t{t:g}-a{attempt}-"
            f"{os.environ.get('ROBODOJO_RUN_ID', 'run')}"
        )
        _client_obs = {"env_idx": 0, "_vpp2_client_id": client_id}
        try:
            # Explicit episode reset for this client (VPP2 model implements it;
            # stateless adapters may not -> ignore the error and rely on update_obs).
            mc.call(func_name="reset_client", obs=dict(_client_obs))
            print(f"[tko] reset_client ok id={client_id}", flush=True)
        except Exception as exc:
            # Servers without per-client isolation (e.g. WorldScape-R2SI: one
            # stateful session per server, no reset_client) still need their
            # chunk/history cleared between attempts -- otherwise the first
            # get_action of the next attempt raises "Cannot predict before the
            # previously returned chunk is complete". With one client per server
            # a global reset is safe.
            print(f"[tko] reset_client unsupported ({type(exc).__name__}), trying global reset", flush=True)
            try:
                mc.call(func_name="reset")
                print("[tko] global reset ok", flush=True)
            except Exception as exc2:
                print(f"[tko] global reset unsupported ({type(exc2).__name__}), continuing", flush=True)
        score_at_T = cur_score(env)
        print(f"[tko] attempt{attempt} switch@{switch_step} score_at_T={score_at_T} replay_dev={replay_dev}", flush=True)

        # --- optional settling hold (n1-expert 2026-10-30) ---
        # Re-send the last prefix target for N steps so residual joint velocity is
        # zeroed before the expert starts. Discriminates "expert is brittle to a
        # moving / mid-state start" from "scene is physically destroyed".
        _hold_steps = max(0, int(os.environ.get("RD_HOLD_STEPS", "0")))
        if _hold_steps and switch_step > 0 and prefix_acts:
            _hold_act = prefix_acts[switch_step - 1]
            for _hs in range(_hold_steps):
                env.take_action(_hold_act)
                env.get_obs()
                if env.is_episode_end():
                    break
            print(f"[tko] hold {_hold_steps} steps done take_action_cnt={env.take_action_cnt[0]}", flush=True)

        # --- expert takeover (actions logged with their own keys) ---
        suffix_acts, states, ees = [], [], []
        step = switch_step
        while not env.is_episode_end() and step < env.step_lim:
            _t = _tp()
            _obs_raw = env.get_obs()
            if os.environ.get("RD_DUMP_OBS") and not _obs_dumped[0]:
                # one-shot dump of the RAW observation (before transport shrink) so the
                # expert side can verify exactly what the policy sees (images/state/
                # instruction). Used to validate RD_OBS_SHRINK equivalence end-to-end.
                try:
                    _dump = {"instruction": np.array([str(_obs_raw.get("instruction", ""))]),
                             "shrink": np.array([int(os.environ.get("RD_OBS_SHRINK", "1"))])}
                    for _cam, _cd in (_obs_raw.get("vision") or {}).items():
                        _c = (_cd or {}).get("color")
                        if _c is not None:
                            _dump[f"img_{_cam}"] = np.asarray(_c).copy()
                    for _k, _v in (_obs_raw.get("state") or {}).items():
                        _dump[f"state_{_k}"] = np.asarray(_v).copy()
                    np.savez_compressed(os.environ["RD_DUMP_OBS"], **_dump)
                    print(f"[tko] dumped raw obs -> {os.environ['RD_DUMP_OBS']}", flush=True)
                except Exception as _e:
                    print(f"[tko] obs dump failed: {_e}", flush=True)
                _obs_dumped[0] = True
            obs = shrink_obs(_obs_raw)
            _PROF_ACC["obs"] += _tp() - _t; _t = _tp()
            obs["_vpp2_client_id"] = client_id
            mc.call(func_name="update_obs", obs=obs)
            _PROF_ACC["upd"] += _tp() - _t; _t = _tp()
            actions = mc.call(func_name="get_action", obs=dict(_client_obs))
            _PROF_ACC["get"] += _tp() - _t; _t = _tp()
            for _ai, action in enumerate(actions):
                for _rep in range(action_repeat):
                    env.take_action(action)
                    suffix_acts.append(
                        {k: list(map(float, np.atleast_1d(v))) for k, v in action.items()
                         if isinstance(v, (list, tuple, np.ndarray))}
                    )
                    states.append([np.asarray(rm.get_joint(r)[0], dtype=np.float64).tolist() for r in robots])
                    ees.append(
                        [
                            np.asarray(rm.get_real_endpose(r, env_idx_list=[0], is_relative=False)[0], dtype=np.float64).tolist()
                            for r in robots
                        ]
                    )
                    step += 1
                    _PROF_ACC["act"] += _tp() - _t
                    _PROF_ACC["n"] += 1
                    if _PROF and _PROF_ACC["n"] % 50 == 0:
                        _prof_report(f"step={step}")
                    if env.is_episode_end():
                        break
                    _t = _tp()
                    obs = shrink_obs(env.get_obs())
                    _PROF_ACC["obs"] += _tp() - _t
                    # upload one obs per expert *action* (not per repeated env step)
                    send_obs = (_rep == action_repeat - 1) or env.is_episode_end()
                    if send_obs and (obs_interval == 1 or (step - switch_step) % obs_interval == 0):
                        _t = _tp()
                        obs["_vpp2_client_id"] = client_id
                        mc.call(func_name="update_obs", obs=obs)
                        _PROF_ACC["upd"] += _tp() - _t
                if env.is_episode_end():
                    break
                # Official expert-loop convention (WorldScape deploy.py): do NOT upload
                # an observation after the last action of a chunk - the next iteration's
                # top-of-loop obs IS the chunk's final observation, so each chunk carries
                # exactly len(actions) obs. Extra obs breaks stateful servers' 24/48-obs
                # contract (seen as WsError: Policy request failed at the chunk boundary).
                if _skip_last_obs and _ai + 1 == len(actions):
                    break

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
            "hold_steps": _hold_steps,
            "prefix_noise": (float(os.environ.get("RD_PREFIX_NOISE", "0") or 0)),
            "traj": str(traj),
            "traj_md5": _traj_md5,
            "T_over_L": t,
            "task_L": args.L,
            "T_steps": switch_step,
            "exp": cell.get("exp", ""),
            "offset": cell.get("offset_steps"),
            "t_annot": (cell.get("t_annot_steps") / float(args.L) if cell.get("t_annot_steps") is not None else None),
            "t_annot_steps": cell.get("t_annot_steps"),
            "policy_prefix_steps": switch_step,
            "expert_success": bool(env.success[0]),
            "media_root": os.environ.get("RD_MEDIA_ROOT", ""),
            "expert_model": (os.environ.get("RD_EXPERT_MODEL") or
                             ("wallx" if int(args.server) in (6020, 6027, 6028) else "vpp2")),
            "expert_quality": os.environ.get("RD_EXPERT_QUALITY", ""),
            "source": ("local" if "/farm_sync/local" in str(traj) else
                       ("node2" if "/farm_sync/node2" in str(traj) else
                        ("node1" if "/farm_sync/node1" in str(traj) else "?"))),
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
                if not parts or parts[0].startswith("#"):
                    continue  # plan/list files carry '#' comment headers
                if len(parts) < 4:
                    continue
                if args.t_units == "steps":
                    _T = int(float(parts[2])); _t = _T / float(args.L)
                else:
                    _t = float(parts[2]); _T = int(round(_t * args.L))
                _tann = int(float(parts[4])) if len(parts) >= 5 and parts[4] not in ("", "-") else None
                cells.append({"selector": parts[0], "layout": parts[1], "t": _t, "traj": parts[3],
                              "T_steps": _T, "t_annot_steps": _tann,
                              "offset_steps": (_T - _tann) if _tann is not None else None,
                              "exp": os.environ.get("RD_EXP", "")})
        if args.max_cells:
            cells = cells[: args.max_cells]
    else:
        if not args.traj:
            raise SystemExit("--traj is required in single-cell mode")
        cells = [{"selector": args.selector, "layout": args.layout, "t": args.t, "traj": args.traj,
                  "T_steps": None, "t_annot_steps": None, "offset_steps": None,
                  "exp": os.environ.get("RD_EXP", "")}]

    n_ok = n_fail = n_skip = 0
    t_batch = time.time()
    for cell in cells:
        out_dir = os.path.join(args.out, args.task, f"selector{int(cell['selector'])}",
                               f"layout{int(cell['layout'])}", f"t{float(cell['t']):g}")
        print(f"[tko] CELLSTART {args.task} s{cell['selector']} l{cell['layout']} "
              f"t{cell['t']} cells_done_this_proc={_N_CELLS}", flush=True)
        # n1-expert 2026-10-30: clamp guard -- refuse to land a datapoint whose
        # switch point cannot be honoured (deviation > 5% of t*L).
        if args.L and float(cell["t"]) > 0:
            _exp = int(round(float(cell["t"]) * args.L))
            _plen = prefix_len(cell["traj"])
            if _plen < 0.95 * _exp:
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, ".refused_clamped"), "w") as _rf:
                    _rf.write("prefix_len %d expected_switch %d t %s L %s\n"
                              % (_plen, _exp, cell["t"], args.L))
                print(f"[tko] CELLREFUSE {out_dir} clamp: prefix_len={_plen} < "
                      f"0.95*expected={0.95 * _exp:.0f} (t={cell['t']}, L={args.L})", flush=True)
                n_skip += 1
                continue
        if args.claim and not claim_cell(out_dir):
            print(f"[tko] CELLSKIP {out_dir} (live claim elsewhere)", flush=True)
            n_skip += 1
            continue
        _t_cell0 = time.time()
        try:
            run_cell(cell)
            n_ok += 1
            print(f"[tko] CELLEND {out_dir}", flush=True)
        except Exception as _exc:
            n_fail += 1
            print(f"[tko] CELLFAIL {out_dir}", flush=True)
            traceback.print_exc()
            # Lead 2026-11-02: aborted cells must be visible -> one jsonl line per abort
            try:
                import json as _json
                os.makedirs("/opt/rd_home/logs", exist_ok=True)
                with open("/opt/rd_home/logs/cell_abort.jsonl", "a") as _af:
                    _af.write(_json.dumps({
                        "event": "CELLABORT", "task": args.task,
                        "selector": int(cell["selector"]), "layout": int(cell["layout"]),
                        "t": float(cell["t"]),
                        "duration_s": round(time.time() - _t_cell0, 1),
                        "reason": type(_exc).__name__, "msg": str(_exc)[:200],
                        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "run_id": os.environ.get("ROBODOJO_RUN_ID"),
                        "out_dir": out_dir, "ts": int(time.time()),
                        "worker_uptime_s": round(time.time() - _PROC_T0, 1),
                        "cells_done_this_proc": _N_CELLS,
                    }) + "\n")
            except Exception:
                pass
        finally:
            if args.claim:
                release_cell(out_dir)
        if _STOP_REQUESTED:
            print("[tko] STOPPED_GRACEFULLY after %d cells (no truncated video)" % _N_CELLS, flush=True)
            return

    _recycle = int(os.environ.get("RD_RECYCLE_CELLS", "0") or 0)
    if _recycle and _N_CELLS >= _recycle:
        print(f"[tko] RECYCLE after {_N_CELLS} cells (RD_RECYCLE_CELLS={_recycle}) -- exit for supervisor relaunch", flush=True)
        try:
            env.close()
        except Exception:
            pass
        simulation_app.close()
        os._exit(0)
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

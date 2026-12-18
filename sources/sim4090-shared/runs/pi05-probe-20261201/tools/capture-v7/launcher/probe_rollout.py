#!/usr/bin/env python3
"""Plan and collect two autonomous RoboDojo rounds with Pi-05 probe features."""

import argparse
from contextlib import contextmanager
import fcntl
import itertools
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
from threading import Event, Thread
import time


HERE = Path(__file__).resolve().parent
SUITE = Path.home() / "Projects/Sim"
DATA = Path("/shared/public/hehexie/Sim")
CHECKPOINT = "RoboDojo-sim-arx_x5-joint-0/59999"
LOW_MEMORY_FRACTION = 0.275
GPU_OOM_MARKERS = (
    b"cudaErrorMemoryAllocation",
    b"CUDA_ERROR_OUT_OF_MEMORY",
    b"ERROR_OUT_OF_DEVICE_MEMORY",
    b"Not enough GPU memory available to create a PhysicsScene",
    b"PxgCudaDeviceMemoryAllocator failed to allocate memory",
)
TASKS = {
    "build_tower": 55,
    "fold_clothes": 55,
    "pour_liquid_into_cup": 55,
    "put_bottles_into_dustbin": 55,
    "stack_bowls": 55,
    "make_kong": 65,
}
GRID = [(task, selector, layout) for task, size in TASKS.items()
        for selector in range(3) for layout in range(size)]


def make_plan(args):
    with args.historical.open() as handle:
        rows = [(task, int(selector), int(layout))
                for task, selector, layout in (line.split() for line in handle)]
    if len(rows) != len(GRID) or set(rows) != set(GRID):
        raise ValueError("The historical manifest must contain the complete 1020-cell grid exactly once")
    seeds = {cell: index for index, cell in enumerate(GRID)}
    groups = []
    for round_number in ((3,) if args.canary else (3, 4)):
        for task, size in TASKS.items():
            group_cells = [(task, selector, layout) for selector in range(3) for layout in range(size)]
            if args.canary:
                group_cells = [(task, 0, 0), (task, 0, 1)]
            for begin in range(0, len(group_cells), args.cells_per_job):
                cells = group_cells[begin:begin + args.cells_per_job]
                group = {"task": task, "round": f"round-{round_number:02d}", "canary": args.canary,
                         "cells": [[selector, layout, (2026129000 if args.canary else 2026121000)
                                    + (round_number - 3) * len(GRID) + seeds[(task, selector, layout)]]
                                   for task, selector, layout in cells]}
                groups.append(group)
    with args.plan.open("x") as handle:
        for group in groups:
            print(json.dumps(group, separators=(",", ":")), file=handle)
    print(f"Planned {len(groups)} jobs and {sum(len(group['cells']) for group in groups)} episodes in {args.plan}")


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def start_policy(args, task, work, log, environment):
    source = args.suite / "projects/RoboDojo"
    policy = source / "XPolicyLab/policy/Pi_05"
    checkpoint = args.data / "pi05_ckpt" / CHECKPOINT
    tokenizer = args.data / "pi05_cache/big_vision/paligemma_tokenizer.model"
    cache = work / "policy-cache"
    openpi = cache / "openpi"
    (openpi / "big_vision").mkdir(parents=True, exist_ok=True)
    (work / "ready-port").unlink(missing_ok=True)
    for required in [tokenizer, checkpoint / "params/_METADATA", checkpoint / "params/manifest.ocdbt",
                     checkpoint / "assets/arx_x5_sim/norm_stats.json"]:
        if not required.is_file() or required.stat().st_size == 0:
            raise RuntimeError(f"Missing required policy asset: {required}")
    shutil.copyfile(tokenizer, openpi / "big_vision/paligemma_tokenizer.model")
    tmp = cache / "tmp"
    tmp.mkdir(exist_ok=True)
    policy_env = environment | {
        "PYTHONPATH": os.pathsep.join(map(str, (source, source / "XPolicyLab", policy / "openpi/src",
                                               policy / "openpi/packages/openpi-client/src", HERE.parent))),
        "OPENPI_DATA_HOME": str(openpi), "XDG_CACHE_HOME": str(cache), "TMPDIR": str(tmp),
        "HF_HOME": str(cache / "huggingface"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "CUDA_CACHE_PATH": str(cache / "cuda"), "JAX_PLATFORMS": "cuda",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": str(args.pi05_memory_fraction),
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
    }
    with log.open("ab") as handle:
        return subprocess.Popen([args.policy_python, "-Bu", HERE.parent / "policy" / "policy_server.py",
                                 source, checkpoint, task, work], cwd=policy, env=policy_env, stdout=handle,
                                stderr=subprocess.STDOUT)


def policy_port(process, work, specified_timeout):
    ready = work / "ready-port"
    until = time.monotonic() + specified_timeout
    while time.monotonic() < until:
        if process.poll() is not None:
            raise RuntimeError(f"Policy process {process.pid} exited with code {process.returncode}")
        if ready.is_file():
            port = int(ready.read_text())
            with socket.create_connection(("127.0.0.1", port), timeout=5):
                return port
        time.sleep(1)
    raise TimeoutError(f"Policy process {process.pid} did not start within {specified_timeout}s")


def verify(args, path, task, selector, layout, round_name, receipt=None):
    command = [args.verify_python, args.verifier, "verify-cell", "--cell", path, "--task", task,
               "--selector", str(selector), "--layout", str(layout), "--round", round_name]
    if receipt is not None:
        command += ["--receipt", receipt]
    subprocess.run(command, check=True)


class GpuOutOfMemoryError(RuntimeError):
    pass


def run_cell(args, group, cell, work, logs, environment, ensure_policy, *, memory_retry=False):
    task, round_name = group["task"], group["round"]
    selector, layout, seed = cell
    relative = Path(task) / f"selector{selector}" / f"layout{layout}"
    identity = f"{round_name}/{relative.as_posix()}"
    final = args.run / "raw" / identity
    receipt = args.run / ".raw-sync" / round_name / "cells" / relative.with_suffix(".json")
    lock_file = args.run / ".locks" / (identity + ".lock")
    with lock(lock_file):
        if final.exists():
            with (final / "episode.json").open() as handle:
                provenance = json.load(handle)["raw_rollout"]
            if provenance["policy_seed"] != seed or provenance["dataset"] != args.run.name:
                raise ValueError(f"The existing episode belongs to a different plan: {final}")
            verify(args, final, task, selector, layout, round_name, receipt)
            print(f"ALREADY COMPLETE {identity}", flush=True)
            return
        port = ensure_policy()
        seed_tmp = work / "episode-seed.tmp"
        seed_tmp.write_text(f"{seed}\n")
        seed_tmp.replace(work / "episode-seed")
        attempt = Path(tempfile.mkdtemp(prefix=f"s{selector}-l{layout}-", dir=work))
        sim_state = args.run / '.workstation-sim' if args.workstation else work / 'sim'
        sim_state.mkdir(exist_ok=True)
        output = attempt / relative
        probe_episode = work / "episode-probe.json"
        pending = probe_episode.with_suffix(".tmp")
        pending.write_text(json.dumps({"round": round_name, "task": task, "selector": selector,
                                       "layout": layout, "policy_seed": seed, "dataset": args.run.name,
                                       "probe_path": str(output / "probe")}) + "\n")
        pending.replace(probe_episode)
        cell_env = environment | {
            "RD_PROBE_EPISODE": str(probe_episode),
            "RD_PROBE_LEGACY_DRIVER": str(args.legacy_driver),
            "ROBODOJO_EVAL_ROOT": str(attempt / ".robodojo-eval"),
            "ROBODOJO_RUN_ID": f"raw_{work.name}_{round_name}_{task}_s{selector}_l{layout}",
        }
        command = ["timeout", "--kill-after=30s", f"{args.cell_timeout}s", "bash", HERE / "run-sim.sh",
                   args.sim_python, sim_state, args.driver, "--task", task, "--selector", str(selector),
                   "--layouts", str(layout), "--server", str(port), "--headless", "--enable_cameras",
                   "--out", attempt, "--objstate", "--objstate-every", "1", "--objstate-particles-every", "1"]
        suffix = "-memory-retry" if memory_retry else ""
        log = logs / f"s{selector}-l{layout}{suffix}.log"
        print(f"START {identity} seed={seed} scratch={attempt} log={log}", flush=True)
        with log.open("wb") as handle:
            result = subprocess.run(command, env=cell_env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            print(f"Simulator exited {result.returncode}; checking collected data for {identity}", flush=True)
        episode_path = output / "episode.json"
        with log.open("rb") as handle:
            if any(marker in line for line in handle for marker in GPU_OOM_MARKERS):
                raise GpuOutOfMemoryError(f"GPU memory exhausted during {identity}; see {log}")
        with episode_path.open() as handle:
            episode = json.load(handle)
        episode["raw_rollout"] = {"episode_id": identity, "round": round_name, "dataset": args.run.name,
                                 "policy": "pi05", "policy_checkpoint": CHECKPOINT,
                                 "policy_seed": seed, "takeover": False, "sim_version": args.sim_version}
        with episode_path.open("w") as handle:
            json.dump(episode, handle, indent=2)
            handle.write("\n")
        for path in output.iterdir():
            if path.is_file() and path.name in {"UNSTABLE_FAILS"}:
                path.rename(attempt / path.name)
        temp_receipt = attempt / "receipt.json"
        verify(args, output, task, selector, layout, round_name, temp_receipt)
        final.parent.mkdir(parents=True, exist_ok=True)
        receipt.parent.mkdir(parents=True, exist_ok=True)
        output.rename(final)
        temp_receipt.replace(receipt)
        shutil.rmtree(attempt)
        print(f"COMPLETE {identity}", flush=True)


@contextmanager
def gpu_telemetry(args, environment, logs):
    if args.workstation:
        identify = ['nvidia-smi', '-i', '0', '--query-gpu=uuid', '--format=csv,noheader']
    else:
        identify = [args.sim_python, '-B', args.suite / 'runtime/sim/cuda_uuid.py']
    uuid = subprocess.check_output(identify, env=environment, text=True).strip()
    if not uuid.startswith("GPU-"):
        raise ValueError(f"Unable to identify assigned CUDA device: {uuid}")
    command = ["nvidia-smi", "-i", uuid, "--query-gpu=memory.total,memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
    stop = Event()

    def monitor():
        with (logs / "gpu.csv").open("x", buffering=1) as handle:
            print("time_ns,gpu_uuid,total_mib,used_mib,utilization_pct", file=handle)
            while not stop.is_set():
                try:
                    sample = subprocess.check_output(command, text=True, timeout=5).strip().replace(", ", ",")
                    print(f"{time.time_ns()},{uuid},{sample}", file=handle)
                except (OSError, subprocess.SubprocessError) as error:
                    print(f"Telemetry failed on {uuid}: {error}", flush=True)
                stop.wait(2 if args.canary else 10)

    thread = Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=6)


def clean_work(path, scratch):
    if path.resolve(strict=True) != path or path.parent != scratch.resolve(strict=True) or path.is_symlink():
        raise ValueError(f"Unexpected working directory {path}")
    # Kit creates private screenshot/cache subdirectories with mode 0 on some nodes.
    for directory, subdirs, _ in os.walk(path, topdown=True, followlinks=False):
        root = Path(directory)
        for name in subdirs:
            child = root / name
            if not child.is_symlink() and child.stat().st_uid == os.getuid():
                child.chmod(child.stat().st_mode | 0o700)
    shutil.rmtree(path)


def worker(args):
    index = args.group if args.group is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    if index < 0:
        raise ValueError("Group index must be nonnegative")
    with args.plan.open() as handle:
        group = json.loads(next(itertools.islice(handle, index, None)))
    if group["canary"] != args.canary or ("canary" in args.run.name) != args.canary:
        raise ValueError("Use --canary with the canary plan and a run directory named for the canary")
    args.repo = (args.repo or args.suite / "projects/RoboDojo").resolve(strict=True)
    args.driver = (args.driver or HERE / "farm_sim62.py").resolve(strict=True)
    args.legacy_driver = (args.legacy_driver or args.data / "v2/farm_r1124/ops/farm_rollout_r1124.py").resolve(strict=True)
    args.policy_python = args.policy_python or args.suite / ".venv-pi05/bin/python"
    environment = dict(os.environ)
    for key in ("RD_FARM_FORCE_RERUN", "RD_MEDIA_ROOT", "RD_KIT_ARGS", "SIM_KIT_ARGS", "RAW_DEV_GPU",
                "PYTHONPATH", "JAX_PLATFORMS", "RD_PROBE_WORKSTATION"):
        environment.pop(key, None)
    environment.update(RAW_SIM_ROOT=str(args.suite), RD_ROOT=str(args.repo),
                       RD_OBS_SHRINK="1", RD_USE_INFER="0", RD_FARM_MAX_UPTIME_S="0",
                       RD_FARM_MAX_GPU_MB="0", RD_OUT_TASK_TAG="", RD_FARM_RECORD="0", CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if args.workstation:
        home_root = Path('/media/star/Work/Sim')
        local_campaign = home_root / '.delivery-20261201-stage' / 'probe-2round' / 'workstation'
        if (group['task'] != 'fold_clothes' or args.run.parent != local_campaign or args.suite != home_root
                or args.dev_gpu is not None or environment.get('SLURM_JOB_ID') or socket.gethostname().split('.', 1)[0] == 'dev'):
            raise ValueError('Workstation mode is reserved for the authorized fold_clothes collection')
        environment['RD_PROBE_WORKSTATION'] = '1'
        environment['CUDA_VISIBLE_DEVICES'] = '0'
    elif args.dev_gpu is not None:
        if not args.canary or socket.gethostname().split(".", 1)[0] != "dev" or args.dev_gpu < 0:
            raise ValueError("--dev-gpu is only for an explicitly selected dev canary GPU")
        environment["RAW_DEV_GPU"] = str(args.dev_gpu)
        environment["CUDA_VISIBLE_DEVICES"] = subprocess.check_output(
            ["nvidia-smi", "-i", str(args.dev_gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    elif not environment.get("SLURM_JOB_ID"):
        raise ValueError("Submit a compute-node Slurm job or use an explicit dev canary GPU")
    device = environment.get("CUDA_VISIBLE_DEVICES", "")
    if not device or "," in device:
        raise ValueError("Expected one GPU in CUDA_VISIBLE_DEVICES")
    args.sim_version = subprocess.check_output([args.sim_python, "-B", "-c",
        'from importlib.metadata import version; print(version("isaacsim"))'], text=True, env=environment).strip()
    if not args.sim_version.startswith("6.") and not ((args.dev_gpu is not None or args.workstation) and args.sim_version.startswith("5.1.")):
        raise ValueError(f"Isaac Sim 6.x is required on compute nodes, found {args.sim_version}")
    if not (0 < args.pi05_memory_fraction < 1):
        raise ValueError("π0.5 memory fraction must be strictly between 0 and 1")
    scratch = args.run / ".work"
    scratch.mkdir(parents=True, exist_ok=True)
    prefix = f"{os.environ.get('SLURM_JOB_ID', 'dev')}-g{index}-"
    work = Path(tempfile.mkdtemp(prefix=prefix, dir=scratch))
    logs = args.run / "logs" / work.name
    logs.mkdir(parents=True)
    policy = None
    port = None

    def stop_policy():
        if policy is None or policy.poll() is not None:
            return
        policy.send_signal(signal.SIGTERM)
        try:
            policy.wait(timeout=30)
        except subprocess.TimeoutExpired:
            policy.kill()
            policy.wait()

    def ensure_policy():
        nonlocal policy, port
        if policy is None or policy.poll() is not None:
            ready = work / "ready-port"
            if ready.resolve() != ready:
                raise ValueError(f"Unexpected policy-ready path {ready}")
            ready.unlink(missing_ok=True)
            policy = start_policy(args, group["task"], work, logs / "policy.log", environment)
            try:
                port = policy_port(policy, work, args.policy_timeout)
            except (OSError, ValueError, RuntimeError):
                stop_policy()
                raise
            print(f"Policy PID {policy.pid} listening on loopback port {port}, logs {logs}", flush=True)
        return port

    failures = []
    finished = False
    try:
        with gpu_telemetry(args, environment, logs):
            for cell in group["cells"]:
                try:
                    try:
                        run_cell(args, group, cell, work, logs, environment, ensure_policy)
                    except GpuOutOfMemoryError as error:
                        if args.pi05_memory_fraction <= LOW_MEMORY_FRACTION:
                            raise
                        print(f"{error}; retrying the same cell with a lower JAX memory reserve", flush=True)
                        stop_policy()
                        policy = None
                        args.pi05_memory_fraction = LOW_MEMORY_FRACTION
                        run_cell(args, group, cell, work, logs, environment, ensure_policy, memory_retry=True)
                except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
                    failures.append(cell)
                    print(f"INCOMPLETE {group['round']} {group['task']} {cell}: {error}", flush=True)
        finished = not failures
    finally:
        stop_policy()
        if finished:
            try:
                clean_work(work, scratch)
            except OSError as error:
                print(f"Verified cells were published; workspace cleanup failed: {error}", flush=True)
    print(f"{len(group['cells']) - len(failures)}/{len(group['cells'])} complete for group {index}", flush=True)
    return int(bool(failures))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan")
    plan.add_argument("--plan", required=True, type=Path)
    plan.add_argument("--historical", type=Path, default=DATA / "v2/queue_clean_r1_all.tsv")
    plan.add_argument("--cells-per-job", type=int, default=8, choices=range(1, 33), metavar="1-32")
    plan.add_argument("--canary", action="store_true")
    run = actions.add_parser("run")
    run.add_argument("--run", required=True, type=lambda v: Path(v).resolve())
    run.add_argument("--plan", required=True, type=Path)
    run.add_argument("--group", type=int)
    run.add_argument("--canary", action="store_true")
    run.add_argument("--dev-gpu", type=int)
    run.add_argument("--workstation", action="store_true")
    run.add_argument("--policy-python", type=Path)
    run.add_argument("--legacy-driver", type=Path)
    run.add_argument("--sim-python", required=True, type=Path)
    run.add_argument("--verify-python", type=Path, default=SUITE / ".venv-sim/bin/python")
    run.add_argument("--verifier", required=True, type=Path)
    run.add_argument("--suite", type=Path, default=SUITE)
    run.add_argument("--data", type=Path, default=DATA)
    run.add_argument("--repo", type=Path, help="Simulation source tree compatible with the selected interpreter")
    run.add_argument("--driver", type=Path, help="Single-cell farm driver compatible with the selected interpreter")
    run.add_argument("--pi05-memory-fraction", type=float, default=0.40)
    run.add_argument("--policy-timeout", type=int, default=480)
    run.add_argument("--cell-timeout", type=int, default=1500)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.action == "plan":
        make_plan(arguments)
    else:
        raise SystemExit(worker(arguments))

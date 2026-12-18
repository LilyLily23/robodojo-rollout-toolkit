"""Run one frozen paired cell on an allocated GPU using the capture stack."""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile

from prepare import write_json
from adaptive_farm import STAGE
import probe_rollout as farm
from paired import scan


def setup(args, cell):
    environment = dict(os.environ)
    for key in ("RD_FARM_FORCE_RERUN", "RD_MEDIA_ROOT", "RD_KIT_ARGS", "SIM_KIT_ARGS",
                "RD_ADAPTIVE_FIXED_PREFIX", "JAX_PLATFORMS", "RD_ADAPTIVE_V2_INSIDE_LEGACY"):
        environment.pop(key, None)
    environment.update(RAW_SIM_ROOT=str(args.suite), RD_ROOT=str(args.repo),
                       RD_PROBE_STAGE=str(STAGE), RD_PROBE_LEGACY_DRIVER=str(args.legacy_driver),
                       RD_ADAPTIVE_RUN=str(args.release), RD_ADAPTIVE_SPLIT=args.split,
                       RD_OBS_SHRINK="1", RD_USE_INFER="0", RD_OUT_TASK_TAG="", RD_FARM_RECORD="0",
                       RD_FARM_MAX_UPTIME_S="0", RD_FARM_MAX_GPU_MB="0", CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if cell["task"] == "make_kong":
        environment["RD_PROBE_DEFER_MAHJONG_IK"] = "1"
    else:
        environment.pop("RD_PROBE_DEFER_MAHJONG_IK", None)
    sim_version = subprocess.check_output([args.sim_python, "-B", "-c",
        'from importlib.metadata import version; print(version("isaacsim"))'], text=True).strip()
    major_minor = ".".join(sim_version.split(".")[:2])
    if major_minor not in cell["sim_version"]:
        raise ValueError(f"Cell requires {cell['sim_version']}, simulator is {sim_version}")
    return environment


def modes_for(args, cell):
    requested = args.modes or cell["modes"]
    for mode in requested:
        if mode not in {"strict", "flexible"} and not (mode.startswith("q") and mode[1:].isdigit() and 1 <= int(mode[1:]) <= 50):
            raise ValueError(f"Unsupported cadence {mode}")
    if len(set(requested)) != len(requested):
        raise ValueError("Duplicate cadence")
    return requested


def live_cell(args, cell, modes):
    environment = setup(args, cell)
    gpu = subprocess.run(["nvidia-smi", "-L"], cwd=args.suite, capture_output=True, text=True, check=True).stdout
    if not gpu.strip():
        raise RuntimeError("No GPU visible to the launcher")
    relative = Path(cell["task"]) / f"selector{cell['selector']}" / f"layout{cell['layout']}"
    locks = args.out / "_locks"
    attempts = args.out / "_attempts"
    logs = args.out / "logs" / cell["round"] / relative
    for folder in (locks, attempts, logs):
        folder.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="v2-pair-", dir=attempts))
    state = work / "sim"
    state.mkdir()
    policy = None
    try:
        with farm.lock(locks / cell["round"] / relative.with_suffix(".lock")):
            for mode in modes:
                output = args.out / mode / cell["round"] / relative
                if output.exists():
                    if not scan(output):
                        raise ValueError(f"Existing output is unverified {output}")
                    print(f"Already verified {mode}: {output}", flush=True)
                    continue
                if policy is None or policy.poll() is not None:
                    (work / "ready-port").unlink(missing_ok=True)
                    policy = farm.start_policy(args, cell["task"], work, logs / "policy.log", environment)
                    port = farm.policy_port(policy, work, args.policy_timeout)
                attempt = Path(tempfile.mkdtemp(prefix=f"{mode}-", dir=work))
                meta = work / "episode-probe.json"
                seed = work / "episode-seed"
                seed_tmp = seed.with_suffix(".tmp")
                seed_tmp.write_text(f"{cell['policy_seed']}\n")
                seed_tmp.replace(seed)
                write_json(meta, {**cell, "dataset": f"pi05-v2-adaptive-{mode}", "probe_path": str(attempt / relative / "probe")})
                cell_env = environment | {"RD_PROBE_EPISODE": str(meta), "RD_ADAPTIVE_PROFILE": mode if mode in {"strict", "flexible"} else "flexible",
                                           "ROBODOJO_EVAL_ROOT": str(attempt / ".robodojo-eval"),
                                           "ROBODOJO_RUN_ID": f"v2_{mode}_{cell['round']}_{cell['task']}_{cell['selector']}_{cell['layout']}"}
                if mode.startswith("q"):
                    cell_env["RD_ADAPTIVE_FIXED_PREFIX"] = mode[1:]
                command = ["bash", STAGE / "launcher/run-sim.sh", args.sim_python, state,
                           Path(__file__).with_name("live.py"), "--task", cell["task"], "--selector", str(cell["selector"]),
                           "--layouts", str(cell["layout"]), "--server", str(port), "--headless", "--enable_cameras",
                           "--out", attempt, "--objstate", "--objstate-every", "1", "--objstate-particles-every", "1"]
                with (logs / f"{mode}.log").open("ab") as log:
                    subprocess.run(command, cwd=args.suite, env=cell_env, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, timeout=args.cell_timeout)
                captured = scan(attempt / relative)
                expected = tuple(cell[key] for key in ("round", "task", "selector", "layout", "policy_seed"))
                if list(captured) != [expected]:
                    raise ValueError(f"Unexpected rollout identity for {mode}: {captured.keys()}")
                output.parent.mkdir(parents=True, exist_ok=True)
                (attempt / relative).rename(output)
                print(f"Verified {mode}: {output}", flush=True)
    finally:
        if policy is not None and policy.poll() is None:
            policy.send_signal(signal.SIGTERM)
            try:
                policy.wait(timeout=15)
            except subprocess.TimeoutExpired:
                policy.kill()
                policy.wait()
    for cache in (work / "sim", work / "policy-cache"):
        if cache.is_dir():
            shutil.rmtree(cache, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=lambda string: Path(string).resolve(), required=True)
    parser.add_argument("--split", choices=("fit", "validation"), default="fit")
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--modes", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    for flag in ("suite", "data", "repo", "sim-python", "policy-python", "legacy-driver", "out"):
        parser.add_argument(f"--{flag}", type=lambda string: Path(string).resolve())
    parser.add_argument("--pi05-memory-fraction", type=float, default=.35)
    parser.add_argument("--policy-timeout", type=int, default=480)
    parser.add_argument("--cell-timeout", type=int, default=1800)
    args = parser.parse_args()
    choices = json.loads((args.release / "paired-plan.json").read_text())[args.split]
    if not 0 <= args.index < len(choices):
        parser.error("cell index is outside the paired plan")
    cell = choices[args.index]
    names = modes_for(args, cell)
    if args.dry_run:
        print(json.dumps(cell | {"selected_modes": names}, indent=2))
        return
    for name in ("suite", "data", "repo", "sim_python", "policy_python", "legacy_driver", "out"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required for live execution")
    live_cell(args, cell, names)


if __name__ == "__main__":
    main()

"""Run one Slurm array slice and publish only complete build_tower episodes."""

import argparse
import csv
import fcntl
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from accept import already_accepted, episode_path, publish


def read_plan(path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    identities = set()
    seeds = set()
    for row in rows:
        for field in ("round", "selector", "layout", "policy_seed"):
            row[field] = int(row[field])
        identity = (row["round"], row["selector"], row["layout"])
        if not (3 <= row["round"] <= 8 and 0 <= row["selector"] < 3 and 0 <= row["layout"] < 55):
            raise ValueError(f"Unexpected round or layout in plan: {identity}")
        if not (0 < row["policy_seed"] < 2**32) or row["split"] not in ("train", "cal", "blind"):
            raise ValueError(f"Invalid seed or group for {identity}")
        if identity in identities or row["policy_seed"] in seeds:
            raise ValueError(f"Repeated episode or seed in plan: {identity}")
        identities.add(identity)
        seeds.add(row["policy_seed"])
    if not rows:
        raise ValueError("Empty rollout plan")
    return rows


def wait_for_policy(process, port, capture, log_path):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"π0.5 exited early ({process.returncode}). See {log_path}")
        listeners = subprocess.check_output(["ss", "-H", "-ltnp", "sport", "=", f":{port}"], text=True)
        if f"pid={process.pid}," in listeners:
            subprocess.run(["bash", str(capture / "serve.sh"), "ready", str(port)], check=True, timeout=90)
            return
        time.sleep(2)
    raise RuntimeError(f"π0.5 did not listen on port {port}. See {log_path}")


@contextmanager
def running_policy(capture, log_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(["bash", str(capture / "serve.sh"), str(port)], stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_for_policy(process, port, capture, log_path)
            yield process, port
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=20)


def collect_episode(campaign, capture, row, port, deployment, sim_state):
    identity = f"r{row['round']:02d}-s{row['selector']}-l{row['layout']}"
    attempt = Path(tempfile.mkdtemp(prefix=identity + ".", dir=campaign / "attempts"))
    print(f"START {identity} seed={row['policy_seed']} attempt={attempt}", flush=True)
    command = ["bash", str(capture / "rollout.sh")]
    for field in ("round", "selector", "layout", "policy_seed"):
        command.extend(["--" + field.replace("_", "-"), str(row[field])])
    command.extend(["--server", str(port), "--out", str(attempt)])
    environment = {**os.environ, "CAPTURE_SIM_STATE_ROOT": str(sim_state)}
    with (attempt / "rollout.log").open("x", encoding="utf-8") as log:
        subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
    episode = episode_path(attempt, row)
    subprocess.run([sys.executable, str(capture / "validate.py"), str(episode)], check=True, timeout=120)
    receipt = publish(campaign, attempt, row, deployment)
    summary = {key: receipt[key] for key in ("steps", "queries", "verdict", "decoded_frames")}
    print(f"ACCEPTED {identity} {json.dumps(summary, sort_keys=True)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--cells-per-job", type=int, default=1)
    parser.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    args = parser.parse_args()
    campaign = args.campaign.resolve(strict=True)
    deployment = Path(__file__).resolve().parent.name
    capture = Path(__file__).resolve().parent / "capture"
    rows = read_plan(args.plan)
    start = args.index * args.cells_per_job
    if args.cells_per_job < 1 or not 0 <= start < len(rows):
        parser.error("Array index or cells-per-job does not match the plan")
    for name in ("attempts", "episodes", "locks", "workers"):
        (campaign / name).mkdir(exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID", "local")
    work = Path(tempfile.mkdtemp(prefix=f"{job}_{args.index}.", dir=campaign / "workers"))
    failed = []
    with ExitStack() as stack:
        policy = None
        for offset, row in enumerate(rows[start : start + args.cells_per_job]):
            identity = f"r{row['round']:02d}-s{row['selector']}-l{row['layout']}"
            try:
                with (campaign / "locks" / f"{identity}.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if already_accepted(campaign, row, {deployment}):
                        print(f"EXISTS {identity}", flush=True)
                        continue
                    if policy is not None and policy[0].poll() is not None:
                        stack.close()
                        policy = None
                    if policy is None:
                        policy = stack.enter_context(running_policy(capture, work / f"policy-{offset}.log"))
                    collect_episode(campaign, capture, row, policy[1], deployment, work / "sim-state")
            except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
                print(f"FAILED {identity}: {error}", file=sys.stderr, flush=True)
                failed.append(identity)
    if failed:
        raise SystemExit(f"Cells without acceptance: {', '.join(failed)}")


if __name__ == "__main__":
    main()

"""Run one stock r1124 episode with the capture recorder in a staging directory."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile

from contract import TASK, Episode, sha256_file
from overlay import farm_source
from recorder import EpisodeRecorder
from validate import validate_episode


def mksubdir(path):
    if path.resolve() != path:
        raise ValueError(f"capture output subdirectory must not be a symlink: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def cell_lock(root, episode):
    locks = mksubdir(root / ".capture-locks")
    lock_file = locks / f"selector{episode.selector}-layout{episode.layout}.lock"
    fd = os.open(lock_file, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another rollout owns {episode.path(root)}") from exc
        yield


def run_episode(driver, root, port, episode):
    source = farm_source(driver.read_text(encoding="utf-8"))
    code = compile(source, str(driver), "exec")
    target = episode.path(root)
    mksubdir(target.parent)
    with cell_lock(root, episode):
        if target.is_symlink():
            raise ValueError(f"capture target is a symlink: {target}")
        if target.exists():
            result = validate_episode(target, expected=episode, media=True)
            print(json.dumps({"outcome": "existing", "directory": str(target), **result}, sort_keys=True), flush=True)
            return

        stages = mksubdir(root / ".capture-staging")
        stage = Path(tempfile.mkdtemp(prefix=f"s{episode.selector}-l{episode.layout}-", dir=stages))
        print(f"[capture] staging {json.dumps(asdict(episode), sort_keys=True)} in {stage}", flush=True)
        os.environ.update({
            "RD_USE_INFER": "1", "RD_FARM_RECORD": "1", "RD_MEDIA_ROOT": "", "RD_OUT_TASK_TAG": "",
            "RD_FARM_MAX_UPTIME_S": "0", "RD_FARM_MAX_GPU_MB": "0", "RD_FARM_FORCE_RERUN": "0",
            "ROBODOJO_EVAL_ROOT": str(stage / ".robodojo-eval"),
            "ROBODOJO_RUN_ID": f"tower_capture_{stage.name}",
        })
        sys.argv = [str(driver), "--task", TASK, "--selector", str(episode.selector),
                    "--layouts", str(episode.layout), "--server", str(port), "--out", str(stage),
                    "--headless", "--enable_cameras", "--objstate", "--objstate-every", "1"]
        def publish_episode():
            # Isaac may terminate the process inside simulation_app.close().
            staged_episode = episode.path(stage)
            result = validate_episode(staged_episode, expected=episode, media=True)
            if os.path.lexists(target):
                raise FileExistsError(f"capture target appeared during rollout: {target}")
            staged_episode.rename(target)
            print(json.dumps({"outcome": "published", "directory": str(target), **result}, sort_keys=True), flush=True)

        namespace = {"__name__": "__main__", "__file__": str(driver),
                     "_capture": EpisodeRecorder(episode, sha256_file(driver)), "_capture_publish": publish_episode}
        try:
            exec(code, namespace)
        finally:
            client = getattr(namespace.get("env"), "model_client", None)
            if client is not None:
                client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("server", type=int)
    parser.add_argument("identity_json")
    args = parser.parse_args()
    run_episode(args.driver, args.out, args.server, Episode.from_dict(json.loads(args.identity_json)))


if __name__ == "__main__":
    main()

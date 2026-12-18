"""Launch the r1124 sim runtime with isolated capture state."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

from contract import Episode, integer
from overlay import farm_source, sim_source


def check_output(path, project, data):
    if path.is_relative_to(project) or path == data:
        raise ValueError(f"use a separate capture output directory: {path}")
    if path.is_relative_to(data):
        first = path.relative_to(data).parts[0]
        if first in ("v2", "pi05_ckpt", "pi05_cache") or first.startswith(("delivery_", "farm_clean")):
            raise ValueError(f"capture output must be outside production sources and data: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", required=True)
    parser.add_argument("--selector", type=int, required=True)
    parser.add_argument("--layout", type=int, required=True)
    parser.add_argument("--policy-seed", type=int, required=True)
    parser.add_argument("--server", type=int, required=True, help="local capture policy TCP port")
    parser.add_argument("--out", type=Path, required=True, help="new round or per-cell output root")
    parser.add_argument("--dev-gpu", type=int, help="use the stock dev-host GPU selection")
    args = parser.parse_args()
    try:
        identity = Episode(args.round, args.selector, args.layout, args.policy_seed)
        integer(args.server, "server port", 1, 65535)
        if args.dev_gpu is not None:
            integer(args.dev_gpu, "dev GPU", 0, 255)
        project = Path(os.environ.get("SIM_PROJECT_ROOT", "/shared/home/hehexie/Projects/Sim")).resolve(strict=True)
        data = Path(os.environ.get("SIM_DATA_ROOT", "/shared/public/hehexie/Sim")).resolve(strict=True)
        rd_root = Path(os.environ.get("RD_ROOT", project / "projects/RoboDojo")).resolve(strict=True)
        driver = Path(os.environ.get("CAPTURE_STOCK_FARM", data / "v2/farm_r1124/ops/farm_rollout_r1124.py")).resolve(strict=True)
        runtime = project / "runtime/sim"
        out = args.out.resolve()
        state_root = Path(os.environ.get("CAPTURE_SIM_STATE_ROOT", out / ".capture-sim-state")).resolve()
        check_output(out, project, data)
        check_output(state_root, project, data)
        farm_source(driver.read_text(encoding="utf-8"))
        sim = sim_source((runtime / "run.sh").read_text(encoding="utf-8"))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    environment = {
        **os.environ, "RD_ROOT": str(rd_root), "RD_OBS_SHRINK": os.environ.get("RD_OBS_SHRINK", "1"),
        "SIM_PYTHONPATH": os.pathsep.join(map(str, (rd_root, rd_root / "XPolicyLab", driver.parent))),
        "CAPTURE_STOCK_SIM_RUNTIME": str(runtime), "CAPTURE_SIM_STATE_ROOT": str(state_root),
    }
    sim_args = [] if args.dev_gpu is None else ["--dev-gpu", str(args.dev_gpu)]
    farm = Path(__file__).resolve().with_name("farm.py")
    os.execvpe("bash", ["bash", "-c", sim, str(runtime / "run.sh"), *sim_args,
                       str(farm), str(driver), str(out), str(args.server), json.dumps(asdict(identity))], environment)


if __name__ == "__main__":
    main()

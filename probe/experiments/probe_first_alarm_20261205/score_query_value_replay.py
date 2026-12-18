"""Run the frozen acquisition model's select-midpoint lists through the V5 detector."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from score_q25_development import ACTION_KEYS
from score_selective_queries import replay


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("probes", "run", "scores", "schedule", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    root = args.probes.resolve()
    sys.path[:0] = [str(root / name) for name in ("v5", "v4", "v3", "v2", ".")]
    import torch
    from probe_stream import Detector, FrozenProbe

    torch.set_num_threads(1)
    release = root / "v5/release"
    config = json.loads((release / "frozen-probe.json").read_text())
    forecast, active = config["forecast_threshold"], config["interval_threshold"]
    frozen = FrozenProbe(release)
    schedules = json.loads(args.schedule.read_text())["midpoint_schedule"]
    finish = args.out.with_suffix(".tmp")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with gzip.open(args.scores, "rt") as scored, gzip.open(finish, "wt") as dest, torch.inference_mode():
        for row in map(json.loads, scored):
            case = row["case"]
            path = args.run / "full_development" / case / row["capture_arm"]
            probe = path / "probe"
            alignment = [json.loads(s) for s in (probe / "alignment.jsonl").read_text().splitlines()]
            if [q["control_step"] for q in alignment] != [q["t"] for q in row["capture"]]:
                raise ValueError(f"Midpoint replay and source clock differ at {case}")
            with np.load(path / "traj.npz", allow_pickle=False) as store:
                committed = np.column_stack([store[f"action_{name}"] for name in ACTION_KEYS]).astype(np.float32)
            make = lambda: Detector(frozen, root / "v3/release", row["truth"]["task"])
            options = {}
            for tag, wanted in schedules[case].items():
                midpoint = set(wanted)
                retained = [q for q in alignment if q["control_step"] % 50 == 0 or q["control_step"] in midpoint]
                options[tag] = replay(retained, probe, committed, make, forecast, active, "all")
            dest.write(json.dumps({"case": case, "seed": row["seed"], "results": options, "truth": row["truth"]},
                                  separators=(",", ":"), ensure_ascii=False) + "\n")
            count += 1
    if not count:
        raise ValueError("No frozen acquisition trajectories")
    finish.replace(args.out)
    print(f"{count} frozen midpoint acquisition trajectories scored", flush=True)

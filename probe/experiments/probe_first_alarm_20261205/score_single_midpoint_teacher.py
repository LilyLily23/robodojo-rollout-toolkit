"""Measure marginal first-alarm changes from inserting one midpoint at a time."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from score_q25_development import ACTION_KEYS
from score_selective_queries import replay


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("probes", "run", "scores", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    root = args.probes.resolve()
    sys.path[:0] = [str(root / n) for n in ("v5", "v4", "v3", "v2", ".")]
    import torch
    from probe_stream import Detector, FrozenProbe

    torch.set_num_threads(1)
    release = root / "v5/release"
    config = json.loads((release / "frozen-probe.json").read_text())
    forecast, active = config["forecast_threshold"], config["interval_threshold"]
    frozen = FrozenProbe(release)
    temporary = args.out.with_suffix(".tmp")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    finished = 0
    with gzip.open(args.scores, "rt") as trace, gzip.open(temporary, "wt") as out, torch.inference_mode():
        for row in map(json.loads, trace):
            case, truth = row["case"], row["truth"]
            folder = args.run / "full_development" / case / row["capture_arm"]
            probe = folder / "probe"
            alignment = [json.loads(v) for v in (probe / "alignment.jsonl").read_text().splitlines()]
            steps = [q["control_step"] for q in alignment]
            if steps != [q["t"] for q in row["capture"]]:
                raise ValueError(f"Clock mismatch at {case}")
            with np.load(folder / "traj.npz", allow_pickle=False) as a:
                committed = np.column_stack([a[f"action_{k}"] for k in ACTION_KEYS]).astype(np.float32)
            make = lambda: Detector(frozen, root / "v3/release", truth["task"])
            baseline = next((q["t"] for q in row["capture"] if q["boundary"] is not None and q["boundary"][2]), None)
            point_effect = []
            for step in steps:
                if step % 50 != 25 or (baseline is not None and step >= baseline):
                    continue
                trace_with_extra = [q for q in alignment if q["control_step"] % 50 == 0 or q["control_step"] == step]
                answer = replay(trace_with_extra, probe, committed, make, forecast, active, "all")
                point_effect.append([step, answer["first"]])
            out.write(json.dumps({"case": case, "seed": row["seed"], "baseline_first": baseline,
                                  "truth": truth, "single_midpoint_first": point_effect},
                                 separators=(",", ":"), ensure_ascii=False) + "\n")
            finished += 1
    if not finished:
        raise ValueError("Empty single-midpoint teacher panel")
    temporary.replace(args.out)
    print(f"{finished} midpoint counterfactual episode traces", flush=True)


if __name__ == "__main__":
    main()

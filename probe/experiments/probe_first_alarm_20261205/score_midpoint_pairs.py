"""Check whether two midpoint queries can jointly recover an otherwise missed onset."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from score_q25_development import ACTION_KEYS
from score_selective_queries import replay


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ("probes", "run", "plan", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    args = cli.parse_args()
    root = args.probes.resolve()
    sys.path[:0] = [str(root / n) for n in ("v5", "v4", "v3", "v2", ".")]
    import torch
    from probe_stream import Detector, FrozenProbe

    torch.set_num_threads(1)
    release = root / "v5/release"
    config = json.loads((release / "frozen-probe.json").read_text())
    bounds = config["forecast_threshold"], config["interval_threshold"]
    frozen = FrozenProbe(release)
    cases = json.loads(args.plan.read_text())["cases"]
    results = []
    with torch.inference_mode():
        for item in cases:
            path = args.run / "full_development" / item["case"] / "adaptive-combined"
            probe = path / "probe"
            observations = [json.loads(line) for line in (probe / "alignment.jsonl").read_text().splitlines()]
            with np.load(path / "traj.npz", allow_pickle=False) as arrays:
                committed = np.column_stack([arrays[f"action_{name}"] for name in ACTION_KEYS]).astype(np.float32)
            make = lambda: Detector(frozen, root / "v3/release", item["case"].split("/")[2])
            before = [q["control_step"] for q in observations
                      if q["control_step"] % 50 == 25 and q["control_step"] <= item["dense_first"]]
            def first_with(midpoints):
                retained = [q for q in observations if q["control_step"] % 50 == 0 or q["control_step"] in midpoints]
                return replay(retained, probe, committed, make, *bounds, "all")["first"]

            def is_near(step):
                return step is not None and any(e["a"] - 50 <= step <= e["a"] + 10 for e in item["events"])

            wins = []
            for pair in combinations(before, 2):
                answer = first_with(pair)
                if is_near(answer):
                    wins.append({"midpoints": list(pair), "first": answer})
            retained = before.copy()
            for point in before:
                trial = [t for t in retained if t != point]
                if is_near(first_with(trial)):
                    retained = trial
            first = first_with(retained)
            results.append({**item, "pairs_tested": len(before) * (len(before) - 1) // 2,
                            "pairs_recovering_near": wins,
                            "greedy_retained_midpoints": retained, "greedy_first": first})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scope": "Retrospective subset analysis; fixed actual q50 actions and both midpoint reads before dense first.",
                                       "cases": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()

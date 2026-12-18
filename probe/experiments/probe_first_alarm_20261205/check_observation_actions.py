"""Verify midpoint runs issue their boundary plan and quantify between-run drift."""
import argparse
import json
from pathlib import Path

import numpy as np

from score_q25_development import ACTION_KEYS


def commands(path):
    with np.load(path / "traj.npz", allow_pickle=False) as a:
        return np.column_stack([a[f"action_{k}"] for k in ACTION_KEYS])


def audit(path, matched):
    executed, q50 = commands(path), commands(matched)
    seen = [json.loads(s) for s in (path / "probe/alignment.jsonl").read_text().splitlines()]
    if [r["control_step"] for r in seen] != list(range(0, 25 * len(seen), 25)):
        raise ValueError(f"Wrong supplemental observation clock in {path}")
    for i, row in enumerate(seen):
        start, end = row["executed_start_step"], row["executed_end_step"]
        parent = seen[i - i % 2]
        with np.load(path / "probe" / parent["probe_chunk"] / "arrays.npz", allow_pickle=False) as proposal:
            plan = proposal["predicted_actions"]
        span = start - parent["control_step"]
        delta = np.abs(executed[start:end] - plan[span:span + end - start])
        if delta.size and delta.max() > 1.0e-6:
            raise ValueError(f"Midpoint changed original q50 plan in {path}, step {start}")
    clip = min(len(executed), len(q50))
    difference = np.max(np.abs(executed[:clip] - q50[:clip]), axis=1)
    prefixes = {}
    for name, tolerance in (("1e_6", 1e-6), ("1e_2", .01), ("5e_2", .05)):
        changed = np.flatnonzero(difference > tolerance)
        prefixes[f"paired_prefix_within_{name}"] = int(changed[0]) if len(changed) else clip
    return {"q25_obs_steps": len(executed), "q50_steps": len(q50),
            **prefixes, "overlap_steps": clip, "initial_max_difference": float(difference[0]),
            "initial_50_step_max_difference": float(difference[:50].max()),
            "maximum_paired_action_difference": float(difference.max()),
            "queries": len(seen)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    params = cli.parse_args()
    root = params.root
    observed = root / "observation_control/full_development"
    normal = root / "q50_new_seed/full_development"
    rows = []
    for path in sorted(observed.glob("*/r0/*/*/*/adaptive-combined")):
        case = path.parent.relative_to(observed)
        q50 = normal / case / "q50"
        if q50.is_dir():
            rows.append({"case": str(case), **audit(path, q50)})
    if not rows or (len(rows) != 30 and not params.partial):
        raise ValueError(f"Incomplete observation-only control: {len(rows)}")
    params.output.write_text(json.dumps({"scope": "Action integrity within the observation control and drift across distinct executions.",
                                         "rows": rows}, indent=2) + "\n")
    print(f"{len(rows)} action schedules verified")

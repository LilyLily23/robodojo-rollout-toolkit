"""Replay V5 on causal risk-triggered midpoint schedules with retained actions."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from score_q25_development import ACTION_KEYS, action_history

ROSTERS = {
    "boundary": None,
    "dense": "all",
    "narrow": (.14, .07, False),
    "broad": (.25, .12, False),
    "rising": (.25, .12, True),
}


def qualifies(reading, previous, forecast, active, bands):
    if bands is None:
        return False
    if bands == "all":
        return True
    on, state, rise = bands
    if reading["score"] >= forecast - on or reading["interval"] >= active - state:
        return (not rise or previous is None or reading["score"] - previous["score"] >= .07
                or reading["interval"] - previous["interval"] >= .05)
    return False


def replay(alignment, path, committed, make, forecast, active, bands):
    detector = make()
    previous = None
    check_midpoint = False
    requests = []
    first = None
    for row in alignment:
        step = row["control_step"]
        if step % 50 and not check_midpoint:
            continue
        capture = path / row["probe_chunk"] / "arrays.npz"
        reading = detector.score(capture, step)
        action_history(detector, committed, step)
        requests.append(step)
        if reading["alarm"]:
            first = step
            break
        if step % 50 == 0:
            check_midpoint = qualifies(reading, previous, forecast, active, bands)
            previous = reading
    return {"first": first, "queries_to_first": requests}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probes", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--scores", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    root = args.probes.resolve()
    sys.path[:0] = [str(root / name) for name in ("v5", "v4", "v3", "v2", ".")]
    import torch
    from probe_stream import Detector, FrozenProbe

    torch.set_num_threads(1)
    release = root / "v5/release"
    config = json.loads((release / "frozen-probe.json").read_text())
    forecast, active = config["forecast_threshold"], config["interval_threshold"]
    frozen = FrozenProbe(release)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    n = 0
    with gzip.open(args.scores, "rt") as scored, gzip.open(temporary, "wt") as output, torch.inference_mode():
        for row in map(json.loads, scored):
            case, truth = row["case"], row["truth"]
            arm = row.get("capture_arm", truth["arm"])
            path = args.run / "full_development" / case / arm
            probe = path / "probe"
            alignment = [json.loads(s) for s in (probe / "alignment.jsonl").read_text().splitlines()]
            clock = [q["control_step"] for q in alignment]
            if clock != [q["t"] for q in row["capture"]] or clock != list(range(0, 25 * len(clock), 25)):
                raise ValueError(f"Selective replay requires a complete q25 query grid in {case}")
            with np.load(path / "traj.npz", allow_pickle=False) as archive:
                committed = np.column_stack([archive[f"action_{name}"] for name in ACTION_KEYS]).astype(np.float32)
            make = lambda: Detector(frozen, root / "v3/release", truth["task"])
            options = {name: replay(alignment, probe, committed, make, forecast, active, bands)
                       for name, bands in ROSTERS.items()}
            for name in ("boundary", "dense"):
                assigned = next((q["t"] for q in row["capture"] if q[name] is not None and q[name][2]), None)
                if assigned != options[name]["first"]:
                    raise ValueError(f"Selective replay could not reproduce {name} seed at {case}")
            output.write(json.dumps({"case": case, "seed": row["seed"], "results": options,
                                     "truth": truth}, separators=(",", ":"), ensure_ascii=False) + "\n")
            n += 1
        if n == 0:
            raise ValueError("No trajectories replayed")
    temporary.replace(args.out)
    print(f"{n} causal selective-query trajectories completed", flush=True)


if __name__ == "__main__":
    main()

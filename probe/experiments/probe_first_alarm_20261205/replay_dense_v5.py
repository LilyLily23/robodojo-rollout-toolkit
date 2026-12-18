"""Replay V5 on retained extra observations using the executed command history."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ACTION_KEYS = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    probe = args.probes.resolve()
    sys.path[:0] = [str(probe / name) for name in ("v5", "v4", "v3", "v2", ".")]
    import torch
    from probe_stream import Detector, FrozenProbe

    torch.set_num_threads(1)
    frozen = FrozenProbe(probe / "v5/release")
    alignments = sorted(args.rollouts.glob(f"*/r0/{args.task}/*/*/adaptive-combined/probe/alignment.jsonl"))
    if not alignments:
        raise ValueError(f"No adaptive captures found for {args.task}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    with gzip.open(temporary, "wt") as out, torch.inference_mode():
        for path in alignments:
            roll = path.parents[1]
            case = roll.parent.relative_to(args.rollouts).as_posix()
            with np.load(roll / "traj.npz", allow_pickle=False) as data:
                issued = np.column_stack([data[f"action_{key}"] for key in ACTION_KEYS]).astype(np.float32)
            if len(issued) == 0 or issued.shape[-1] != 14 or not np.isfinite(issued).all():
                raise ValueError(f"Invalid command history for {case}")
            detector = Detector(frozen, probe / "v3/release", args.task)
            rows = []
            for line in path.read_text().splitlines():
                row = json.loads(line)
                step = row["control_step"]
                if not 0 <= step < len(issued):
                    raise ValueError(f"Unexpected query clock {step} for {case}")
                packet = path.parent / row["probe_chunk"] / "arrays.npz"
                reading = detector.score(packet, step)
                rows.append([step, row["onset_score"], row["interval_score"], reading["score"],
                             reading["interval"], reading["alarm"], bool(row["actionable_alarm"])])
                # The fresh prediction may not be executed at added observations.
                # Both detectors use only a prefix at the next query, when the commands are already past.
                actual = np.zeros((50, 14), dtype=np.float32)
                prefix = issued[step:step + 50]
                actual[:len(prefix)] = prefix
                detector.plan = actual.copy()
                detector.interval.plan = actual.copy()
            out.write(json.dumps({"id": case, "rows": rows}, allow_nan=False) + "\n")
    temporary.replace(args.out)
    print(f"{args.task}: {len(alignments)} complete dense tracks", flush=True)


if __name__ == "__main__":
    main()

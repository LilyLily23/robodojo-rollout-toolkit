"""Score the same physical q25 execution with dense and boundary-only observations."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ACTION_KEYS = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")


def action_history(detector, actions, step):
    pad = np.zeros((50, 14), dtype=np.float32)
    data = actions[step:step + 50]
    pad[:len(data)] = data
    detector.plan = pad.copy()
    detector.interval.plan = pad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--rule-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("q25", "q50"), default="q25")
    parser.add_argument("--physical-arm", choices=("q25", "q50", "adaptive-combined"))
    args = parser.parse_args()
    capture_arm = args.physical_arm or args.mode
    probes = args.probes.resolve()
    sys.path[:0] = [str(args.rule_root.resolve()), *(str(probes / name) for name in ("v5", "v4", "v3", "v2", "."))]
    import torch
    from onset_stream import Detector as LegacyDetector
    from state_prescreen import annotate
    from probe_stream import Detector, FrozenProbe

    torch.set_num_threads(1)
    frozen = FrozenProbe(probes / "v5/release")
    prior = sorted((args.run / "logs/full_development").glob(f"*/r0/{args.task}/*/*/pair.json"))
    stride = int(args.mode[1:])
    if not prior:
        raise ValueError(f"No complete {args.mode} development runs for {args.task}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    with gzip.open(temporary, "wt") as out, torch.inference_mode():
        for file in prior:
            key = file.parent.relative_to(args.run / "logs/full_development")
            receipt = json.loads(file.read_text())
            arm = receipt["arms"][capture_arm]
            roll = args.run / "full_development" / key / capture_arm
            evidence = annotate(str(key), args.mode, roll, arm, args.task)
            if evidence["status"] != "automatic":
                raise ValueError(f"Invalid physical A/B for {key}: {evidence.get('error')}")
            with np.load(roll / "traj.npz", allow_pickle=False) as data:
                actions = np.column_stack([data[f"action_{name}"] for name in ACTION_KEYS]).astype(np.float32)
            dense = Detector(frozen, probes / "v3/release", args.task)
            boundary = Detector(frozen, probes / "v3/release", args.task)
            boundary_v4 = LegacyDetector(probes / "v4/release", probes / "v3/release", args.task)
            if boundary_v4.needs_telemetry:
                from onset_stream import measured
                with np.load(roll / "traj.npz", allow_pickle=False) as data:
                    telemetry = dict(data)
            trace = []
            previous_plan = None
            for q, line in enumerate((roll / "probe/alignment.jsonl").read_text().splitlines()):
                row = json.loads(line)
                step = row["control_step"]
                if step != stride * q:
                    raise ValueError(f"Unexpected {args.mode} clock for {key}")
                capture = roll / "probe" / row["probe_chunk"] / "arrays.npz"
                current = dense.score(capture, step)
                proposal = dense.plan.copy()
                action_history(dense, actions, step)
                edge, legacy_edge = None, None
                if step % 50 == 0:
                    edge = boundary.score(capture, step)
                    action_history(boundary, actions, step)
                    v4 = boundary_v4.score(capture, step, measured(telemetry, step) if boundary_v4.needs_telemetry else None)
                    legacy_edge = [v4["onset_score"], v4["interval_score"], v4["alarm"]]
                    action_history(boundary_v4, actions, step)
                raw_overlap_mse = None
                if previous_plan is not None and stride < 50:
                    overlap = 50 - stride
                    raw_overlap_mse = float(np.square(proposal[:overlap] - previous_plan[-overlap:]).mean())
                previous_plan = proposal
                trace.append({"t": step, "v4": [row["onset_score"], row["interval_score"], bool(row["alarm"])],
                              "dense": [current["score"], current["interval"], current["alarm"]],
                              "boundary": None if edge is None else [edge["score"], edge["interval"], edge["alarm"]],
                              "v4_boundary": legacy_edge,
                              "overlap_action_mse": raw_overlap_mse})
            out.write(json.dumps({"case": str(key), "seed": receipt["policy_seed"], "capture": trace,
                                  "truth": evidence, "capture_arm": capture_arm},
                                 ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(args.out)
    print(f"{args.task}: {len(prior)} verified {args.mode} development trajectories", flush=True)


if __name__ == "__main__":
    main()

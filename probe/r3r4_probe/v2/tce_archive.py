"""Check ActProbe TCE on archived variable-cadence tower runs separately from r3/r4."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from prepare import write_json


def calculate(path):
    with np.load(path, allow_pickle=False) as packet:
        clock = packet["query_step"]
        chunks = packet["chunk"]
        stream = packet["stream"]
        ids = packet["rpc_id"]
    audit = json.loads((path.parent / "live-audit.json").read_text())
    checkpoint = audit["policy"]["stock"]
    if checkpoint["checkpoint_step"] != 59999 or checkpoint["action_horizon"] != 50:
        raise ValueError(f"Unexpected policy contract {path}")
    if chunks.shape != (len(clock), 50, 14) or np.any(np.diff(clock) <= 0) or len(set(ids)) != len(ids):
        raise ValueError(f"Unusable archived plans {path}")
    if not np.isfinite(chunks).all():
        raise ValueError(f"Nonfinite archived plan {path}")
    arcs, last_drive = [], None
    drive_pairs = shadow_samples = 0
    for i, (q, role) in enumerate(zip(clock, stream, strict=True)):
        if last_drive is not None:
            start = int(q - clock[last_drive])
            overlap = 50 - start
            drive_pairs += role == "drive"
            shadow_samples += role == "shadow"
            if overlap > 0:
                diff = (chunks[i, :overlap] - chunks[last_drive, start:]) ** 2
                arcs.append({"previous_drive_step": int(clock[last_drive]), "step": int(q), "role": str(role),
                             "overlap": overlap, "raw_mse": float(diff.mean()),
                             "arm_mse": float(diff[:, [*range(6), *range(7, 13)]].mean()),
                             "grip_mse": float(diff[:, [6, 13]].mean())})
        if role == "drive":
            last_drive = i
    return {"mode": audit["mode"], "identity": audit["identity"], "terminal": audit["real_verdict"]["verdict"],
            "drive_pairs": drive_pairs, "shadow_queries_after_drive": shadow_samples, "overlap_pairs": arcs}


def compare(root):
    data = []
    for packet in sorted(root.rglob("variable-whitebox.npz")):
        data.append({"packet": str(packet.relative_to(root)), **calculate(packet)})
    summary = {}
    for name in sorted({report["mode"] for report in data}):
        values = [r for r in data if r["mode"] == name]
        merged = [arc for value in values for arc in value["overlap_pairs"]]
        summary[name] = {"rollouts": len(values), "drive_pairs": sum(r["drive_pairs"] for r in values),
                         "drive_overlap_pairs": sum(a["role"] == "drive" for a in merged),
                         "shadow_overlap_pairs": sum(a["role"] == "shadow" for a in merged),
                         "overlap_lengths": dict(Counter(a["overlap"] for a in merged)),
                         "p50_drive_raw_mse": float(np.median([a["raw_mse"] for a in merged if a["role"] == "drive"]))
                         if any(a["role"] == "drive" for a in merged) else None}
    return {"purpose": "diagnostics only; these archives do not share the r3/r4 A/B timeline",
            "summary": summary, "archives": data}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.source)
    write_json(args.out, result)
    print(json.dumps(result["summary"], indent=2))

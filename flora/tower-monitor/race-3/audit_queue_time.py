#!/usr/bin/env python3
"""Check which component of a visual score delay is due to RGB acquisition or processing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from stage import sha


def stats(values):
    return {name: float(np.quantile(values, rank)) for name, rank in (("p50", .5), ("p95", .95), ("max", 1.0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", type=Path)
    args = parser.parse_args()
    summary = args.embeddings / "summary.json"
    metadata = json.loads(summary.read_text())
    receipts, count, lagged = [], 0, 0
    for row in metadata["files"]:
        path = args.embeddings / f"{row['id']}.npz"
        if sha(path) != row["sha256"]:
            raise ValueError(f"Changed visual replay state in {row['id']}")
        with np.load(path, allow_pickle=False) as d:
            o, p, r, a = (d[name] for name in ("observed", "packets", "requests", "available"))
            wait = d["latencies_ms"][:, 3].astype(np.float64) * 40
            decomposition = np.column_stack(((p - o) * 40, (r - p) * 40,
                                             wait, d["latencies_ms"][:, 0], d["latencies_ms"][:, 1] - d["latencies_ms"][:, 0]))
            if not np.allclose((a - o) * 40, decomposition.sum(axis=1), atol=.01):
                raise RuntimeError(f"The encoder clock cannot be reconstructed for {row['id']}")
            lagged += int(np.count_nonzero(wait > 1e-7))
            part = (a - o) * 40
            receipts.append(np.column_stack((decomposition, part)))
            count += len(a)
    split = np.concatenate(receipts)
    names = ("latest_observation_to_packet_watermark_ms", "packet_watermark_to_request_ms", "request_queue_ms",
             "adapter_ms", "encoder_only_ms", "observed_frame_to_embedding_ms")
    report = {"feature_job": metadata["job"], "feature_summary_sha256": sha(summary), "episodes": len(receipts),
              "embedding_points": count, "points_waiting_behind_earlier_service": lagged,
              "latency_components": {name: stats(split[:, i]) for i, name in enumerate(names)}}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

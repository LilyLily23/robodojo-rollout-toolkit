#!/usr/bin/env python3
"""Check the fixed consensus, loss persistence and four actual vote timings per observation."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, deque
from pathlib import Path
from statistics import median, quantiles

from stage import sha


def read_rows(path):
    result = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["id"]
            if key in result:
                raise ValueError(f"Duplicate episode {key}")
            result[key] = row
    return result


def logit(value):
    value = min(1 - 1e-6, max(1e-6, value))
    return math.log(value / (1 - value))


def audit(source, first, ablated, cuts, gap, metrics, durations):
    key = source["id"]
    if ablated != {**first, "threat_points": []}:
        raise ValueError(f"Ablation must contain byte-equivalent loss points: {key}")
    events = {"threat": [], "loss": []}
    recent = deque(maxlen=2)
    last_loss = None
    prior_finish = 0.0
    for row in source["votes"]:
        channel, step = row["channel"], row["observed"]
        complete = row["consensus_available"]
        started = row["readout_started"]
        embedding = row["embedding_ready"]
        finished = row["individual_available"]
        raw = row["individual_raw_scores"]
        if (len(finished) != 4 or len(raw) != 4 or min(raw) < 0.0 or max(raw) > 1.0 or step > embedding
                or prior_finish > started or embedding > started or complete < finished[-1]
                or not all(math.isfinite(v) for v in (embedding, started, complete, *raw, *finished))
                or not all(a <= b for a, b in zip([started, *finished], finished))):
            raise ValueError(f"Invalid individual vote timings for {key}/{channel}@{step}")
        prior_finish = complete
        durations[channel].append(40.0 * (complete - started))
        metrics[channel] += 1
        if channel == "loss":
            if last_loss is not None and not 0 < step - last_loss <= gap:
                recent.clear()
            last_loss = step
            recent.append(raw)
            raw = list(map(min, zip(*recent))) if len(recent) == 2 else None
        expected = None if raw is None else 1.0 / (1.0 + math.exp(-min(logit(value) - cut for value, cut in zip(raw, cuts[channel], strict=True))))
        actual = row["consensus_probability"]
        if (actual is None) != (expected is None) or actual is not None and not math.isclose(actual, expected, abs_tol=1e-12):
            raise ValueError(f"Consensus score does not match four verified votes for {key}/{channel}@{step}")
        if actual is not None:
            events[channel].append([step, complete, actual])
            metrics[f"emitted_{channel}"] += 1
    if first != {"id": key, **{f"{mode}_points": stream for mode, stream in events.items()}}:
        raise ValueError(f"Prediction clocks differ from the four measured readouts for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("vision", type=Path)
    args = parser.parse_args()
    path = args.candidate / "frozen.json"
    candidate = json.loads(path.read_text())
    receipt = json.loads((args.vision / "receipt.json").read_text())
    if (receipt["candidate_sha256"] != sha(path) or len(candidate["members"]) != 4
            or candidate["loss_persist"] != 2):
        raise ValueError("Clock receipts cannot describe a different frozen model")
    modes = ("threat", "loss")
    cuts = {channel: [logit(member["cutoffs"][channel]["threshold"]) for member in candidate["members"]] for channel in modes}
    files = ("vote-clocks.jsonl", "predictions.jsonl", "loss-only-predictions.jsonl")
    if any(sha(args.vision / name) != receipt["output_sha256"][name] for name in files):
        raise ValueError("A consensus output changed after recording")
    measured, predicted, ablated = [read_rows(args.vision / name) for name in files]
    if not measured.keys() == predicted.keys() == ablated.keys() or len(measured) != receipt["episodes"]:
        raise ValueError("Readout and prediction episode IDs differ")
    counts, elapsed = Counter(), {name: [] for name in modes}
    for key, trace in measured.items():
        audit(trace, predicted[key], ablated[key], cuts, candidate["loss_max_gap_steps"], counts, elapsed)
    if any(counts[f"emitted_{name}"] != receipt["candidate_streams"][name] for name in modes):
        raise ValueError("Consensus point count differs from recorded receipt")
    timing = {name: {"serial_readout_ms_p50": median(elapsed[name]),
                     "serial_readout_ms_p95": quantiles(elapsed[name], n=20, method="inclusive")[18]} for name in modes}
    print(json.dumps({"candidate_sha256": sha(path), "episodes": len(measured), "vote_counts": counts,
                      "predictions_sha256": receipt["output_sha256"]["predictions.jsonl"], "timing": timing}, indent=2))


if __name__ == "__main__":
    main()

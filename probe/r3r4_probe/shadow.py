"""Replay the selected checkpoint on q50 observations and trace hypothetical prefix cuts."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from adaptive import Cadence, OnlineProbe
from data import DELIVERY, layout_key, write_json


def examine(row, scores, risk25, risk50):
    policy = Cadence(risk25, risk50)
    clock = np.asarray(row["clocks"])
    prefix = np.array([policy.choose(s["risk"])[0] for s in scores], dtype=int)
    all_short = np.flatnonzero(prefix < 50)
    first = int(all_short[0]) if len(all_short) else None
    count = Counter(episodes=1, archived_queries=len(clock), events=len(row["events"]),
                    short_recommendations=len(all_short), first_cut=int(first is not None))
    count.update({f"prefix_{n}": int((prefix == n).sum()) for n in (10, 25, 50)})
    events = []
    for event in row["events"]:
        lead = event["a"] - clock
        possible = (0 < lead) & (lead <= 50)
        before_a = possible & (prefix < lead)
        can_short = possible & (prefix < 50)
        first_cut = first is not None and bool(before_a[first])
        count.update(recommended_before_a=int(can_short.any()),
                     hypothetical_new_observation_before_a=int(before_a.any()),
                     first_cut_before_a=int(first_cut))
        events.append({"a": event["a"], "b": event["b"], "q50_queries_with_cut_before_a": clock[before_a].tolist(),
                       "first_cut_before_a": first_cut})
    return count, {"id": row["id"], "clocks": clock.tolist(), "recommended_prefix": prefix.tolist(),
                   "first_cut": None if first is None else int(clock[first]), "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=DELIVERY / "raw")
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(args.split.read_text())
    results = json.loads((args.run / "results.json").read_text())
    if manifest["annotation_sha256"] != results["annotation_sha256"]:
        raise ValueError("Probe weights and split use different annotations")
    assignment = {split: sorted({layout_key(r) for r in manifest["episodes"] if r["split"] == split})
                  for split in ("train", "development", "calibration", "test", "closed_loop")}
    write_json(args.run / "layouts.json", assignment)
    weights = args.run / "SAFE-LSTM.pt"
    matched = {}
    with gzip.open(args.run / "SAFE-LSTM-query-scores.jsonl.gz", "rt") as source:
        for line in source:
            row = json.loads(line)
            if row["split"] == "test":
                matched[row["id"]] = row
    timings = []
    reports = {str(budget): {"all": Counter(), "video_confirmed": Counter()} for budget in (10, 20)}
    traces = {str(budget): [] for budget in (10, 20)}
    error = 0.
    for row in manifest["episodes"]:
        if row["split"] != "test":
            continue
        task, selector, layout = layout_key(row)
        folder = args.raw / f"round-{row['round']:02d}" / task / f"selector{selector}" / f"layout{layout}"
        probe = OnlineProbe(weights, task)
        outputs = []
        for query, step in enumerate(row["clocks"]):
            path = folder / f"probe/hidden/query-{query:06d}/arrays.npz"
            reading = probe.score(path, step)
            if reading["tce_overlap_steps"] or reading["tce_raw_mse"] is not None:
                raise ValueError(f"Unexpected query overlap for {path}")
            outputs.append(reading)
            if query > 0:
                timings.append((reading["score_ready_monotonic_ns"] - reading["score_start_monotonic_ns"]) / 1e6)
            for head, risk in reading["risk"].items():
                error = max(error, abs(risk - matched[row["id"]]["scores"][head][query]))
        card = results["models"]["SAFE-LSTM"]["event_operating_points"]
        for budget in reports:
            count, details = examine(row, outputs, card[f"a25@{budget}"]["calibration"]["value"],
                                     card[f"a50@{budget}"]["calibration"]["value"])
            reports[budget]["all"].update(count)
            if row["status"] == "labeled":
                reports[budget]["video_confirmed"].update(count)
            traces[budget].append(details)
    if error > 3e-5:
        raise RuntimeError(f"Streaming checkpoint differed from batched evaluation by {error}")
    report = {"mode": "q50_shadow_only", "max_abs_difference_from_batch": error,
              "warm_score_ms_including_disk": dict(zip(("p50", "p95"), map(float, np.quantile(timings, [.5, .95])), strict=True)),
              "operating_points": reports, "per_episode": traces}
    write_json(args.run / "adaptive-shadow.json", report)
    print(json.dumps({key: val for key, val in report.items() if key != "per_episode"}, indent=2))


if __name__ == "__main__":
    main()

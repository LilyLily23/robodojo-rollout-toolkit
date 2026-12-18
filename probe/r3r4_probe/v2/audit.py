"""Evaluate confirmed event windows without editing the original labels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from policy import read_scores
from prepare import write_json
from data import frame_to_step


def run(args):
    rows = {r["id"]: r for r in json.loads((args.cache / "manifest.json").read_text())["episodes"]}
    review = list(csv.DictReader(args.review.open(), delimiter="\t"))
    supported = [sample for sample in review if sample["status"] == "supported"]
    base = json.loads((args.run / "base/results.json").read_text())
    extension = json.loads((args.run / "extension/results.json").read_text())
    scores = {}
    for root, results in (("base", base["results"]), ("extension", extension)):
        for name, result in results.items():
            file = args.run / root / f"val-{name}.jsonl.gz"
            if file.is_file():
                scores[name] = ({r["id"]: r for r in read_scores(file)}, result["calibration"]["a50"]["0.1"]["value"])
    detail = {}
    first = {}
    for entry in review:
        key = entry["episode_id"]
        row = rows[key]
        if row["fold"] != -1:
            raise ValueError(f"Unexpected training sample in the validation video audit {key}")
        if entry["status"] != "supported":
            continue
        clock = np.asarray(row["clocks"])
        start, stop = [frame_to_step(int(entry[name]), row["query_frames"]) for name in ("a_min_frame", "a_max_frame")]
        measure = {name: [bool(((0 < a - clock) & (a - clock <= 50)
                                & (np.asarray(score[key]["scores"]["a50"]) > cutoff)).any())
                          for a in range(start, stop+1)] for name, (score, cutoff) in scores.items()}
        detail[key] = {"onset_control_interval": [start, stop],
                       "robust_hit_by_model": {name: all(outcome) for name, outcome in measure.items()},
                       "possible_hit_by_model": {name: any(outcome) for name, outcome in measure.items()}}
        first[key] = {}
    release = json.loads((args.run / "release.json").read_text())
    for mode, policy in release["policies"].items():
        for record in policy["validation_q50_replay"]["all"]["per_episode"]:
            key = record["id"]
            if key in detail:
                a, b = detail[key]["onset_control_interval"]
                q, k = record["first_step"], record["first_length"]
                first[key][mode] = {"robust": bool(q is not None and q + k < a and b - q <= 50),
                                    "possible": bool(q is not None and max(a, q + k + 1) <= min(b, q + 50))}
    out = {"reviewed": len(review), "onset_windows_supported": len(supported),
           "recovery_windows_supported": sum(bool(r["b_min_frame"]) for r in supported),
           "early_matches": {name: {"robust": sum(sample["robust_hit_by_model"][name] for sample in detail.values()),
                                    "possible": sum(sample["possible_hit_by_model"][name] for sample in detail.values())}
                             for name in scores},
           "first_shortening_before_onset": {mode: {key: sum(value[mode][key] for value in first.values())
                                                     for key in ("robust", "possible")} for mode in release["policies"]},
           "audit": detail}
    write_json(args.run / "video-audit.json", out)
    print({k: v for k,v in out.items() if k != "audit"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--review", type=Path, default=Path(__file__).with_name("review_windows.tsv"))
    run(parser.parse_args())

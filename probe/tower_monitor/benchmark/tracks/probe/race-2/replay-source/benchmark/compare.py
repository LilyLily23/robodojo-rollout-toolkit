"""Compare paired blind-test decisions by resampling layouts within selector."""

import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

from score import read_jsonl, sha256


METRICS = {
    "timely_recall": (lambda row: row["target"] == "positive" and row["window"] is not None, "timely"),
    "episode_false_alarm": (lambda row: row["target"] == "negative", "false_alarm"),
}


def quantile(sorted_values, probability):
    position = (len(sorted_values) - 1) * probability
    start = int(position)
    end = min(start + 1, len(sorted_values) - 1)
    return sorted_values[start] + (position - start) * (sorted_values[end] - sorted_values[start])


def paired_interval(rows, left, right, wanted, draws, rng):
    bins = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        samples = bins[(row["selector"], row["layout"])]
        samples[0] += left[row["id"]]["outcome"] == wanted
        samples[1] += right[row["id"]]["outcome"] == wanted
        samples[2] += 1
    if not bins:
        return {"episodes": 0, "layouts": 0, "left": None, "right": None, "difference": None, "interval95": None}
    strata = defaultdict(list)
    for (selector, _), counts in sorted(bins.items()):
        strata[selector].append(counts)
    left_hits, right_hits, total = (sum(values) for values in zip(*bins.values(), strict=True))
    estimate = (left_hits - right_hits) / total
    values = []
    if any(len(group) > 1 for group in strata.values()):
        for _ in range(draws):
            resamples = [row for group in strata.values() for row in rng.choices(group, k=len(group))]
            first, second, count = (sum(column) for column in zip(*resamples, strict=True))
            values.append((first - second) / count)
    values.sort()
    return {
        "episodes": total, "layouts": len(bins), "left": left_hits / total, "right": right_hits / total,
        "difference": estimate, "interval95": [quantile(values, p) for p in (0.025, 0.975)] if values else None,
    }


def score_report(label, path, ids, reference_digest):
    record = json.loads(path.read_text())
    if record["references_sha256"] != reference_digest:
        raise ValueError(f"Method {label} used another reference version")
    cases = {case["id"]: case for case in record["cases"]}
    if len(cases) != len(record["cases"]) or cases.keys() != ids:
        raise ValueError(f"Method {label} did not score exactly the reference inventory")
    return record["calibration_budget"], cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("--method", nargs=2, metavar=("NAME", "SCORE_REPORT"), action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=61125)
    args = parser.parse_args()
    if len(args.method) < 2 or len({name for name, _ in args.method}) != len(args.method) or args.draws < 1:
        parser.error("Supply at least two uniquely named methods and a positive number of draws")
    references = read_jsonl(args.references)
    blind = [row for row in references.values() if row["split"] == "blind"]
    if not blind:
        raise ValueError("No blind episodes in reference inventory")
    digest = sha256(args.references)
    methods = {name: score_report(name, Path(path), references.keys(), digest) for name, path in args.method}
    budgets = {budget for budget, _ in methods.values()}
    if len(budgets) != 1:
        raise ValueError("Methods used different calibration budgets")
    rng = random.Random(args.seed)
    pairs = []
    for (left_name, (_, left)), (right_name, (_, right)) in itertools.combinations(methods.items(), 2):
        metrics = {name: paired_interval([row for row in blind if predicate(row)], left, right, wanted,
                                         args.draws, rng) for name, (predicate, wanted) in METRICS.items()}
        pairs.append({"left": left_name, "right": right_name, "metrics": metrics})
    report = {"blind_episodes": len(blind), "references_sha256": digest, "calibration_budget": budgets.pop(),
              "bootstrap_draws": args.draws, "bootstrap_seed": args.seed, "pairs": pairs}
    with args.output.open("x") as file:
        json.dump(report, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()

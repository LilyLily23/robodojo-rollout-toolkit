"""Score causal first alarms against frozen, adjudicated episode targets."""

import argparse
import json
import math
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from statistics import median


def read_jsonl(path):
    rows = {}
    with path.open() as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"]
            if key in rows:
                raise ValueError(f"Duplicate episode {key} in {path}")
            rows[key] = row
    if not rows:
        raise ValueError(f"No episodes in {path}")
    return rows


def sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def validate_row(reference, points, splits):
    episode = reference["id"]
    selector, layout = reference["selector"], reference["layout"]
    if layout not in splits[str(selector)][reference["split"]]:
        raise ValueError(f"Episode {episode} violates the frozen layout split")
    kind = reference["target"]
    window = reference.get("window")
    damage = reference.get("loss_step")
    steps = reference["steps"]
    if kind not in ("positive", "negative", "unknown"):
        raise ValueError(f"Unknown target for {episode}: {kind}")
    if kind == "positive" and not (isinstance(damage, int) and 1 <= damage <= steps):
        raise ValueError(f"Invalid damage onset for {episode}")
    if window is not None and (kind != "positive" or not 0 <= window[0] <= window[1] < damage):
        raise ValueError(f"Invalid actionable window for {episode}")
    previous = -1
    for observed_at, available_at, score in points:
        if not (0 <= observed_at <= steps and observed_at <= available_at and previous <= available_at
                and math.isfinite(available_at) and math.isfinite(score)):
            raise ValueError(f"Invalid or unordered score availability in {episode}")
        previous = available_at


def first_alarm_point(points, threshold, steps):
    return next((point for point in points if point[1] <= steps and point[2] > threshold), None)


def first_alarm(points, threshold, steps):
    point = first_alarm_point(points, threshold, steps)
    return point[1] if point is not None else None


def outcome(reference, alarm):
    if reference["target"] == "negative":
        return "false_alarm" if alarm is not None else "clear"
    if reference["target"] == "unknown":
        return "unknown"
    if reference["window"] is None:
        return "no_window"
    if alarm is None:
        return "miss"
    first, last = reference["window"]
    if alarm < first:
        return "early"
    if alarm <= last:
        return "timely"
    return "short" if alarm < reference["loss_step"] else "late"


def summarize(cases):
    examples = [row for row, _, _ in cases]
    counts = Counter(result["outcome"] for _, _, result in cases)
    positive = [row for row in examples if row["target"] == "positive" and row["window"] is not None]
    negatives = [row for row in examples if row["target"] == "negative"]
    success = [result for row, _, result in cases if row["success"]]
    recovered = [result for row, _, result in cases if row["target"] == "negative"
                 and "recovered_disturbance" in row.get("risk_dispositions", ())]
    leads = [result["lead_steps"] for _, _, result in cases if result["lead_steps"] is not None]

    def layout_count(rows):
        return len({(row["selector"], row["layout"]) for row in rows})

    scored_in_window = sum(
        any(row["window"][0] <= point[1] <= row["window"][1] for point in points)
        for row, points, _ in cases if row["target"] == "positive" and row["window"] is not None
    )
    with_queries = [row for row in positive if row.get("policy_query_steps") is not None]
    queries_in_window = sum(any(row["window"][0] <= step <= row["window"][1] for step in row["policy_query_steps"])
                            for row in with_queries)
    return {
        "episodes": len(examples),
        "layouts": layout_count(examples),
        "episodes_with_available_scores": sum(any(point[1] <= row["steps"] for point in points)
                                              for row, points, _ in cases),
        "outcomes": dict(counts),
        "scores_available_in_window": {"numerator": scored_in_window, "denominator": len(positive)},
        "policy_query_in_window": {"numerator": queries_in_window, "denominator": len(with_queries)},
        "timely_recall": {"numerator": counts["timely"], "denominator": len(positive), "layouts": layout_count(positive)},
        "episode_false_alarm": {"numerator": counts["false_alarm"], "denominator": len(negatives), "layouts": layout_count(negatives)},
        "success_episode_alarm": {"numerator": sum(item["first_alarm"] is not None for item in success),
                                  "denominator": len(success)},
        "recovered_disturbance_episode_alarm": {"numerator": sum(item["first_alarm"] is not None for item in recovered),
                                                "denominator": len(recovered)},
        "median_lead_steps_for_alarm": median(leads) if leads else None,
    }


def score_targets(references, predictions, splits, budget):
    if set(references) != set(predictions):
        raise ValueError("Prediction and reference episode IDs differ")
    maxima = []
    for key, reference in references.items():
        points = predictions[key]["points"]
        validate_row(reference, points, splits)
        if reference["split"] == "cal" and reference["target"] == "negative":
            maxima.append(max((value for _, time, value in points if time <= reference["steps"]), default=-math.inf))
    if not maxima:
        raise ValueError("Calibration has no adjudicated negatives")
    threshold = sorted(maxima)[len(maxima) - math.floor(budget * len(maxima)) - 1]
    if not math.isfinite(threshold):
        raise ValueError("The selected threshold lacks a finite calibration score")
    reports = {}
    cases = []
    for key, reference in references.items():
        points = predictions[key]["points"]
        point = first_alarm_point(points, threshold, reference["steps"])
        observed_at, alarm, alarm_score = point if point is not None else (None, None, None)
        damage = reference["loss_step"] if reference["target"] == "positive" else None
        lead = damage - alarm if damage is not None and alarm is not None else None
        candidate_step = math.floor(alarm) + 1 if alarm is not None else None
        result = {"id": key, "outcome": outcome(reference, alarm), "first_alarm": alarm,
                  "alarm_input_step": observed_at, "alarm_score": alarm_score, "lead_steps": lead,
                  "first_possible_command_step": candidate_step,
                  "nominal_command_lead_steps": damage - candidate_step if lead is not None else None}
        cases.append((reference, points, result))
    for tag in ("train", "cal", "blind"):
        group = [case for case in cases if case[0]["split"] == tag]
        report = summarize(group)
        for field in ("mechanism", "phase", "selector"):
            values = sorted({str(ref[field]) for ref, _, _ in group if ref.get(field) is not None})
            report[f"by_{field}"] = {value: summarize([case for case in group if str(case[0].get(field)) == value])
                                      for value in values}
        reports[tag] = report
    return {"threshold": threshold, "calibration_budget": budget, "summaries": reports,
            "cases": [result for _, _, result in cases]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path, help="adjudicated JSONL with selector, layout, split, steps, target, window, loss_step, and success")
    parser.add_argument("predictions", type=Path, help="JSONL with id and points [[input step, available step, score], ...]")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=0.10)
    args = parser.parse_args()
    if not 0 <= args.budget < 1:
        parser.error("Budget must be in [0,1)")
    splits = json.loads(Path(__file__).with_name("layout_splits.json").read_text())["selectors"]
    report = score_targets(read_jsonl(args.references), read_jsonl(args.predictions), splits, args.budget)
    report["references_sha256"] = sha256(args.references)
    report["predictions_sha256"] = sha256(args.predictions)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()

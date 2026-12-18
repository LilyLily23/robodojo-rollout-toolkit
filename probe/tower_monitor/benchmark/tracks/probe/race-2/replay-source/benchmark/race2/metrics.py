"""Calibrate and score distinct causal threat, loss and terminal streams."""

from collections import Counter
from itertools import product
import math
from statistics import median


BUDGET = 0.10
GRACE_STEPS = 25
TERMINAL_LOOKBACK = 50
CHANNELS = ("threat", "loss")


def horizon(reference, channel):
    return reference["steps"] + (0 if channel == "threat" else GRACE_STEPS)


def validate(references, predictions):
    if not references or references.keys() != predictions.keys():
        raise ValueError("Prediction and reference episode IDs differ")
    has_terminal = ["terminal_points" in row for row in predictions.values()]
    if any(has_terminal) and not all(has_terminal):
        raise ValueError("A terminal submission must include terminal_points for every episode; missing input uses []")
    channels = CHANNELS + (("terminal",) if all(has_terminal) else ())
    for identifier, reference in references.items():
        prediction = predictions[identifier]
        steps = reference["steps"]
        for channel in channels:
            points = prediction.get(f"{channel}_points")
            if not isinstance(points, list):
                raise ValueError(f"Missing {channel}_points for {identifier}")
            previous = -1
            for point in points:
                if (not isinstance(point, (list, tuple)) or len(point) != 3
                        or any(type(value) not in (int, float) or not math.isfinite(value) for value in point)):
                    raise ValueError(f"Invalid {channel} point for {identifier}: {point}")
                observed, available, _ = point
                if not (0 <= observed <= steps and observed <= available and previous <= available):
                    raise ValueError(f"Noncausal or unordered {channel} points for {identifier}")
                previous = available
    return channels


def stream(reference, prediction, channel):
    return [point for point in prediction[f"{channel}_points"] if point[1] <= horizon(reference, channel)]


def terminal_point(reference, prediction):
    first = max(0, reference["steps"] - TERMINAL_LOOKBACK)
    points = (point for point in stream(reference, prediction, "terminal") if point[0] >= first)
    return max(points, key=lambda point: (point[1], point[0]), default=None)


def threshold_options(maxima, budget):
    finite = sorted((value for value in maxima.values() if value is not None), reverse=True)
    if not finite:
        return [(0, None, set())]
    options = []
    for allowed in range(min(budget, len(finite) - 1) + 1):
        threshold = finite[allowed]
        alerts = {identifier for identifier, value in maxima.items() if value is not None and value > threshold}
        options.append((allowed, threshold, alerts))
    return options


def calibrate(references, predictions, *, budget=BUDGET, terminal=False):
    if not math.isfinite(budget) or not 0 <= budget < 1:
        raise ValueError("The false-alarm budget must be a finite proportion in [0, 1)")
    negatives = {identifier: row for identifier, row in references.items() if row["target"] == "negative"}
    if not negatives:
        raise ValueError("At least one adjudicated calibration negative is required")
    allowed = math.floor(budget * len(negatives))
    maxima = {
        channel: {key: max((point[2] for point in stream(ref, predictions[key], channel)), default=None)
                  for key, ref in negatives.items()}
        for channel in CHANNELS
    }
    feasible = [(threat, loss) for threat, loss in product(*(threshold_options(maxima[channel], allowed) for channel in CHANNELS))
                if len(threat[2] | loss[2]) <= allowed]
    threat, loss = max(feasible, key=lambda pair: (min(pair[0][0], pair[1][0]), pair[0][0] + pair[1][0], pair[1][0]))
    calibration = {"budget": budget, "false_alarm_allowance": allowed, "negative_episodes": len(negatives),
                   "joint_calibration_false_alarms": len(threat[2] | loss[2])}
    for channel, choice in zip(CHANNELS, (threat, loss), strict=True):
        calibration[channel] = {"threshold": choice[1], "rank_allowance": choice[0], "negative_alarms": len(choice[2]),
                                "calibration_negatives_with_score": sum(value is not None for value in maxima[channel].values())}
    if terminal:
        passes = {identifier: row for identifier, row in references.items()
                  if row["terminal_source"] == "accepted_sim_verdict" and not row["terminal_failure"]}
        endpoint = {}
        for key, ref in passes.items():
            point = terminal_point(ref, predictions[key])
            endpoint[key] = point[2] if point is not None else None
        _, threshold, alerts = threshold_options(endpoint, math.floor(budget * len(passes)))[-1]
        calibration["terminal"] = {"threshold": threshold, "passed_episodes": len(passes), "pass_alarms": len(alerts),
                                   "passes_with_score": sum(value is not None for value in endpoint.values())}
    return calibration


def first_crossing(points, threshold):
    if threshold is None:
        return None
    return next((point for point in points if point[2] > threshold), None)


def outcome(reference, channel, first):
    target = reference["target"]
    if target == "negative":
        return "false_alarm" if first is not None else "clear"
    if target == "unknown":
        return "unknown"
    window = reference[f"{channel}_window"]
    if window is None:
        return "unbounded"
    if first is None:
        return "miss"
    if channel == "threat":
        start, loss_start = window
        available = first[1]
        if available < start:
            return "before_visible_threat"
        return "confirmed" if available < loss_start else "after_loss_start"
    if first[0] >= window[0]:
        return "confirmed"
    return "premature" if first[0] < reference["loss_step_bounds"][0] else "boundary_uncertain"


def score_case(reference, prediction, calibration):
    result = {"id": reference["id"], "target": reference["target"]}
    steps = reference["steps"]
    for channel in CHANNELS:
        points = stream(reference, prediction, channel)
        first = first_crossing(points, calibration[channel]["threshold"])
        window = reference[f"{channel}_window"]
        verdict = outcome(reference, channel, first)
        relevant = False
        if window is not None:
            start, end = window
            if channel == "threat":
                relevant = any(start <= point[1] < end for point in points)
            else:
                relevant = any(start <= point[0] <= end for point in points)
        result[channel] = {"outcome": verdict, "first_alarm": first, "any_score": bool(points),
                           "score_in_reference_window": relevant,
                           "within_episode": first is not None and first[1] <= steps,
                           "time_from_window_boundary": (first[1] - (window[1] if channel == "threat" else window[0])
                                                         if window is not None and first is not None else None)}
    result["any_alarm"] = any(result[channel]["first_alarm"] is not None for channel in CHANNELS)
    if reference["window"] is not None:
        narrow = reference["window"]
        first = result["threat"]["first_alarm"]
        result["old_window_hit"] = first is not None and narrow[0] <= first[1] <= narrow[1]
    else:
        result["old_window_hit"] = None
    if "terminal" in calibration:
        point = terminal_point(reference, prediction)
        threshold = calibration["terminal"]["threshold"]
        result["terminal"] = {"point": point, "failed": point is not None and threshold is not None and point[2] > threshold,
                              "known_failure": reference["terminal_failure"]}
    return result


def ratio(rows, predicate):
    return {"numerator": sum(bool(predicate(reference, result)) for reference, result in rows),
            "denominator": len(rows), "layouts": len({(reference["selector"], reference["layout"]) for reference, _ in rows})}


def summarize(references, cases):
    rows = [(ref, cases[key]) for key, ref in references.items()]
    negatives = [item for item in rows if item[0]["target"] == "negative"]
    summary = {"episodes": len(rows), "layouts": ratio(rows, lambda _, __: False)["layouts"],
               "targets": dict(Counter(ref["target"] for ref, _ in rows)),
               "joint_false_alarm": ratio(negatives, lambda _, result: result["any_alarm"])}
    for channel in CHANNELS:
        positive = [item for item in rows if item[0][f"{channel}_window"] is not None]
        times = [result[channel]["time_from_window_boundary"] for _, result in positive if result[channel]["outcome"] == "confirmed"]
        if channel == "threat":
            times = [-time for time in times]
        summary[channel] = {"recall": ratio(positive, lambda _, result: result[channel]["outcome"] == "confirmed"),
                            "coverage_in_window": ratio(positive, lambda _, result: result[channel]["score_in_reference_window"]),
                            "episode_coverage": ratio(rows, lambda _, result: result[channel]["any_score"]),
                            "false_alarm": ratio(negatives, lambda _, result: result[channel]["outcome"] == "false_alarm"),
                            "outcomes": dict(Counter(result[channel]["outcome"] for _, result in rows)),
                            "median_lead_or_delay_steps": median(times) if times else None}
        if channel == "loss":
            summary[channel]["confirmed_before_episode_end"] = ratio(positive, lambda _, result:
                result[channel]["outcome"] == "confirmed" and result[channel]["within_episode"])
    summary["narrow_window_diagnostic"] = ratio([item for item in rows if item[0]["window"] is not None],
                                                  lambda _, result: result["old_window_hit"])
    summary["negative_strata"] = {
        label: ratio([item for item in negatives if predicate(item[0])], lambda _, result: result["any_alarm"])
        for label, predicate in {
            "quiet": lambda ref: not ref["has_visible_risk"],
            "near_miss": lambda ref: "near_miss" in ref["risk_dispositions"],
            "recovered": lambda ref: "recovered_disturbance" in ref["risk_dispositions"],
        }.items()
    }
    if rows and "terminal" in rows[0][1]:
        known = [item for item in rows if item[0]["terminal_source"] == "accepted_sim_verdict"]
        failed = [item for item in known if item[0]["terminal_failure"]]
        passed = [item for item in known if not item[0]["terminal_failure"]]
        summary["terminal"] = {"recall": ratio(failed, lambda _, result: result["terminal"]["failed"]),
                               "false_alarm": ratio(passed, lambda _, result: result["terminal"]["failed"]),
                               "coverage": ratio(known, lambda _, result: result["terminal"]["point"] is not None)}
    return summary


def grade(references, predictions, *, budget=BUDGET):
    channels = validate(references, predictions)
    groups = {name: {key: ref for key, ref in references.items() if ref["split"] == name} for name in ("cal", "blind")}
    if set(references) != groups["cal"].keys() | groups["blind"].keys() or not groups["blind"]:
        raise ValueError("A formal submission must contain only the sealed calibration and holdout groups")
    calibration = calibrate(groups["cal"], predictions, budget=budget, terminal="terminal" in channels)
    cases = {key: score_case(ref, predictions[key], calibration) for key, ref in references.items()}
    return {"calibration": calibration, "summaries": {name: summarize(group, cases) for name, group in groups.items()},
            "cases": list(cases.values())}

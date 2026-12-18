"""Layout-held-out development reports and replay on the recorded control clock."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import math
import random
import sys
from time import perf_counter_ns

import numpy as np

from data import BENCHMARK, HORIZON, SPLITS, Signals, hard_kind, require
from learn import SEED, dispatch_slot, onset_step

sys.path.insert(0, str(BENCHMARK))
from compare import paired_interval
from score import first_alarm_point, outcome, summarize, validate_row

BUDGET = .10
SPLIT_GROUPS = json.loads(SPLITS.read_text())["selectors"]
BOOTSTRAP_DRAWS = 4000


def fold_plan(captures, refs):
    from sklearn.model_selection import StratifiedGroupKFold

    labels = [refs[cap.id]["target"] for cap in captures]
    groups = [cap.selector * 100 + cap.layout for cap in captures]
    negative_layouts = {cap.layout_key for cap in captures if refs[cap.id]["target"] == "negative"}
    for seed in range(SEED, SEED + 32):
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        tests = [[captures[index] for index in test] for _, test in splitter.split(captures, labels, groups)]
        if all(any(refs[cap.id].get("window") for cap in test) and
               sum(refs[cap.id]["target"] == "negative" for cap in test) >= 2 for test in tests):
            break
    else:
        raise ValueError("Could not form three layout-held-out dev groups with actionable positives and negatives")
    plans = []
    for i, test in enumerate(tests):
        held = {cap.layout_key for cap in test}
        candidates = sorted(negative_layouts - held, key=lambda key: sha256(f"170/{i}/{key}".encode()).digest())
        calibration_keys = set(candidates[:max(2, math.ceil(.4 * len(candidates)))])
        calibration = [cap for cap in captures if cap.layout_key in calibration_keys and
                       refs[cap.id]["target"] == "negative"]
        require(bool(calibration), "Dev calibration needs confirmed negative layouts")
        plans.append({"fold": i, "split_seed": seed, "test": test, "test_keys": held,
                      "cal": calibration, "cal_keys": calibration_keys})
    return plans


def replay(cap, signals, start_readout, schedules):
    points = {mode: [] for mode in schedules}
    audit = []
    score_time = []
    schedule_time = {mode: [] for mode in schedules}
    readout = start_readout()
    for q, hidden, chunk, rpc_id in zip(cap.query_step.tolist(), cap.hidden, signals.chunks, signals.rpc_ids, strict=True):
        t0 = perf_counter_ns()
        risk = readout(hidden, chunk)
        score_us = (perf_counter_ns() - t0) / 1000
        require(math.isfinite(risk), f"Non-finite score for {cap.id} at {q}")
        score_time.append(score_us)
        # Synchronous policy RPC: no control commands advance the counter before the reply and readout.
        info = {"observed_at": q, "risk_available_at": q, "rpc_request_id": rpc_id, "risk": risk,
                "cpu_score_us": score_us, "plans": {}}
        for mode, model in schedules.items():
            t0 = perf_counter_ns()
            offset, loss_offset = (0, None) if model is None else dispatch_slot(model, chunk)
            schedule_time[mode].append((perf_counter_ns() - t0) / 1000)
            due = q + offset
            require(q <= due < q + HORIZON, f"{cap.id}: decision is outside its RPC action chunk")
            # An episode-end event cancels an armed plan before the following command could run.
            dispatched = due < cap.steps
            if dispatched:
                points[mode].append([q, due, risk])
            info["plans"][mode] = {"planned_at": q, "due_at": due, "emitted_at": due if dispatched else None,
                                   "nominal_first_command": due + 1 if dispatched else None,
                                   "predicted_loss_step": q + loss_offset if loss_offset is not None else None,
                                   "canceled_by_episode_end": not dispatched}
        audit.append(info)
    return {mode: {"id": cap.id, "points": values, "policy_query_steps": cap.query_step.tolist(),
                   "score_emission": "rpc_reply" if mode == "direct" else "scheduled_control_tick",
                   "control_clock": "synchronous_rpc_replay", "end_to_end_latency_ms": None,
                   "cpu_score_us_p50": float(np.percentile(score_time, 50)),
                   "cpu_score_us_p95": float(np.percentile(score_time, 95)),
                   "cpu_schedule_us_p95": float(np.percentile(schedule_time[mode], 95)),
                   "query_audit": [{**info, "dispatch": info["plans"][mode]} for info in audit]}
            for mode, values in points.items()}


def public_row(row):
    return {**row, "query_audit": [{key: value for key, value in query.items() if key != "plans"}
                                    for query in row["query_audit"]]}


def score_rows(captures, signals, readout_factory, model, schedules):
    start = readout_factory(model)
    if captures:
        start()(captures[0].hidden[0], signals[captures[0].id].chunks[0])
        for schedule in schedules.values():
            if schedule is not None:
                dispatch_slot(schedule, signals[captures[0].id].chunks[0])
    outputs = {mode: {} for mode in schedules}
    for cap in captures:
        for mode, row in replay(cap, signals[cap.id], start, schedules).items():
            outputs[mode][cap.id] = public_row(row)
    return outputs


def threshold(captures, predictions, budget=BUDGET):
    maxima = sorted(max(value for _, _, value in predictions[cap.id]["points"]) for cap in captures)
    require(bool(maxima), "Cannot set a dev threshold without confirmed negatives")
    return maxima[len(maxima) - math.floor(budget * len(maxima)) - 1]


def case_row(ref, row, cutoff, fold):
    points = row["points"]
    validate_row(ref, points, SPLIT_GROUPS)
    point = first_alarm_point(points, cutoff, ref["steps"])
    observation, alarm, value = point if point is not None else (None, None, None)
    damage = ref["loss_step"] if ref["target"] == "positive" else None
    onset = onset_step(ref) if damage is not None else None
    lead = None if alarm is None or damage is None else damage - alarm
    risks_before_loss = [value for _, time, value in points if damage is None or time < damage]
    return {
        "id": ref["id"], "fold": fold, "threshold": cutoff, "outcome": outcome(ref, alarm),
        "first_alarm": alarm, "alarm_input_step": observation, "alarm_score": value,
        "lead_steps": lead, "first_possible_command_step": None if alarm is None else math.floor(alarm) + 1,
        "paper_style_pre_onset": None if onset is None else alarm is not None and alarm <= onset,
        "max_before_loss": max(risks_before_loss, default=None), "command_in_window": bool(
            alarm is not None and ref.get("window") and ref["window"][0] <= math.floor(alarm) + 1 <= ref["window"][1]),
    }


def pairs(refs, left, right, name, pred, event):
    pool = [ref for ref in refs if pred(ref)]
    result = paired_interval(pool, left, right, event, BOOTSTRAP_DRAWS, random.Random(SEED))
    # Missing positive/negative groups after dropping the sole layout have no defined rate.
    leave_out = []
    for group in sorted({(ref["selector"], ref["layout"]) for ref in pool}):
        remaining = [row for row in pool if (row["selector"], row["layout"]) != group]
        if remaining:
            delta = sum(int(left[ref["id"]]["outcome"] == event) - int(right[ref["id"]]["outcome"] == event)
                        for ref in remaining) / len(remaining)
            leave_out.append(delta)
    result["leave_one_layout_range"] = [min(leave_out), max(leave_out)] if leave_out else None
    return name, result


def actionable(ref):
    return ref["target"] == "positive" and ref.get("window") is not None


def negative(ref):
    return ref["target"] == "negative"


def comparisons(refs, left, right):
    return dict(pairs(refs, left, right, name, predicate, event) for name, predicate, event in
                (("timely_recall", actionable, "timely"), ("episode_false_alarm", negative, "false_alarm")))


def summarize_route(references, cases, predictions):
    rows = [(ref, predictions[ref["id"]]["points"], cases[ref["id"]]) for ref in references]
    totals = summarize(rows)
    for field in ("selector", "mechanism"):
        totals[f"by_{field}"] = {str(value): summarize([row for row in rows if row[0].get(field) == value])
                                  for value in sorted({ref[field] for ref in references if ref.get(field) is not None})}
    positive = [case for ref, _, case in rows if ref["target"] == "positive"]
    totals["paper_style_pre_disturbance_recall"] = {
        "numerator": sum(case["paper_style_pre_onset"] for case in positive), "denominator": len(positive)}
    totals["command_in_window"] = {"numerator": sum(case["command_in_window"] for case in cases.values()),
                                    "denominator": sum(actionable(ref) for ref in references)}
    totals["negative_by_kind"] = {}
    for kind in sorted({hard_kind(ref) for ref in references if negative(ref)}):
        matched = [(ref, case) for ref, _, case in rows if negative(ref) and hard_kind(ref) == kind]
        totals["negative_by_kind"][kind] = {"denominator": len(matched),
            "numerator": sum(case["outcome"] == "false_alarm" for _, case in matched),
            "layouts": len({(ref["selector"], ref["layout"]) for ref, _ in matched})}
    pings = [predictions[ref["id"]] for ref in references]
    totals["cpu_score_us_p95_across_queries"] = float(np.percentile(
        [query["cpu_score_us"] for row in pings for query in row["query_audit"]], 95))
    neg_max = [case["max_before_loss"] - case["threshold"] for ref, _, case in rows if negative(ref)]
    pos_max = [case["max_before_loss"] - case["threshold"] if case["max_before_loss"] is not None else -math.inf
               for case in positive]
    # Tie break only: fold-cutoff-centered discrimination before loss, not timely-recall AUROC.
    totals["pre_loss_pairwise_ranking"] = float(np.mean([
        float(p > n) + .5 * float(p == n) for p in pos_max for n in neg_max])) if pos_max and neg_max else None
    return totals


def select_route(reports):
    eligible = [(route, m) for route, m in reports.items()
                if m["episode_false_alarm"]["numerator"] <= math.floor(BUDGET * m["episode_false_alarm"]["denominator"])]
    pool = eligible or list(reports.items())

    def rank(item):
        route, m = item
        far, timely = m["episode_false_alarm"]["numerator"], m["timely_recall"]["numerator"]
        early = m["paper_style_pre_disturbance_recall"]["numerator"]
        false_on_near = sum(group["numerator"] for name, group in m["negative_by_kind"].items() if name != "other")
        return ((-timely, far) if eligible else (far, -timely)) + (
            false_on_near, -m["command_in_window"]["numerator"], -early,
            -(m["pre_loss_pairwise_ranking"] or 0), route)

    return min(pool, key=rank)[0], bool(eligible)


def verify_prefix(cap, signals, start, schedules):
    shortened = max(1, len(cap.query_step) // 2)
    require(shortened < len(cap.query_step), "Prefix check needs more than one query")
    limit = int(cap.query_step[shortened])
    partial = replace(cap, query_step=cap.query_step[:shortened], hidden=cap.hidden[:shortened], steps=limit)
    prefix = Signals(signals.chunks[:shortened], signals.rpc_ids[:shortened])
    before, after = replay(cap, signals, start, schedules), replay(partial, prefix, start, schedules)
    for mode, received in after.items():
        require([point for point in before[mode]["points"] if point[1] < limit] == received["points"],
                f"{cap.id}: {mode} predictions changed when future queries were removed")
        terminal = replace(partial, steps=int(partial.query_step[-1]) + 1)
        replayed = replay(terminal, prefix, start, {mode: schedules[mode]})[mode]["points"]
        require([point for point in received["points"] if point[1] < terminal.steps] == replayed,
                f"{cap.id}: {mode} terminal event altered a past decision")
    return shortened


def score_digest(predictions):
    canonical = [[key, row["points"]] for key, row in predictions.items()]
    return sha256(json.dumps(canonical, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

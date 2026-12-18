"""Analyze paired development rollouts and cadence-only shadow observations."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from benchmark import METRIC_NAMES, ROOT, read_json, thresholds, write_json
from fit_score_fusion import Fusion


def case_key(row):
    return (row["round"], row["task"], str(int(row["selector"])), str(int(row["layout"])))


def normalize(case):
    rnd, replica, task, selector, layout = case.split("/")
    if replica != "r0":
        raise ValueError(f"Unexpected replica: {case}")
    return case_key(dict(round=rnd, task=task, selector=selector.removeprefix("selector"),
                         layout=layout.removeprefix("layout")))


def load(root, mode, plan):
    runs = {}
    stride = int(mode[1:])
    for shard in sorted((root / mode).glob("*.jsonl.gz")):
        with gzip.open(shard, "rt") as source:
            for line in source:
                row = json.loads(line)
                key = normalize(row["case"])
                if key in runs or key not in plan or row["seed"] != plan[key]["policy_seed"]:
                    raise ValueError(f"Unexpected run or seed: {mode} {key}")
                trace, truth = row["capture"], row["truth"]
                steps = [r["t"] for r in trace]
                if (not trace or steps != list(range(0, stride * len(trace), stride))
                        or truth["clock"] != "control_step" or truth["id"] != row["case"]
                        or truth["arm"] != mode or truth["status"] != "automatic"):
                    raise ValueError(f"Incomplete capture or invalid A/B: {mode} {key}")
                if any((r["boundary"] is None) == (r["t"] % 50 == 0) for r in trace):
                    raise ValueError(f"Incorrect fixed boundary trace: {mode} {key}")
                runs[key] = row
    return runs


def first_alarm(trace, channel):
    return next((row["t"] for row in trace if row[channel] is not None and row[channel][2]), None)


def evaluate(events, first):
    if first is None:
        return [bool(events), False, False, False]
    near = any(e["a"] - 50 <= first <= e["a"] + 10 for e in events)
    combined = any(e["a"] - 50 <= first and (e.get("b") is None or first < e["b"]) for e in events)
    return [bool(events), near, combined, not combined]


def count(rows):
    n, near, combined, outside = np.asarray(rows, dtype=int).sum(0)
    return dict(episodes=len(rows), episodes_with_a=int(n), near=int(near),
                combined=int(combined), outside=int(outside))


def compare_by_layout(keys, left, right):
    by_layout = defaultdict(list)
    for i, key in enumerate(keys):
        by_layout[key[1:]].append(i)
    grouped = tuple(by_layout.values())
    if not grouped:
        return {}
    n_layouts = len(grouped)
    samples = np.random.default_rng(2601).integers(n_layouts, size=(4000, n_layouts))
    left = np.asarray(left, dtype=int)
    right = np.asarray(right, dtype=int)
    lb, rb = (np.stack([a[group].sum(0) for group in grouped])[samples].sum(1) for a in (left, right))
    sample_size = np.array([len(group) for group in grouped])[samples].sum(1)
    intervals = {}
    for i, name in enumerate(METRIC_NAMES, start=1):
        denom = (lb[:, 0], rb[:, 0]) if i < 3 else (sample_size, sample_size)
        keep = (denom[0] > 0) & (denom[1] > 0)
        if keep.any():
            delta = rb[keep, i] / denom[1][keep] - lb[keep, i] / denom[0][keep]
            intervals[name] = (np.quantile(delta, (.025, .975)) * 100).tolist()
    return intervals


def run(rows, keys, alarm):
    return [evaluate(rows[key]["truth"]["events"], alarm(rows[key]["capture"])) for key in keys]


def fusion_alarm(trace, shape, cutoff, release):
    base = np.asarray([[*q["v4"][:2], *q["dense"][:2]] for q in trace], dtype=np.float32)[None]
    above = np.flatnonzero(shape.score(base, release)[0].astype(np.float64) > cutoff)
    return trace[above[0]]["t"] if len(above) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "cadence_transfer.json")
    args = parser.parse_args()
    plan = {case_key(row): row for row in read_json(ROOT / "q25_development_plan.json")["full_development"]}
    physical25, physical50 = (load(args.root, mode, plan) for mode in ("q25", "q50"))
    keys = sorted(physical25.keys() & physical50.keys())
    if not keys or (not args.allow_partial and len(keys) != len(plan)):
        raise ValueError(f"Missing paired development runs: {len(keys)}/{len(plan)}")
    q25_boundary = run(physical25, keys, lambda trace: first_alarm(trace, "boundary"))
    q25_dense = run(physical25, keys, lambda trace: first_alarm(trace, "dense"))
    q50 = run(physical50, keys, lambda trace: first_alarm(trace, "dense"))
    for key in keys:
        trace50 = physical50[key]["capture"]
        if any(row["boundary"] != row["dense"] for row in trace50):
            raise ValueError(f"q50 dense/boundary shadow divergence at {key}")
    fusion = read_json(ROOT / "frozen_fusion.json")["candidates"]
    release = thresholds()
    fusion_result = {}
    for name, params in fusion.items():
        shape, cutoff = Fusion(**params["shape"]), params["cutoff"]
        def alarm(trace):
            return fusion_alarm(trace, shape, cutoff, release)
        f25, f50 = (run(roll, keys, alarm) for roll in (physical25, physical50))
        fusion_result[name] = {
            "physical_q25_at_q25": count(f25), "physical_q50_at_q50": count(f50),
            "intervals_q25_minus_q50_pp": compare_by_layout(keys, f50, f25),
        }
    detail = []
    for key in keys:
        r25, r50 = physical25[key], physical50[key]
        detail.append(dict(case=r25["case"], seed=r25["seed"], events_q25=r25["truth"]["events"],
                           events_q50=r50["truth"]["events"], first_q25_dense=first_alarm(r25["capture"], "dense"),
                           first_q25_boundary=first_alarm(r25["capture"], "boundary"),
                           first_q50=first_alarm(r50["capture"], "dense")))
    data = {
        "scope": "Calibration-layout development cases; paired reset, fixed released thresholds, separate physical A/B.",
        "plan_cases": len(plan), "scored": {"q25": len(physical25), "q50": len(physical50)}, "paired": len(keys),
        "unpaired": {"q25": [list(k) for k in sorted(physical25.keys() - physical50.keys())],
                     "q50": [list(k) for k in sorted(physical50.keys() - physical25.keys())]},
        "released_v5": {"physical_q25_at_q25": count(q25_dense), "physical_q25_at_q50": count(q25_boundary),
                        "physical_q50_at_q50": count(q50),
                        "observation_only_intervals_pp": compare_by_layout(keys, q25_boundary, q25_dense),
                        "execution_schedule_intervals_pp": compare_by_layout(keys, q50, q25_boundary)},
        "frozen_score_fusion": fusion_result, "detail": detail,
    }
    write_json(args.output, data)
    print(json.dumps({k: data[k] for k in ("scored", "paired", "released_v5")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

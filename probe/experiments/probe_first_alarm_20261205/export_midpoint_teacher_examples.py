"""Package causal boundary features and measured single-midpoint effects for handoff."""
import json
from pathlib import Path

import joblib
import numpy as np

from audit_query_value_outcomes import moved
from benchmark import ROOT, file_sha256, read_json, read_rows, write_json
from cadence_transfer import case_key, evaluate, load, normalize
from evaluate_physical_features import capture
from fit_query_value import physical_readouts, predict

PANELS = {
    "first": ("q50_new_seed_plan.json", "observation_scores"),
    "prospective": ("prospective_narrow_plan.json", "obs_followup"),
}


def panel_paths(source, plan_file, teacher, model):
    plan = {case_key(entry): entry for entry in read_json(ROOT / plan_file)["full_development"]}
    rollouts = load(source / "traces", "q25", plan)
    features = capture(source / "features", "q25", rollouts)
    counterfactuals = {}
    for filename in sorted(teacher.glob("*.jsonl.gz")):
        for row in read_rows(filename):
            key = normalize(row["case"])
            if key in counterfactuals or row["seed"] != plan[key]["policy_seed"]:
                raise ValueError(f"Invalid teacher row for {key}")
            counterfactuals[key] = row
    if not (plan.keys() == features.keys() == counterfactuals.keys()):
        raise ValueError(f"Incomplete handoff panel {source}")
    keys = sorted(plan)
    q50 = physical_readouts(rollouts, features, keys)
    learned = predict(q50, model)
    for i, key in enumerate(keys):
        row = counterfactuals[key]
        lookup = {int(t): j for j, t in enumerate(q50.steps[i]) if t >= 0}
        raw_ab = row["truth"]["events"]
        if raw_ab != rollouts[key]["truth"]["events"]:
            raise ValueError(f"A/B differ within teacher and rollout data for {key}")
        base_alarm = row["baseline_first"]
        for mid, outcome in row["single_midpoint_first"]:
            t = mid - 25
            j = lookup[t]
            deltas = []
            for offset in (-10, -5, 0, 5, 10):
                labels = moved(raw_ab, offset)
                pair = [evaluate(labels, alarm)[1:] for alarm in (base_alarm, outcome)]
                deltas.append(np.subtract(pair[1], pair[0], dtype=int))
            yield dict(case=row["case"], task=key[1], selector=int(key[2]), layout=int(key[3]),
                       boundary=t, midpoint=mid, baseline_first=-1 if base_alarm is None else base_alarm,
                       treated_first=-1 if outcome is None else outcome, event_labels=json.dumps(raw_ab),
                       delta_by_a_shift=deltas, frozen_acquisition_score=learned[i, j],
                       base_scores=q50.base[i, j], vision=q50.features["vision"][i, j],
                       proprio=q50.features["proprio"][i, j])


if __name__ == "__main__":
    model = joblib.load(ROOT / "query_value_weights.joblib")
    data = []
    for panel, (plan_file, source) in PANELS.items():
        for row in panel_paths(ROOT / source, plan_file, ROOT / "midpoint_teacher" / panel, model):
            data.append({"panel": panel, **row})
    artifact = ROOT / "midpoint_teacher_examples.npz"
    np.savez_compressed(artifact, **{key: np.asarray([r[key] for r in data]) for key in data[0]})
    write_json(ROOT / "midpoint_teacher_examples.json", {
        "scope": "Inputs are available by the original q50 boundary. Target is the observed contrast after reading exactly one midpoint.",
        "panels": {key: int(sum(r["panel"] == key for r in data)) for key in PANELS},
        "source_plans": {key: value[0] for key, value in PANELS.items()}, "queries_with_no_first_alarm": -1,
        "jitter_steps": [-10, -5, 0, 5, 10], "metric_order": ["near", "combined", "outside"],
        "base_score_order": ["V4 onset", "V3 active", "V5 onset", "V5 active"],
        "file_sha256": file_sha256(artifact),
    })
    print(f"Exported {len(data)} causal midpoint-effect examples")

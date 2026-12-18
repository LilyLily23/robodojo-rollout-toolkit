"""Learn a q50-boundary score for when the next midpoint is worth observing."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_calibration import published
from benchmark import Cohort, ROOT, file_sha256, load_development, read_json, thresholds, write_json
from cadence_transfer import case_key, load
from fit_context_thresholds import coordinates

CAPS = {"query_value_15": .15, "query_value_30": .30}


def feature_matrix(cohort):
    margins = cohort.base - thresholds()
    earlier = np.pad(margins[:, :-1], ((0, 0), (1, 0), (0, 0)), mode="edge")
    active = np.stack((margins[..., 2], margins[..., 3], margins[..., 0], margins[..., 1]), axis=-1)
    task, _ = coordinates(cohort)
    identity = np.broadcast_to(np.eye(6)[task, None], (*cohort.steps.shape, 6))
    age = np.maximum(cohort.steps, 0)[..., None] / 500.
    return np.concatenate([2 * active, 2 * (margins - earlier), age, age ** 2, identity,
                           cohort.features["vision"], cohort.features["proprio"]], axis=-1)


def opportunity_windows(cohort):
    result = np.zeros(cohort.steps.shape, dtype=bool)
    for i, row in enumerate(cohort.events):
        for e in row:
            delay = e["a"] - cohort.steps[i]
            # t+25 meets [A-50,A+10] before the next t+50 is already too late.
            result[i] |= (delay >= 15) & (delay < 40)
    return result & ~cohort.masks()["active"]


def fit_used(cohort):
    return cohort.valid & (np.cumsum(published(cohort) > 0, axis=1) == 0)


def predict(cohort, model):
    eligible = cohort.valid
    signals = np.full(cohort.steps.shape, -1., dtype=float)
    vectors = model[0].transform(feature_matrix(cohort)[eligible])
    signals[eligible] = model[1].predict_proba(np.clip(vectors, -6., 6.))[:, 1]
    return signals


def freeze():
    development, cal = (load_development(x, features=True) for x in ("fit", "calibration"))
    base = fit_used(development)
    weight = np.select((development.status == "labeled", development.status == "automatic"), (1., .75), default=.35)
    trust = development.has_a | (development.status == "labeled")
    weight = np.where(trust, weight, np.where(development.status == "automatic", .25, 0.))
    eligible = base & (weight[:, None] > 0)
    raw = feature_matrix(development)
    scale = StandardScaler().fit(raw[eligible])
    features = np.clip(scale.transform(raw[eligible]), -6., 6.)
    reweight = np.broadcast_to(weight[:, None], base.shape)[eligible]
    label = opportunity_windows(development)[eligible]
    classifier = LogisticRegression(C=.075, max_iter=200, class_weight="balanced")
    classifier.fit(features, label, sample_weight=reweight)
    bundle = (scale, classifier)
    candidate = predict(cal, bundle)
    valid = fit_used(cal)
    positive = opportunity_windows(cal) & valid
    thresholds = {}
    for name, cap in CAPS.items():
        cutoff = float(np.quantile(candidate[valid], 1. - cap, method="higher"))
        mask = valid & (candidate > cutoff)
        thresholds[name] = {"cutoff": cutoff, "calibration_boundary_cap": cap,
                            "eligible_boundaries": int(valid.sum()), "above_cutoff": int(mask.sum()),
                            "target_boundaries": int(positive.sum()), "target_above_cutoff": int((positive & mask).sum())}
    saved = ROOT / "query_value_weights.joblib"
    joblib.dump(bundle, saved, compress=3)
    write_json(ROOT / "frozen_query_value.json", {
        "scope": "Hypothetical midpoint opportunity target from historical q50 A/B, no high-frequency validation labels used.",
        "weights_sha256": file_sha256(saved), "training_target_queries": int(label.sum()), "candidates": thresholds,
    })
    print("Midpoint acquisition model and historical query budgets frozen")


def physical_readouts(trace, feature_paths, keys):
    from evaluate_physical_features import numeric_id
    clock = [[q for q in trace[k]["capture"] if q["t"] % 50 == 0] for k in keys]
    shape = (len(keys), max(map(len, clock)))
    steps = np.full(shape, -1, dtype=np.int32)
    margins = np.zeros((*shape, 4), dtype=np.float32)
    features = {name: np.zeros((*shape, feature_paths[keys[0]][name].shape[-1]), dtype=np.float32)
                for name in ("vision", "proprio")}
    for i, (key, alignment) in enumerate(zip(keys, clock, strict=True)):
        count = len(alignment)
        steps[i, :count] = [r["t"] for r in alignment]
        margins[i, :count] = [(*r["v4_boundary"][:2], *r["boundary"][:2]) for r in alignment]
        for name in features:
            features[name][i, :count] = feature_paths[key][name][::2]
    names = [numeric_id(k) for k in keys]
    return Cohort(names, steps, margins, [[] for _ in keys], np.full(len(keys), "unlabeled"),
                  np.zeros(len(keys), dtype=bool), np.full(len(keys), -1), features, names)


def export(traces, features, output, partial=False, plan_file=ROOT / "q50_new_seed_plan.json"):
    from evaluate_physical_features import capture
    plan = {case_key(r): r for r in read_json(plan_file)["full_development"]}
    rows = load(traces, "q25", plan)
    raw = capture(features, "q25", rows)
    keys = sorted(raw)
    if not keys or (len(keys) != len(plan) and not partial):
        raise ValueError("Incomplete full midpoint control for query-value replay")
    registry = read_json(ROOT / "frozen_query_value.json")
    file = ROOT / "query_value_weights.joblib"
    if file_sha256(file) != registry["weights_sha256"]:
        raise ValueError("Midpoint acquisition weights changed")
    incoming = physical_readouts(rows, raw, keys)
    score = predict(incoming, joblib.load(file))
    result = {}
    for i, key in enumerate(keys):
        result[rows[key]["case"]] = {
            name: (incoming.steps[i, incoming.valid[i] & (score[i] > rule["cutoff"])] + 25).tolist()
            for name, rule in registry["candidates"].items()
        }
    write_json(output, {"panel": "same-action q50-plan observation control",
                        "registry_sha256": file_sha256(ROOT / "frozen_query_value.json"),
                        "midpoint_schedule": result})
    print("Causal boundary-only acquisition scores exported for model replay")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    predict_cli = sub.add_parser("export")
    predict_cli.add_argument("traces", type=Path)
    predict_cli.add_argument("features", type=Path)
    predict_cli.add_argument("output", type=Path)
    predict_cli.add_argument("--partial", action="store_true")
    predict_cli.add_argument("--plan", type=Path, default=ROOT / "q50_new_seed_plan.json")
    args = cli.parse_args()
    with threadpool_limits(5):
        if args.command == "freeze":
            freeze()
        else:
            export(args.traces, args.features, args.output, args.partial, args.plan)

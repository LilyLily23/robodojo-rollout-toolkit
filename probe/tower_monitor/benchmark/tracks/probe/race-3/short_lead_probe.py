"""Compare a ten-step loss target with a frozen 25-step action probe on the same tick grid."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from local_failure_probe import (DEVELOPMENT, PARAMETERS, POLICY_HORIZON, PRIMARY, READY_TICKS, RELEASE, TRAIN_REFERENCE,
                                 HistGradientBoostingClassifier, WristPositions, cohort_match, load_cases, load_json,
                                 motion_features, read_jsonl, score_panel, sha256, write_json, write_jsonl)


TEN_STEPS = 10
EVALUATION_TICKS = np.arange(int(np.ceil(READY_TICKS)), POLICY_HORIZON)
TRAINING_TICKS = np.arange(EVALUATION_TICKS[0], POLICY_HORIZON, 3)


def action_rows(episode, ticks, fk):
    queries = np.repeat(episode.query, len(ticks))
    age = np.tile(ticks, len(episode.query))
    release = queries + age
    clock = np.column_stack((queries / 1050, age / POLICY_HORIZON, release / 1050)).astype(np.float32)
    return queries, release, np.column_stack((clock, motion_features(episode.chunk, ticks, fk)))


def train(episodes, refs, fk):
    X, y = [], []
    for ep in episodes:
        ref = refs[ep.identity]
        if ref["target"] == "unknown":
            continue
        _, release, rows = action_rows(ep, TRAINING_TICKS, fk)
        risk_start = ref["loss_step"]
        end = ep.steps if risk_start is None else risk_start
        valid = release < end
        label = np.zeros(len(release), dtype=bool) if risk_start is None else release >= risk_start - TEN_STEPS
        X.append(rows[valid])
        y.append(label[valid])
    inputs, event = np.concatenate(X), np.concatenate(y)
    model = HistGradientBoostingClassifier(**PARAMETERS)
    model.fit(inputs, event, sample_weight=np.where(event, 24, 1))
    return model, {"rows": len(event), "positive": int(event.sum())}


def emit(model, slots):
    for ep, (query, clock, data) in slots:
        i = clock < ep.steps
        if np.any(clock[i] < query[i] + READY_TICKS):
            raise ValueError("A score was available before its current chunk")
        values = model.decision_function(data[i])
        yield {"id": ep.identity, "threat_points": np.column_stack((query[i], clock[i], values)).tolist(), "loss_points": []}


def run(root, baseline):
    lock_path = baseline / "freeze.json"
    lock = load_json(lock_path)
    first = baseline / "heads.joblib"
    if sha256(first) != lock["coefficients_sha256"] or any(sha256(Path(name)) != digest for name, digest in lock["source_sha256"].items()):
        raise ValueError("Published 25-step probe has changed")
    _, previous = joblib.load(first)
    fit_episodes = load_cases(read_jsonl(DEVELOPMENT))
    references = read_jsonl(TRAIN_REFERENCE)
    cohort_match(fit_episodes, references)
    if {ep.group for ep in fit_episodes} != set(lock["fit_layouts"]):
        raise ValueError("Short-range training must use exactly the same development layouts")
    fk = WristPositions()
    model, count = train(fit_episodes, references, fk)
    weights = root / "short-lead.joblib"
    joblib.dump(model, weights, compress=3)
    write_json(root / "freeze.json", {"schema": "tower_race3_short_lead_probe/v1", "training_episodes": len(fit_episodes),
               "source_sha256": sha256(Path(__file__)), "baseline_freeze_sha256": sha256(lock_path), "weights_sha256": sha256(weights),
               "model_trained_before_opening_evaluation_inputs": True, "training_positive_horizon": TEN_STEPS,
               "selection_basis": "the independently collected 20 development video-positive windows have median length 9 steps; 10-step target chosen before scoring this alternative",
               "same_packet_floor_steps": READY_TICKS, "training_ticks": TRAINING_TICKS.tolist(),
               "evaluation_ticks": EVALUATION_TICKS.tolist(), "scores_between_queries_use_the_same_frozen_packet": True, "fit_statistics": count})
    inventory = load_json(RELEASE / "grading/inventory.json")
    inputs = {}
    for tag in ("cal", "blind"):
        name = f"inputs/{tag}.jsonl"
        path = RELEASE / name
        if sha256(path) != inventory["files"][name]:
            raise ValueError("Frozen inputs have changed")
        inputs.update(read_jsonl(path))
    episodes = load_cases(inputs)
    if len(episodes) != 270 or {ep.group for ep in episodes} & set(lock["fit_layouts"]):
        raise ValueError("Layout-sealed evaluation was changed")
    rows = [(ep, action_rows(ep, EVALUATION_TICKS, fk)) for ep in episodes]
    used = []
    for name, head in (("action-25-per-tick", previous[PRIMARY]), ("action-10-per-tick", model)):
        path = root / f"{name}.jsonl"
        write_jsonl(path, emit(head, rows))
        used.append(("deployable_replay", name, path))
    ms = []
    for ep in fit_episodes[:50]:
        index = len(ep.query)//2
        start = perf_counter_ns()
        one = motion_features(ep.chunk[index:index+1], EVALUATION_TICKS, fk)
        model.decision_function(np.column_stack((np.zeros((len(one), 3)), one)))
        ms.append((perf_counter_ns()-start)/1e6)
    used.append(("deployable_replay", "action-25-every5", baseline / f"{PRIMARY}.jsonl"))
    results = score_panel(RELEASE, "all", used, root / "scored")
    write_json(root / "summary.json", {"single_packet_readout_p95_ms": float(np.percentile(ms, 95)),
               "held": {name: result["summaries"]["blind"] for name, result in results.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    a = parser.parse_args()
    a.out.mkdir()
    with threadpool_limits(limits=3):
        run(a.out, a.baseline)


if __name__ == "__main__":
    main()

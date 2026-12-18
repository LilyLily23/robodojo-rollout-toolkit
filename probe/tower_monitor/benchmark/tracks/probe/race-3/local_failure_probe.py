"""Forecast support loss from already returned policy plans, with fixed clock controls."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter_ns

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from arx_kinematics import JOINT_CONFIG, ROOT_CONFIG, URDF, WristPositions


HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parents[2]
RACE = BENCHMARK / "race3"
sys.path.insert(0, str(RACE))
from prepare import checked, load_json, read_jsonl, read_receipt, sha256, write_json, write_jsonl
from grade import RELEASE, score_panel
from recovery import RISK_LOOKAHEAD_STEPS


DEVELOPMENT = BENCHMARK / "development/race-2/development/archive-train-inputs.jsonl"
TRAIN_LAYOUTS = BENCHMARK / "development/race-2/layout_splits.json"
TRAIN_REFERENCE = RACE / "evidence/archive-train-restoration.jsonl"
OLD = RELEASE / "grading/baseline-v2/probe.jsonl"
SEED = 20261126
POLICY_HORIZON = 50
RPC_P95_MS, SENSOR_MS, PROBE_BUDGET_MS = 183.2, 80.0, 10.0
READY_TICKS = (RPC_P95_MS + SENSOR_MS + PROBE_BUDGET_MS) / 40
OFFSETS = np.arange(int(np.ceil(READY_TICKS)), POLICY_HORIZON, 5)
PCA_COMPONENTS = 24
MODELS = {
    "clock-slots": ("clock", False),
    "hidden-q50-local": ("hidden", True),
    "action-q50-local": ("action", True),
    "hidden-slots-local": ("hidden", False),
    "action-slots-local": ("action", False),
    "joint-slots-local": ("joint", False),
}
PRIMARY = "action-slots-local"
PARAMETERS = dict(max_iter=90, max_leaf_nodes=19, min_samples_leaf=35, learning_rate=.085,
                  l2_regularization=1.0, early_stopping=False, random_state=SEED)


@dataclass
class Episode:
    identity: str
    steps: int
    group: str
    query: np.ndarray
    hidden: np.ndarray
    chunk: np.ndarray
    digest: str


def capture(row):
    folder = Path(row["episode_dir"])
    receipt = read_receipt(folder, (row["round"], row["selector"], row["layout"]), row["capture_split"])
    steps = receipt["steps"]
    if row.get("steps", steps) != steps:
        raise ValueError(f"Recorded episode length differs for {row['id']}")
    with (np.load(checked(folder, receipt, "record/chunks.npz"), allow_pickle=False) as actions,
          np.load(checked(folder, receipt, "record/whitebox.npz"), allow_pickle=False) as whitebox):
        q = actions["query_step"]
        same_reply = all(np.array_equal(actions[key], whitebox[key]) for key in ("query_step", "query_index", "rpc_request_id", "pair_sha256"))
        chunks, hidden = actions["chunks"], whitebox["hidden"]
        if (not same_reply or not np.array_equal(q, np.arange(0, steps, POLICY_HORIZON)) or hidden.shape != (len(q), 1024)
                or chunks.shape != (len(q), POLICY_HORIZON, 14) or not np.isfinite(hidden).all() or not np.isfinite(chunks).all()):
            raise ValueError(f"A clock or same-RPC proof differs for {row['id']}")
    return Episode(row["id"], steps, f"{row['selector']}/{row['layout']}", q, hidden, chunks, sha256(folder / "acceptance.json"))


def load_cases(rows):
    with ThreadPoolExecutor(max_workers=3) as workers:
        return list(workers.map(capture, rows.values()))


def coordinates(episode, sparse):
    slots = np.array([0]) if sparse else OFFSETS
    query = np.repeat(episode.query, len(slots))
    age = np.tile(slots, len(episode.query))
    ready = query + np.maximum(age, READY_TICKS)
    clock = np.column_stack((query / 1050, age / POLICY_HORIZON, ready / 1050)).astype(np.float32)
    return query, ready, clock


def motion_features(chunks, age, fk):
    """All offsets index the current 50 commands and never read the next chunk."""
    look5 = np.minimum(age + 5, POLICY_HORIZON - 1)
    look14 = np.minimum(age + 14, POLICY_HORIZON - 1)
    past5 = np.maximum(age - 5, 0)
    a = chunks[:, age]
    future5, future14, past = chunks[:, look5], chunks[:, look14], chunks[:, past5]
    xyz = fk(chunks)
    hand = xyz[:, age]
    near = xyz[:, look5] - hand
    beyond = xyz[:, look14] - hand
    prior = hand - xyz[:, past5]
    separations = hand[:, :, 0] - hand[:, :, 1]
    opening = chunks[:, :, 12:]
    joint_change = np.diff(chunks[:, :, :12], axis=1).reshape(len(chunks), POLICY_HORIZON - 1, 2, 6)
    chunk_magnitude = np.linalg.norm(chunks.reshape(len(chunks), -1), axis=1)
    chunk_rates = np.sqrt(np.mean(joint_change**2, axis=(1, 3)))
    step_features = np.concatenate((a, future5 - a, future14 - a, a - past, hand.reshape(len(chunks), len(age), 6),
                                    near.reshape(len(chunks), len(age), 6), beyond.reshape(len(chunks), len(age), 6),
                                    prior.reshape(len(chunks), len(age), 6), separations,
                                    np.linalg.norm(near, axis=3) + np.linalg.norm(prior, axis=3)), axis=2)
    summary = np.column_stack((chunk_magnitude, chunk_rates, opening[:, -1] - opening[:, 0], np.ptp(opening, axis=1)))
    whole = np.repeat(summary[:, None, :], len(age), axis=1)
    return np.concatenate((step_features, whole), axis=2).reshape(len(chunks)*len(age), -1).astype(np.float32)


def cached_rows(episodes, fk, pca):
    for ep in episodes:
        converted = pca.transform(ep.hidden)
        drift = np.vstack((np.zeros_like(converted[:1]), np.diff(converted, axis=0)))
        whitebox = np.column_stack((converted, drift, np.linalg.norm(ep.hidden, axis=1)))
        cached = {}
        for sparse, slots in ((True, np.array([0])), (False, OFFSETS)):
            qs, at, clock = coordinates(ep, sparse)
            action = motion_features(ep.chunk, slots, fk)
            states = np.repeat(whitebox, len(slots), axis=0)
            cached[sparse] = (qs, at, clock, action, states)
        yield ep.identity, cached


def model_inputs(row, kind):
    _, _, clock, action, hidden = row
    parts = {"clock": (clock,), "action": (clock, action), "hidden": (clock, hidden), "joint": (clock, action, hidden)}[kind]
    return np.concatenate(parts, axis=1)


def fit_head(episodes, input_cache, references, name):
    kind, sparse = MODELS[name]
    inputs, targets = [], []
    for ep in episodes:
        ref = references[ep.identity]
        if ref["target"] == "unknown":
            continue
        row = input_cache[ep.identity][sparse]
        _, available, *_ = row
        end = ref["loss_step"]
        keep = (available < end) if end is not None else (available < ep.steps)
        known = np.zeros(len(available), dtype=bool) if end is None else available >= max(0, end - RISK_LOOKAHEAD_STEPS)
        inputs.append(model_inputs(row, kind)[keep])
        targets.append(known[keep])
    y = np.concatenate(targets)
    X = np.concatenate(inputs)
    if not 0 < y.sum() < len(y):
        raise ValueError(f"Training targets have no support for {name}")
    event_weight = min(24, (len(y) - y.sum()) / y.sum())
    heads = HistGradientBoostingClassifier(**PARAMETERS)
    heads.fit(X, y, sample_weight=np.where(y, event_weight, 1))
    return heads, {"rows": len(y), "positive_rows": int(y.sum()), "feature_width": X.shape[1], "positive_weight": float(event_weight)}


def predictions(model, episodes, cache, name):
    kind, sparse = MODELS[name]
    for ep in episodes:
        row = cache[ep.identity][sparse]
        qs, availability, *_ = row
        live = availability < ep.steps
        scores = model.decision_function(model_inputs(row, kind))
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite risk score for {ep.identity}")
        yield {"id": ep.identity, "threat_points": np.column_stack((qs[live], availability[live], scores[live])).tolist(), "loss_points": []}


def measure(head, episodes, fk):
    estimates = []
    for item in episodes[:50]:
        x = item.chunk[len(item.query)//2:len(item.query)//2 + 1]
        start = perf_counter_ns()
        action = motion_features(x, OFFSETS, fk)
        q = item.query[len(item.query)//2]
        clock = np.column_stack((np.full(len(OFFSETS), q/1050), OFFSETS/POLICY_HORIZON, (q+OFFSETS)/1050))
        head.decision_function(np.column_stack((clock, action)))
        estimates.append((perf_counter_ns() - start)/1e6)
    return {f"p{k}": float(np.percentile(estimates, k)) for k in (50, 95, 100)}


def cohort_match(episodes, references):
    if (set(references) != {row.identity for row in episodes}
            or any(row.steps != references[row.identity]["steps"] for row in episodes)):
        raise ValueError("Development references and same-RPC inputs must match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase", choices=("fit", "score"), required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.phase == "fit":
        out.mkdir(exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError(f"Keep sealed files intact by choosing a new fit directory: {out}")
        fit(out)
    else:
        score_held(out)


def fit(out):
    development = load_cases(read_jsonl(DEVELOPMENT))
    references = read_jsonl(TRAIN_REFERENCE)
    cohort_match(development, references)
    partitions = load_json(TRAIN_LAYOUTS)["selectors"]
    approved = {f"{selector}/{layout}" for selector, groups in partitions.items() for layout in groups["train"]}
    if len(development) != 660 or {ep.group for ep in development} != approved or any(row["split"] != "train" for row in references.values()):
        raise ValueError("Model tuning must use the approved train layouts and 660 trajectories")
    fk = WristPositions()
    aggregates = []
    for index, (learn, test) in enumerate(GroupKFold(3).split(development, groups=[row.group for row in development])):
        fit_set, test_set = [[development[i] for i in indices] for indices in (learn, test)]
        reducer = PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=SEED).fit(np.concatenate([ep.hidden for ep in fit_set]))
        cache = dict(cached_rows(fit_set + test_set, fk, reducer))
        primary, stats = fit_head(fit_set, cache, references, PRIMARY)
        values = list(predictions(primary, test_set, cache, PRIMARY))
        path = out / f"development-fold-{index + 1}.jsonl"
        write_jsonl(path, values)
        aggregates.append({"id": index + 1, "fit_layouts": sorted({ep.group for ep in fit_set}), "test_layouts": sorted({ep.group for ep in test_set}),
                           "prediction_sha256": sha256(path), "fit_statistics": stats})
        print(f"Development fold {index + 1} sealed, {len(test_set)} layout-disjoint trajectories", flush=True)
    reducer = PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=SEED).fit(np.concatenate([ep.hidden for ep in development]))
    cache = dict(cached_rows(development, fk, reducer))
    models, report = {}, {}
    for name in MODELS:
        models[name], report[name] = fit_head(development, cache, references, name)
        print(f"Fitted {name}: {report[name]['positive_rows']} local positive slots", flush=True)
    elapsed = measure(models[PRIMARY], development, fk)
    artifact = out / "heads.joblib"
    joblib.dump((reducer, models), artifact, compress=3)
    write_json(out / "freeze.json", {"schema": "tower_race3_local_failure_probe/v1", "coefficients_sha256": sha256(artifact),
               "fit_layouts": sorted({ep.group for ep in development}), "fit_capture_sha256": {ep.identity: ep.digest for ep in development},
               "source_sha256": {str(path): sha256(path) for path in (Path(__file__), Path(__file__).with_name("arx_kinematics.py"), DEVELOPMENT, TRAIN_LAYOUTS, TRAIN_REFERENCE, URDF, JOINT_CONFIG, ROOT_CONFIG)},
               "training_definition": f"impending unrecovered support loss in the next {RISK_LOOKAHEAD_STEPS} control steps, with event traces stopped at first such loss",
               "measurements": "already returned 50 absolute joint and grip actions; plans are never compared as if overlapping at q50",
               "clock": {"policy_stride": POLICY_HORIZON, "projected_RPC_p95_ms": RPC_P95_MS, "projected_sensor_ms": SENSOR_MS,
                         "head_budget_ms": PROBE_BUDGET_MS, "nominal_Hz": 25, "request_to_plan_readout_ticks": READY_TICKS,
                         "within_plan_ticks": OFFSETS.tolist(), "score_advance_is_not_a_new_measurement": True},
               "model_names": list(MODELS), "primary": PRIMARY, "parameter_spec": PARAMETERS, "development_folds": aggregates,
               "training_counts": report, "measured_cpu_head_ms": elapsed, "latency_budget_met": elapsed["p95"] < PROBE_BUDGET_MS})
    print(f"Frozen all models before scored cohort access. Single-plan CPU readout p95 {elapsed['p95']:.2f} ms.", flush=True)


def score_held(out):
    lock = load_json(out / "freeze.json")
    if (lock["schema"] != "tower_race3_local_failure_probe/v1" or lock["coefficients_sha256"] != sha256(out / "heads.joblib")
            or any(sha256(Path(file)) != expected for file, expected in lock["source_sha256"].items())):
        raise ValueError("The frozen local probe or its source changed")
    reducer, models = joblib.load(out / "heads.joblib")
    paths = [RELEASE / f"inputs/{name}.jsonl" for name in ("cal", "blind")]
    inventory = load_json(RELEASE / "grading/inventory.json")
    for path in paths:
        if sha256(path) != inventory["files"][str(path.relative_to(RELEASE))]:
            raise ValueError("The neutral scoring cohort changed")
    cal, blind = (read_jsonl(path) for path in paths)
    if (len(cal) != 125 or len(blind) != 145 or cal.keys() & blind.keys()):
        raise ValueError("Unexpected reserved layouts")
    episodes = load_cases(cal | blind)
    if {ep.group for ep in episodes} & set(lock["fit_layouts"]):
        raise ValueError("Model development overlaps calibration or held layout groups")
    cache = dict(cached_rows(episodes, WristPositions(), reducer))
    submissions = []
    for name, model in models.items():
        path = out / f"{name}.jsonl"
        write_jsonl(path, predictions(model, episodes, cache, name))
        submissions.append(("deployable_replay", name, path))
    previous = read_jsonl(OLD)
    old_path = out / "previous-probe-threat-only.jsonl"
    write_jsonl(old_path, ({"id": ep.identity, "threat_points": previous[ep.identity]["threat_points"], "loss_points": []} for ep in episodes))
    submissions.append(("deployable_replay", "previous-probe-threat-only", old_path))
    graded = score_panel(RELEASE, "all", submissions, out / "scored")
    digest = sha256(out / "freeze.json")
    write_json(out / "summary.json", {"freeze_sha256": digest, "prediction_panel": "reused sealed layout panel, evaluation only",
               "record_sha256": {ep.identity: ep.digest for ep in episodes},
               "held": {name: report["summaries"]["blind"] for name, report in graded.items()},
               "calibration": {name: report["calibration"] for name, report in graded.items()},
               "previous_threat_predictions_sha256": sha256(OLD)})


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()

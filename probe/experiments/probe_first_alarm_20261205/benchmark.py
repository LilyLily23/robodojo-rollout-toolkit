"""Load established q50 cohorts and evaluate one first alarm per episode."""
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "probe_first_alarm_20261204"
NIGHT = ROOT.parent / "adaptive_detection_20261203_night"
PROBES = ROOT.parents[1] / "r3r4_probe"
V2_CACHE = Path("/tmp/sim-r3r4-v2-cache/manifest.json")
OLD_INPUTS = PRIOR / "challengers/inputs"
METRIC_NAMES = ("near", "combined", "outside")
OUTSIDE_BUDGET = .15


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    staging = path.with_name(f".{path.name}.tmp")
    staging.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    staging.replace(path)


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_rows(path):
    with gzip.open(path, "rt") as source:
        return list(map(json.loads, source))


def archived_id(case):
    round_name, _, task, selector, layout = case.split("/")
    return f"{round_name}_{task}_s{selector.removeprefix('selector')}_l{layout.removeprefix('layout')}"


def thresholds():
    v3 = read_json(PROBES / "v3/release/interval-checkpoint.json")
    v4 = read_json(PROBES / "v4/release/frozen-onset.json")
    v5 = read_json(PROBES / "v5/release/frozen-probe.json")
    return np.array([v4["threshold"], v3["threshold"], v5["forecast_threshold"], v5["interval_threshold"]])


@dataclass
class Cohort:
    ids: list[str]
    steps: np.ndarray
    base: np.ndarray
    events: list[list[dict]]
    status: np.ndarray
    success: np.ndarray
    fold: np.ndarray
    features: dict
    names: list[str]

    @property
    def valid(self):
        return self.steps >= 0

    @property
    def has_a(self):
        return np.array([bool(events) for events in self.events])

    def masks(self):
        near, early, active, combined = [np.zeros_like(self.valid) for _ in range(4)]
        for i, events in enumerate(self.events):
            for e in events:
                t = self.steps[i]
                a, b = e["a"], e.get("b")
                first = a - 50 <= t
                until = True if b is None else t < b
                near[i] |= first & (t <= a + 10)
                early[i] |= first & (t < a)
                active[i] |= (a <= t) & until
                combined[i] |= first & until
        return {
            "near": near & self.valid, "early": early & self.valid,
            "active": active & self.valid, "combined": combined & self.valid,
            "outside": ~combined & self.valid, "valid": self.valid,
        }


def load_development(split, features=False):
    if split not in ("fit", "calibration"):
        raise ValueError(f"Unknown development split {split}")
    expected = 1482 if split == "fit" else 150
    score_file = PRIOR / ("fit-oof-scores.jsonl.gz" if split == "fit" else "development-scores.jsonl.gz")
    rows = {row["id"]: row for row in read_rows(score_file)}
    labels = {row["id"]: row for row in read_json(V2_CACHE)["episodes"]}
    ids = sorted(rows)
    if len(ids) != expected:
        raise ValueError(f"Invalid {split} size")
    with np.load(OLD_INPUTS / f"{split}.npz", allow_pickle=False) as source:
        if ids != source["ids"].tolist():
            raise ValueError(f"Mismatched {split} feature inventory")
        steps = source["steps"]
        inputs = {key: source[key] for key in ("vision", "ae", "proprio")} if features else {}
    base = np.zeros((*steps.shape, 4), dtype=np.float32)
    for i, case in enumerate(ids):
        row = rows[case]
        n = len(row["clocks"])
        if row["clocks"] != steps[i, :n].tolist() or labels[case]["events"] != row["events"]:
            raise ValueError(f"Mismatched query or label cache for {case}")
        base[i, :n] = np.concatenate([np.asarray(row["scores"][k]).T for k in ("v4", "v5")], axis=-1)
    return Cohort(ids, steps, base, [labels[case]["events"] for case in ids],
                  np.asarray([labels[case]["status"] for case in ids]),
                  np.asarray([labels[case]["success"] for case in ids]),
                  np.asarray([rows[case]["fold"] for case in ids]), inputs, ids)


def load_evaluation(features=False):
    with np.load(OLD_INPUTS / "evaluation.npz", allow_pickle=False) as source:
        ids, steps = source["ids"].tolist(), source["steps"]
        inputs = {key: source[key] for key in ("vision", "ae", "proprio")} if features else {}
    with gzip.open(NIGHT / "results/clocks.json.gz", "rt") as source:
        clocks = {archived_id(row["id"]): row for row in json.load(source) if row["arm"] == "q50"}
    with (NIGHT / "annotation/merged/rollouts.jsonl").open() as source:
        labels = {archived_id(row["id"]): row for row in map(json.loads, source) if row["arm"] == "q50"}
    replays = {archived_id(row["id"]): row["queries"] for path in (PRIOR / "reset_replay").glob("*.jsonl.gz")
               for row in read_rows(path)}
    if not len(ids) == 408 or set(ids) != labels.keys() or labels.keys() != clocks.keys() or clocks.keys() != replays.keys():
        raise ValueError("Evaluation inventory must match the fixed-q50 reference")
    base = np.zeros((*steps.shape, 4), dtype=np.float32)
    original = np.zeros((*steps.shape, 2), dtype=bool)
    for i, case in enumerate(ids):
        trace = clocks[case]["rows"]
        n = len(trace)
        if [q[0] for q in trace] != steps[i, :n].tolist() or [q[0] for q in trace] != [r["step"] for r in replays[case]]:
            raise ValueError(f"Mismatched replay clocks for {case}")
        for j, (clock, replay) in enumerate(zip(trace, replays[case], strict=True)):
            base[i, j] = (*clock[4:6], replay["V5"]["score"], replay["V5"]["interval"])
            original[i, j] = (replay["V3+V4"], replay["V5"]["alarm"])
    cohort = Cohort(ids, steps, base, [labels[case]["automated_control_record"]["events"] for case in ids],
                    np.full(len(ids), "state_rule"), np.asarray([clocks[case]["verdict"] == "pass" for case in ids]),
                    np.full(len(ids), -1), inputs, [clocks[case]["id"] for case in ids])
    return cohort, original


def first_flags(flags, valid):
    flags = flags & valid
    return flags & (np.cumsum(flags, axis=-1) == 1)


def first_counts(first, masks):
    if first.shape != masks["valid"].shape:
        raise ValueError("Unexpected first-alarm dimensions")
    counts = {key: int(np.count_nonzero(first & masks[key])) for key in (*METRIC_NAMES, "early", "active")}
    if counts["combined"] + counts["outside"] != int(first.sum()):
        raise ValueError("Combined hits and window-outside alarms must partition all alarms")
    return counts


def counts_by_episode(first, masks, has_a):
    return np.column_stack((has_a, *(np.any(first & masks[key], axis=1) for key in METRIC_NAMES))).astype(int)


def evaluate(first, cohort, masks=None):
    masks = cohort.masks() if masks is None else masks
    counts = first_counts(first, masks)
    return {"episodes": len(cohort.ids), "episodes_with_a": int(cohort.has_a.sum()), **counts}


def threshold_curve(scores, masks):
    """Enumerate exact first-alarm counts at every possible scalar cutoff."""
    valid = masks["valid"]
    if scores.shape != valid.shape or not np.isfinite(scores[valid]).all():
        raise ValueError("Invalid score array")
    active = np.where(valid, scores, -np.inf)
    maxima = np.maximum.accumulate(active, axis=1)
    frontier = valid & (active > np.pad(maxima[:, :-1], ((0, 0), (1, 0)), constant_values=-np.inf))
    row, col = np.nonzero(frontier)
    values = active[row, col]
    events = np.stack([masks[name][row, col] for name in METRIC_NAMES], axis=1).astype(int)
    same_prev = np.concatenate(([False], row[1:] == row[:-1]))
    before = events[~same_prev].sum(axis=0)
    delta = -events.copy()
    delta[:-1] += events[1:] * same_prev[1:, None]
    order = np.argsort(values, kind="stable")
    sorted_values = values[order].astype(np.float64)
    last = np.r_[sorted_values[1:] != sorted_values[:-1], True]
    cuts = np.r_[np.nextafter(sorted_values[0], -np.inf, dtype=np.float64), sorted_values[last]]
    sums = np.vstack((before, before + np.cumsum(delta[order], axis=0)[last]))
    return cuts, sums


def unit_check():
    rng = np.random.default_rng(57)
    scores = rng.integers(-3, 4, size=(20, 12)).astype(np.float32)
    valid = np.arange(12)[None, :] < rng.integers(1, 13, size=(20, 1))
    masks = {key: (rng.random((20, 12)) > .5) & valid for key in METRIC_NAMES}
    masks["valid"] = valid
    cuts, sums = threshold_curve(scores, masks)
    for cutoff, expected in zip(cuts, sums, strict=True):
        first = first_flags(scores.astype(np.float64) > np.float64(cutoff), valid)
        actual = np.array([(first & masks[key]).sum() for key in METRIC_NAMES])
        np.testing.assert_array_equal(expected, actual)


if __name__ == "__main__":
    unit_check()
    print("Exact first-alarm threshold sweep verified against direct enumeration")

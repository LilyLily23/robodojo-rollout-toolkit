"""Run the frozen onset and interval probes causally on q50 policy sidecars."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic_ns

import numpy as np
import torch

from onset_train import HEADS, TASKS, Trial, clock_features, stable_prob
from onset_select import FORMULAS
from active_model import ActiveNet, Config
from features import history_signal, phase_signal, plan_signal
from prepare import write_json
from stream_active import Detector as IntervalDetector, snapshot, transform
from telemetry import measured


class OnsetView:
    def __init__(self, path, digest, task, formula):
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checkpoint checksum differs: {path}")
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(bundle["heads"]) != HEADS:
            raise ValueError(f"Unsupported onset heads: {path}")
        trial = Trial(**bundle["trial"])
        if trial.architecture not in {"mlp", "gru", "lstm", "tcn"}:
            raise ValueError(f"Unsupported streaming architecture: {trial.architecture}")
        config = Config(trial.bank, arch=trial.architecture, width=trial.width, drop=trial.drop)
        self.task = torch.tensor([TASKS.index(task)])
        self.head_weights = np.asarray(FORMULAS[formula], dtype=np.float32)
        self.specs = [
            {key: value.numpy() if torch.is_tensor(value) else value for key, value in spec.items()}
            for spec in bundle["features"]
        ]
        self.keys = {spec["key"] for spec in self.specs}
        self.models = []
        self.memory = [None] * len(bundle["models"])
        for state in bundle["models"]:
            model = ActiveNet(config, state["encoder.1.weight"].shape[1])
            model.load_state_dict(state)
            self.models.append(model.eval())

    @torch.inference_mode()
    def score(self, packet, phase):
        vector = torch.from_numpy(transform(packet, self.specs))[None, None]
        scores = []
        for i, model in enumerate(self.models):
            logits, self.memory[i] = model.step(vector, phase, self.task, self.memory[i])
            scores.append(logits[0, 0].numpy())
        return stable_prob(np.mean(scores, axis=0)) @ self.head_weights


class Detector:
    """Keep one detector per rollout and score before executing the current plan."""

    def __init__(self, onset_root, interval_root, task):
        policy = json.loads((onset_root / "frozen-onset.json").read_text())
        self.interval = IntervalDetector(interval_root, task)
        self.views = []
        self.keys = set()
        for name, formula, weight in policy["recipe"]:
            view = OnsetView(onset_root / f"{name}.pt", policy["hashes"][name], task, formula)
            self.views.append((view, np.float32(weight)))
            self.keys.update(view.keys)
        self.hidden_keys = self.keys - {"plan", "history", "clock_features", "telemetry"}
        self.needs_telemetry = "telemetry" in self.keys
        self.threshold = policy["threshold"]
        self.task_shift = np.float32(policy["phase_adjustment"].get(task, 0.0))
        self.step = None
        self.plan = None
        self.trail = np.zeros((50, 14), dtype=np.float32)

    def score(self, path, step, telemetry=None):
        started = monotonic_ns()
        first = self.step is None
        gap = 0 if first else step - self.step
        if (first and step != 0) or (not first and not 0 < gap <= 50):
            raise ValueError(f"Invalid query step {step} after {self.step}")
        with np.load(path, allow_pickle=False) as packet:
            values = snapshot(packet, self.hidden_keys)
            plan = packet["predicted_actions"].astype(np.float32)
        if plan.shape != (50, 14) or not np.isfinite(plan).all():
            raise ValueError(f"Invalid action plan in {path}")
        if "plan" in self.keys:
            values["plan"] = plan_signal(plan, step)
        trail = np.concatenate((self.trail[gap:], self.plan[:gap])) if gap else self.trail
        if "history" in self.keys:
            values["history"] = history_signal(trail, step)
        if "clock_features" in self.keys:
            values["clock_features"] = clock_features(step)
        if self.needs_telemetry:
            if telemetry is None or telemetry.shape != (116,) or not np.isfinite(telemetry).all():
                raise ValueError("Expected a finite causal telemetry vector of length 116")
            values["telemetry"] = telemetry
        phase = torch.from_numpy(phase_signal(step))[None, None]
        score = np.float32(0.)
        for view, weight in self.views:
            score += weight * view.score(values, phase)
        score -= self.task_shift
        if not np.isfinite(score):
            raise ValueError(f"Nonfinite onset score at step {step}")
        interval = self.interval.score(path, step)
        self.step, self.plan, self.trail = step, plan, trail
        alarm = bool(score > self.threshold)
        return {"onset_score": float(score), "onset_alarm": alarm,
                "interval_score": interval["interval_score"], "interval_alarm": interval["interval_alarm"],
                "alarm": alarm or interval["interval_alarm"], "score_ns": monotonic_ns() - started}


def verify(release, interval, raw, limit):
    torch.set_num_threads(1)
    with gzip.open(release / "validation-onset-scores.jsonl.gz", "rt") as source:
        rows = [json.loads(line) for line in source]
    errors = []
    durations = []
    matches = {"onset_alarm": 0, "interval_alarm": 0, "alarm": 0}
    rows = rows[:limit]
    for row in rows:
        round_id = row["id"].split("_", 1)[0]
        folder = raw / round_id / row["task"] / f"selector{row['selector']}" / f"layout{row['layout']}"
        detector = Detector(release, interval, row["task"])
        if detector.needs_telemetry:
            with np.load(folder / "traj.npz", allow_pickle=False) as source:
                telemetry = dict(source)
        for i, step in enumerate(row["clock"]):
            path = folder / "probe" / "hidden" / f"query-{i:06d}" / "arrays.npz"
            result = detector.score(path, step, measured(telemetry, step) if detector.needs_telemetry else None)
            errors.append(abs(result["onset_score"] - row["onset_score"][i]))
            matches["onset_alarm"] += result["onset_alarm"] == row["onset_alarm"][i]
            matches["interval_alarm"] += result["interval_alarm"] == row["v3_alarm"][i]
            matches["alarm"] += result["alarm"] == row["alarms"][i]
            if i:
                durations.append(result["score_ns"] / 1e6)
    max_error = max(errors)
    if max_error > 5e-5 or any(n != len(errors) for n in matches.values()):
        raise ValueError(f"Streaming replay drift: max score error {max_error}, {matches} of {len(errors)}")
    result = {"episodes": len(rows), "queries": len(errors), "max_onset_score_error": max_error,
              "identical_alarm_decisions": matches,
              "cpu_scoring_ms": dict(zip(("p50", "p95"), np.quantile(durations, [.50, .95]).tolist(), strict=True))}
    write_json(release / "onset-stream-check.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "interval", "raw"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    verify(args.release, args.interval, args.raw, args.limit)

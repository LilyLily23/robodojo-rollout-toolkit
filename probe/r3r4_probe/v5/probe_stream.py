"""Run a frozen VLA probe and verify its causal stream against batch evaluation."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import monotonic_ns

import numpy as np
import torch

from probe_train import HEADS, TASKS, ActiveNet, Config, Trial, clock_features, make_model, open_data, stable_prob, Windows, write_json
from probe_select import FORMULAS, conditional, counts, interval_support_score, offsets_for, old_interval, shifted, summary
from reference_probe import query_features, l2_norm, representation, infer as reference_infer
from stack_probe import input_matrix as stack_matrix, logits as stack_logits, row_features
from features import history_signal, phase_signal, plan_signal
from stream_active import Detector as IntervalDetector, snapshot, transform
from token_views import read_tokens, VIEWS
from onset_select import bootstrap, read


TIE_MARGIN = np.float32(1e-6)


def crosses(score, threshold):
    # A score on the calibrated cutoff stays quiet when BLAS batching changes
    # the last few float32 bits between calibration and streaming.
    return score > np.float32(threshold) + TIE_MARGIN


def as_numpy(value):
    return value.numpy() if torch.is_tensor(value) else value


class View:
    def __init__(self, raw, name, weights):
        self.family = "reference" if name.startswith("memory_") else "stack" if name.startswith("stack_") else "neural"
        pack = torch.load(BytesIO(raw), map_location="cpu", weights_only=self.family == "neural")
        if tuple(pack["heads"]) != HEADS:
            raise ValueError(f"Incorrect probe heads: {name}")
        self.weights = np.asarray(weights, dtype=np.float32)
        self.children = []
        self.references = None
        if self.family == "stack":
            self.children = [View(data, tag, self.weights) for data, tag in zip(pack["children"], pack["names"], strict=True)]
            self.keys = set().union(*(x.keys for x in self.children))
            self.models = pack["models"]
            return
        self.specs = [{k: as_numpy(v) for k, v in row.items()} for row in pack["features"]]
        self.keys = {x["key"] for x in self.specs}
        self.models = []
        if self.family == "reference":
            self.references = pack["reference"]
            self.models = pack["models"]
            return
        cfg = pack["trial"]
        for state in pack["models"]:
            dim = pack.get("input_dim", state["encoder.1.weight"].shape[1])
            if "transition" in cfg:
                model = ActiveNet(Config(cfg["bank"], arch=cfg["architecture"], width=cfg["width"], drop=cfg["drop"]), dim)
            else:
                model = make_model(Trial(**cfg), dim)
            model.load_state_dict(state)
            self.models.append(model.eval())

    def step_logits(self, values, phase, task, clock, memory):
        if self.family == "stack":
            prior = [None] * len(self.children) if memory is None else memory[0]
            steps = [child.step_logits(values, phase, task, clock, hidden) for child, hidden in zip(self.children, prior, strict=True)]
            p = stable_prob(np.stack([logits for logits, _ in steps]))
            if memory is None:
                last, running, maximum, count = p, np.zeros_like(p), p, 0
            else:
                _, last, running, maximum, count = memory
            running = running + p
            maximum = np.maximum(maximum, p)
            count += 1
            raw = row_features(p, last, running / count, maximum, count, clock, int(task[0]))
            logits = np.asarray([model.decision_function(raw[None])[0] for model in self.models], dtype=np.float32)
            return logits, ([hidden for _, hidden in steps], p, running, maximum, count)
        feature = transform(values, self.specs)
        if self.references is not None:
            first, previous = (feature, feature) if memory is None else memory
            hidden = np.r_[.79 * l2_norm(feature), .48 * l2_norm(feature - previous), .38 * l2_norm(feature - first)]
            source = query_features(hidden[None], np.asarray([clock], dtype=np.float32), task.numpy(),
                                    self.references, np.asarray([-1], dtype=np.int32))
            logits = np.asarray([model.decision_function(source)[0] for model in self.models], dtype=np.float32)
            state = first, feature
        else:
            vector = torch.from_numpy(feature)[None, None]
            if memory is None:
                memory = [None] * len(self.models)
            pairs = [model.step(vector, phase, task, last) for model, last in zip(self.models, memory, strict=True)]
            logits = np.mean([x[0][0, 0].numpy() for x in pairs], axis=0)
            state = [x[1] for x in pairs]
        return logits, state

    @torch.inference_mode()
    def step(self, values, phase, task, clock, memory):
        logits, state = self.step_logits(values, phase, task, clock, memory)
        return stable_prob(logits) @ self.weights, state

    def batch_logits(self, data, ids):
        if self.family == "stack":
            source = stack_matrix([child.batch_logits(data, ids) for child in self.children], data, ids)
            return stack_logits(self.models, source)
        packed = []
        for col in self.specs:
            value = data.raw(col["key"])[:data.n_queries]
            if col["part"] is not None:
                value = value[:, col["part"]]
            norm = np.clip((value.astype(np.float32) - col["center"]) / col["scale"], -7, 7)
            if col["basis"] is not None:
                norm = np.clip((norm @ col["basis"]) / col["axis"], -7, 7)
            packed.append(norm)
        raw = data.pad(np.concatenate(packed, axis=-1))[ids]
        if self.references is not None:
            vector = representation(raw)
            n, t = raw.shape[:2]
            q = np.zeros((n, t), dtype=np.float32)
            for idx, i in enumerate(ids):
                clock = data.rows[i]["clocks"]
                q[idx, :len(clock)] = clock
            mask = np.arange(t)[None, :] < data.lengths[ids, None]
            task = np.broadcast_to(data.task[ids, None].numpy(), (n, t))[mask]
            result = query_features(vector[mask], q[mask], task, self.references, np.full(int(mask.sum()), -1, dtype=np.int32))
            pack = np.zeros((*mask.shape, result.shape[1]), dtype=np.float32)
            pack[mask] = result
            logits = reference_infer(self.models, pack)
        else:
            inputs = torch.from_numpy(raw)
            phase = data.phase[ids]
            task = data.task[ids]
            logits = np.mean([model(inputs, phase, task).numpy() for model in self.models], axis=0)
        return logits

    @torch.inference_mode()
    def batch(self, data, ids):
        return stable_prob(self.batch_logits(data, ids)) @ self.weights


class FrozenProbe:
    def __init__(self, probe_root):
        self.config = json.loads((probe_root / "frozen-probe.json").read_text())
        self.parts = {}
        self.specialists = self.config.get("specialists", {})
        early = self.config.get("early")
        self.early = early if isinstance(early, list) else [early] if early else []
        self.support = self.config.get("interval_support")
        all_entries = self.config["recipe"] + [part for view in self.specialists.values() for part in view["recipe"]]
        all_entries.extend(entry for part in self.early for entry in part["recipe"])
        if self.support:
            all_entries.extend(self.support["recipe"])
        for name, formula in dict.fromkeys(tuple(row[:2]) for row in all_entries):
            file = probe_root / f"{name}.pt"
            raw = file.read_bytes()
            if sha256(raw).hexdigest() != self.config["model_hashes"][name]:
                raise ValueError(f"Probe file digest mismatch: {file}")
            view = View(raw, name, FORMULAS[formula])
            self.parts[name, formula] = view
        self.threshold = self.config["forecast_threshold"]
        self.interval_threshold = self.config["interval_threshold"]

    def for_task(self, task):
        base = self.config["recipe"]
        expert = self.specialists.get(task)
        recipes = [base, expert["recipe"] if expert else (), self.support["recipe"] if self.support else ()]
        recipes.extend(part["recipe"] for part in self.early)
        variants = [[(self.parts[name, formula], np.float32(weight)) for name, formula, weight in bank]
                    for bank in recipes]
        return variants, expert


class Detector:
    """Maintain one independent probe state per rollout."""

    def __init__(self, frozen, interval_root, task):
        self.frozen = frozen
        self.interval = IntervalDetector(interval_root, task)
        self.task_name = task
        self.task = torch.tensor([TASKS.index(task)])
        self.last = None
        self.plan = None
        self.trail = np.zeros((50, 14), dtype=np.float32)
        self.query = 0
        self.variants, self.expert = frozen.for_task(task)
        self.carry = {view: None for bank in self.variants for view, _ in bank}
        self.keys = set().union(*(view.keys for view in self.carry))
        self.hidden = self.keys - {"plan", "history", "clock_features", *VIEWS}
        self.has_tokens = bool(self.keys & VIEWS.keys())

    def score(self, path, step):
        start = monotonic_ns()
        gap = 0 if self.last is None else step - self.last
        if (self.last is None and step != 0) or (self.last is not None and not 0 < gap <= 50):
            raise ValueError(f"Unexpected policy query at {step} after {self.last}")
        with np.load(path, allow_pickle=False) as packet:
            full = {key: ("v12" if key == "full_v12" else f"vf{key.removeprefix('full_v')}")
                    for key in self.hidden if key.startswith("full_v")}
            views = {key: (key.split("_")[1], int(key[4]) if key.startswith("slot") else slice(0, 3))
                     for key in self.hidden if key.startswith(("slot", "image_"))}
            keys = (self.hidden - full.keys() - views.keys()) | set(full.values()) | {name for name, _ in views.values()}
            values = snapshot(packet, keys)
            values.update({key: values[source] for key, source in full.items()})
            values.update({key: values[source][position] for key, (source, position) in views.items()})
            if self.has_tokens:
                values.update(read_tokens(packet))
            plan = packet["predicted_actions"].astype(np.float32)
        if plan.shape != (50, 14) or not np.isfinite(plan).all():
            raise ValueError(f"Invalid action plan: {path}")
        trail = np.concatenate((self.trail[gap:], self.plan[:gap])) if gap else self.trail
        keys = self.keys
        if "plan" in keys:
            values["plan"] = plan_signal(plan, step)
        if "history" in keys:
            values["history"] = history_signal(trail, step)
        if "clock_features" in keys:
            values["clock_features"] = clock_features(step)
        phase = torch.from_numpy(phase_signal(step))[None, None]
        risk = {}
        for view, state in self.carry.items():
            risk[view], self.carry[view] = view.step(values, phase, self.task, step, state)
        def weighted(bank):
            return np.sum([risk[view] * weight for view, weight in bank], dtype=np.float32)

        score = weighted(self.variants[0])
        if self.expert:
            specialist = weighted(self.variants[1]) * np.float32(self.expert["scale"]) + np.float32(self.expert["intercept"])
            weight = np.float32(self.expert["weight"])
            score = (np.float32(1.) - weight) * score + weight * specialist
        for early, branch in zip(self.frozen.early, self.variants[3:], strict=True):
            lead = weighted(branch) * np.float32(early["scale"]) + np.float32(early["intercept"])
            score = np.maximum(score, lead)
        score -= np.float32(offsets_for(self.task_name, self.query, self.frozen.config["offsets"]))
        iv = self.interval.score(path, step)["interval_score"]
        if self.frozen.support:
            support = self.frozen.support
            iv += support["weight"] * (float(weighted(self.variants[2])) - support["center"])
        if not np.isfinite(score) or not np.isfinite(iv):
            raise ValueError("Nonfinite risk score")
        self.last, self.plan, self.trail = step, plan, trail
        self.query += 1
        onset = bool(crosses(score, self.frozen.threshold))
        active = bool(crosses(iv, self.frozen.interval_threshold))
        return {"score": float(score), "interval": iv, "onset_alarm": onset, "interval_alarm": active,
                "alarm": active or onset, "elapsed_ns": monotonic_ns() - start}


def verify(args):
    data = open_data(args)
    ids = data.members[args.partition][:args.limit]
    rows = data.subset(ids)
    metric = Windows(rows, data.T)
    probe = FrozenProbe(args.release)
    width = metric.width
    bank = {key: view.batch(data, ids) for key, view in probe.parts.items()}
    prediction = conditional(metric, bank, probe.config["recipe"], probe.specialists, probe.early)
    prediction = shifted(metric, prediction, probe.config["offsets"])
    split = "val" if args.partition == "validation" else "cal"
    baseline_interval, _ = old_interval(args.interval, split, metric)
    batch_interval = interval_support_score(baseline_interval, bank, probe.support)
    batch_forecast = crosses(prediction, probe.threshold) & metric.valid
    batch_active = crosses(batch_interval, probe.interval_threshold) & metric.valid
    joint = batch_forecast | batch_active
    records = []
    differences = []
    iv_differences = []
    latency = []
    mismatches = np.zeros(3, dtype=int)
    for i, row in enumerate(rows):
        round_name = f"round-{row['round']:02d}"
        name = args.raw / round_name / row["task"] / f"selector{row['selector']}" / f"layout{row['layout']}"
        online = Detector(probe, args.interval, row["task"])
        for q, clock in enumerate(row["clocks"]):
            result = online.score(name / "probe" / "hidden" / f"query-{q:06d}" / "arrays.npz", clock)
            differences.append(abs(result["score"] - prediction[i, q]))
            iv_differences.append(abs(result["interval"] - batch_interval[i, q]))
            mismatches += np.array([result["onset_alarm"], result["interval_alarm"], result["alarm"]]) != (
                batch_forecast[i, q], batch_active[i, q], joint[i, q])
            if q:
                latency.append(result["elapsed_ns"] / 1e6)
        t = len(row["clocks"])
        if t > width:
            raise ValueError("Validation query count changed")
        records.append({**{k: row[k] for k in ("id", "task", "selector", "layout", "status", "success", "events", "clocks", "query_frames")},
                        "onset_score": prediction[i, :t].tolist(), "onset_alarm": batch_forecast[i, :t].tolist(),
                        "interval_score": batch_interval[i, :t].tolist(), "interval_alarm": batch_active[i, :t].tolist(), "alarm": joint[i, :t].tolist()})
        if (i + 1) % 100 == 0:
            print(f"Streaming parity on {i + 1} episodes", flush=True)
    error = float(max(differences))
    iv_error = float(max(iv_differences))
    if error > 5e-5 or iv_error > 5e-5 or mismatches.any():
        raise ValueError(f"Different batch and streaming decisions: {error:.4g}, {iv_error:.4g}, {mismatches.tolist()}")
    detailed = metric.score(joint, detail=True)
    detailed.pop("details")
    detailed.pop("passes_goal")
    parity = {"episodes": len(rows), "queries": len(differences), "max_score_error": error, "max_interval_error": iv_error,
              "mismatches": mismatches.tolist(), "cpu_ms": np.quantile(latency, [.50, .95]).tolist()}
    results = {"release": summary(counts(metric, joint)), "by_group": detailed, "stream": parity}
    if split == "val" and args.incumbent is not None:
        old = {row["id"]: row for row in read(args.incumbent / "validation-onset-scores.jsonl.gz")}
        old_forecast = metric.pack([old[r["id"]]["onset_score"] for r in rows])
        before = metric.pack([old[r["id"]]["alarms"] for r in rows]).astype(bool)
        match = probe.config["incumbent_at_8"]
        strict = (old_forecast > match["forecast_threshold"]) | (baseline_interval > match["interval_threshold"])
        results["incumbent"] = summary(counts(metric, before))
        results["incumbent_at_8"] = summary(counts(metric, strict))
    if args.limit is None and args.partition == "validation":
        results["layout_ci95"] = bootstrap(metric, joint)
        write_json(args.release / "validation.json", results)
        with gzip.open(args.release / "validation-queries.jsonl.gz", "wt") as f:
            for row in records:
                f.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
    print(json.dumps(results["release"]), flush=True)
    print(json.dumps(parity), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "layers", "assignment", "raw", "release", "interval"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--incumbent", type=Path)
    parser.add_argument("--partition", choices=("calibration", "validation"), default="calibration")
    torch.set_num_threads(1)
    verify(parser.parse_args())

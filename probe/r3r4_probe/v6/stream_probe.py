"""Replay or serve a frozen causal probe with independent batch verification."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import monotonic_ns

import numpy as np
import torch

from train_probe import (FLOW, MODAL, HEADS, TASKS, Probe, Trial, Windows, attach_chunks, attach_flows, attach_history, attach_seams,
                         chunk_features, clock_features, derived_features, open_base, seam_features, write_json)
from probe_stream import View as PriorView, crosses, history_signal, phase_signal, plan_signal, snapshot, transform
from probe_select import FORMULAS, counts, offsets_for, old_interval, shifted, summary
from select_probe import affine_terms, apply_affine, combine_specialists, core_score, forecast_value, interval_value, pooled, previous, supported_value
from stream_active import Detector as IntervalDetector
from onset_select import bootstrap, read
from token_views import VIEWS, read_tokens
from directional_probe import predict as predict_directional, model_logits, vectorize, view_features


class View(PriorView):
    def __init__(self, raw, tag, formula):
        if not tag.startswith("v6-"):
            super().__init__(raw, tag, formula)
            return
        directional = tag.startswith("v6-dir-")
        pack = torch.load(BytesIO(raw), map_location="cpu", weights_only=not directional)
        schema = "rd-probe-v6-directions" if directional else "rd-probe-v6"
        if pack["schema"] != schema or tuple(pack["heads"]) != HEADS:
            raise ValueError(f"Incompatible package {tag}")
        self.family = "directional" if directional else "neural"
        self.weights = np.asarray(formula, dtype=np.float32)
        self.references = None
        self.specs = [{k: v.numpy() if torch.is_tensor(v) else v for k,v in row.items()} for row in pack["features"]]
        self.keys = {r["key"] for r in self.specs}
        if directional:
            self.parameters = pack["parameters"]
            self.models = pack["models"]
            return
        self.models = []
        for state in pack["models"]:
            model = Probe(Trial(**pack["trial"]), pack["input_dim"])
            model.load_state_dict(state)
            self.models.append(model.eval())

    def step_logits(self, values, phase, task, clock, memory):
        if self.family != "directional":
            return super().step_logits(values, phase, task, clock, memory)
        raw = transform(values, self.specs)
        first, last = (raw, raw) if memory is None else memory
        source, query, tag = vectorize(raw[None], phase.numpy()[0], task.numpy(), first[None], last[None])
        value = view_features(source, query, tag, self.parameters)
        return model_logits(self.models, value)[0], (first, raw)

    def batch_logits(self, data, ids):
        if self.family != "directional":
            return super().batch_logits(data, ids)
        columns = []
        for spec in self.specs:
            part = data.raw(spec["key"])[:data.n_queries]
            if spec["part"] is not None:
                part = part[:,spec["part"]]
            value = ((part.astype(np.float32) - spec["center"]) / spec["scale"]).clip(-7, 7)
            if spec["basis"] is not None:
                value = ((value @ spec["basis"]) / spec["axis"]).clip(-7, 7)
            columns.append(value)
        x = torch.from_numpy(data.pad(np.concatenate(columns, axis=-1)))
        return predict_directional(x, data, ids, self.parameters, self.models)


class FrozenProbe:
    def __init__(self, folder):
        self.config = json.loads((folder / "frozen-probe.json").read_text())
        if self.config["schema"] != "rd-probe-v6-trigger":
            raise ValueError("Incompatible trigger package")
        self.recipe = [((tag, formula), np.float32(weight)) for tag, formula, weight in self.config["recipe"]]
        self.specialists = self.config["specialists"]
        self.support = self.config.get("interval_support")
        keys = {key for key, _ in self.recipe} | {tuple(s["member"]) for s in self.specialists.values()}
        if self.support is not None:
            keys.add(tuple(self.support["member"]))
        self.views = {}
        for tag, formula in sorted(keys):
            file = folder / f"{tag}.pt"
            raw = file.read_bytes()
            if sha256(raw).hexdigest() != self.config["model_hashes"][tag]:
                raise ValueError(f"Hash mismatch: {file}")
            self.views[tag, formula] = View(raw, tag, FORMULAS[formula])


LOCAL = {"clock_features", "clock_history", "plan", "history", "command_history", "chunk", "past_chunk", "seam", *VIEWS}


def from_packet(packet, keys, step, trail):
    extra = keys & (FLOW.keys() | MODAL.keys())
    hidden = keys - LOCAL - extra
    full = {key: ("v12" if key == "full_v12" else f"vf{key.removeprefix('full_v')}")
            for key in hidden if key.startswith("full_v")}
    views = {key: (key.split("_")[1], int(key[4]) if key.startswith("slot") else slice(0, 3))
             for key in hidden if key.startswith(("slot", "image_"))}
    normal = (hidden - full.keys() - views.keys()) | set(full.values()) | {name for name, _ in views.values()}
    normal |= {part for key in extra if key in FLOW for part in FLOW[key]} | {MODAL[key] for key in extra if key in MODAL}
    result = snapshot(packet, normal)
    result.update(derived_features(result, extra))
    result.update({key: result[source] for key, source in full.items()})
    result.update({key: result[source][slot] for key, (source, slot) in views.items()})
    if keys & VIEWS.keys():
        result.update(read_tokens(packet))
    plan = packet["predicted_actions"].astype(np.float32)
    if plan.shape != (50, 14) or not np.isfinite(plan).all():
        raise ValueError("Invalid action chunk in capture")
    if "plan" in keys:
        result["plan"] = plan_signal(plan, step)
    if "chunk" in keys:
        result["chunk"] = chunk_features(plan)
    if "past_chunk" in keys:
        result["past_chunk"] = chunk_features(trail)
    if "seam" in keys:
        result["seam"] = seam_features(plan, trail, step)
    for name in keys & {"history", "command_history"}:
        result[name] = history_signal(trail, step)
    for name in keys & {"clock_features", "clock_history"}:
        result[name] = clock_features(step)
    return result, plan


class Detector:
    """Score one rollout using the captured query and the actions committed so far."""

    def __init__(self, frozen, interval, task):
        self.frozen = frozen
        self.interval = IntervalDetector(interval, task)
        self.task_name = task
        self.task = torch.tensor([TASKS.index(task)])
        self.expert = frozen.specialists.get(task)
        keys = [key for key, _ in frozen.recipe]
        if self.expert:
            keys.append(tuple(self.expert["member"]))
        if frozen.support:
            keys.append(tuple(frozen.support["member"]))
        self.carry = dict.fromkeys(keys)
        self.keys = set().union(*(frozen.views[key].keys for key in keys))
        self.last_step = self.plan = self.prior = None
        self.trail = np.zeros((50, 14), dtype=np.float32)
        self.prior_iv = np.float32(.70)
        self.query = 0

    def score(self, path, step):
        start = monotonic_ns()
        gap = 0 if self.last_step is None else step - self.last_step
        if (self.last_step is None and step != 0) or (self.last_step is not None and not 0 < gap <= 50):
            raise ValueError(f"Invalid query step {step} after {self.last_step}")
        trail = np.concatenate((self.trail[gap:], self.plan[:gap])) if gap else self.trail
        with np.load(path, allow_pickle=False) as packet:
            values, plan = from_packet(packet, self.keys, step, trail)
        phase = torch.from_numpy(phase_signal(step))[None, None]
        scores = {}
        for key, carry in self.carry.items():
            scores[key], self.carry[key] = self.frozen.views[key].step(values, phase, self.task, step, carry)
        c = self.frozen.config
        core = pooled([scores[key] for key, _ in self.frozen.recipe], [weight for _, weight in self.frozen.recipe], c.get("pooling", "mean"))
        value = core
        if self.expert:
            e = self.expert
            value = (1 - np.float32(e["weight"])) * core + np.float32(e["weight"]) * (scores[tuple(e["member"])] * np.float32(e["scale"]) + np.float32(e["offset"]))
        forecast = forecast_value(value, value if self.prior is None else self.prior, c["rise"])
        scale, bias = affine_terms(c.get("tail_affine", {}), self.task_name, self.query)
        forecast = forecast * np.float32(scale) + np.float32(bias)
        forecast -= np.float32(offsets_for(self.task_name, self.query, c["offsets"]))
        raw_iv = self.interval.score(path, step)["interval_score"]
        iv = interval_value(raw_iv, self.prior_iv, core, c["confirm"], c["sustain"])
        iv = supported_value(iv, self.frozen.support, scores)
        if not np.isfinite(forecast) or not np.isfinite(iv):
            raise ValueError("Non-finite probe evidence")
        self.last_step, self.plan, self.trail, self.prior, self.prior_iv = step, plan, trail, value, raw_iv
        self.query += 1
        p, a = bool(crosses(forecast, c["forecast_threshold"])), bool(crosses(iv, c["interval_threshold"]))
        return {"onset_score": float(forecast), "interval_score": float(iv), "onset_alarm": p,
                "interval_alarm": a, "alarm": p or a, "score_ns": monotonic_ns() - start}


def batched(frozen, data, ids, w, base_interval):
    c = frozen.config
    bank = {key: view.batch(data, ids) for key, view in frozen.views.items()}
    pooling = c.get("pooling", "mean")
    core = core_score(bank, c["recipe"], pooling)
    value = combine_specialists(w, bank, c["recipe"], c["specialists"], pooling)
    onset = forecast_value(value, previous(value), c["rise"])
    onset = shifted(w, apply_affine(w, onset, c.get("tail_affine", {})), c["offsets"])
    iv = interval_value(base_interval, previous(base_interval, .70), core, c["confirm"], c["sustain"])
    iv = supported_value(iv, frozen.support, bank)
    return onset, iv


def verify(args):
    data = open_base(args)
    frozen = FrozenProbe(args.release)
    keys = set().union(*(view.keys for view in frozen.views.values()))
    if "chunk" in keys:
        attach_chunks(data, args.cache)
    if keys & {"command_history", "clock_history", "past_chunk"}:
        attach_history(data, args.cache)
    if "seam" in keys:
        attach_seams(data, args.cache)
    attach_flows(data, keys)
    c = frozen.config
    ids = data.members[args.partition][:args.limit]
    rows = data.subset(ids)
    w = Windows(rows, data.T)
    split = "val" if args.partition == "validation" else "cal"
    old, _ = old_interval(args.interval, split, w)
    onset, iv = batched(frozen, data, ids, w, old)
    f = crosses(onset, c["forecast_threshold"]) & w.valid
    a = crosses(iv, c["interval_threshold"]) & w.valid
    joint = f | a
    report = summary(counts(w, joint))
    print("Batch metrics", json.dumps(report), flush=True)
    if args.limit is None and split == "cal" and report != c["calibration_metrics"]:
        raise ValueError("Replayed calibration does not match frozen episode counts")
    query_rows, latencies, all_diffs = [], [], []
    mismatches = np.zeros(3, dtype=int)
    for i, row in enumerate(rows):
        part = args.raw / f"round-{row['round']:02d}" / row["task"] / f"selector{row['selector']}" / f"layout{row['layout']}"
        detector = Detector(frozen, args.interval, row["task"])
        for j, step in enumerate(row["clocks"]):
            result = detector.score(part / "probe" / "hidden" / f"query-{j:06d}" / "arrays.npz", step)
            all_diffs.append((abs(result["onset_score"] - onset[i,j]), abs(result["interval_score"] - iv[i,j])))
            mismatches += np.asarray([result["onset_alarm"], result["interval_alarm"], result["alarm"]]) != (f[i,j], a[i,j], joint[i,j])
            if j:
                latencies.append(result["score_ns"] / 1e6)
        if (i+1) % 100 == 0:
            print(f"Replay {i+1} / {len(rows)} trajectories", flush=True)
        n = len(row["clocks"])
        query_rows.append({**{k:row[k] for k in ("id", "task", "selector", "layout", "status", "success", "events", "clocks", "query_frames")},
                           "onset_score": onset[i,:n].tolist(), "interval_score": iv[i,:n].tolist(),
                           "onset_alarm": f[i,:n].tolist(), "interval_alarm": a[i,:n].tolist(), "alarm": joint[i,:n].tolist()})
    diff = np.max(all_diffs, axis=0)
    parity = {"episodes": len(rows), "queries": len(all_diffs), "onset_max_error": float(diff[0]), "interval_max_error": float(diff[1]),
              "mismatches": mismatches.tolist(), "cpu_scoring_ms": np.quantile(latencies, [.5, .95]).tolist() if latencies else []}
    print("Stream check", json.dumps(parity), flush=True)
    if max(diff) > 5e-5 or mismatches.any():
        raise ValueError("Streaming decisions did not match batch on all queries")
    if args.limit is None and split == "val":
        detailed = w.score(joint, detail=True)
        detailed.pop("details")
        detailed.pop("passes_goal")
        output = {"release": report, "by_group": detailed, "stream": parity, "layout_ci95": bootstrap(w, joint)}
        if args.incumbent is not None:
            bank = {r["id"]: r for r in read(args.incumbent / "validation-onset-scores.jsonl.gz")}
            prior = w.pack([bank[r["id"]]["alarms"] for r in rows]).astype(bool)
            output["v4"] = summary(counts(w, prior))
        write_json(args.release / "validation.json", output)
        with gzip.open(args.release / "validation-queries.jsonl.gz", "wt") as out:
            for r in query_rows:
                out.write(json.dumps(r, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "layers", "assignment", "release", "interval", "raw"):
        parser.add_argument(f"--{k}", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--partition", choices=("validation", "calibration"), default="calibration")
    parser.add_argument("--limit", type=int)
    torch.set_num_threads(1)
    verify(parser.parse_args())

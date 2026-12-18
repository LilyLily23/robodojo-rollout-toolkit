"""Tune three query-level probes on development layouts, then assess held-out r3/r4."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import gzip
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import HEADS, HORIZONS, write_json
from metrics import evaluate, paired_recall, ranking_metrics, targets, threshold
from model import TASKS, Probe, action_features, load_weights, normalize

ROUTES = ("ActProbe", "SAFE-LSTM", "Fusion")
SEEDS = (107, 271, 613)
BUDGETS = (.10, .20)


@dataclass(frozen=True)
class Config:
    route: str
    enhanced_action: bool = False
    hidden: str = "ae_last"
    terminal_weight: float = .25
    baseline: bool = False


class RaceData:
    def __init__(self, cache, device):
        manifest = json.loads((cache / "split.json").read_text())
        self.manifest = manifest
        self.rows = [row for row in manifest["episodes"] if row["split"] != "closed_loop"]
        self.ids = {split: np.array([i for i, r in enumerate(self.rows) if r["split"] == split], dtype=int)
                    for split in ("train", "development", "calibration", "test")}
        self.lengths = np.array([len(r["clocks"]) for r in self.rows])
        self.device = device
        with np.load(cache / "features.npz", allow_pickle=False) as packet:
            actions = packet["actions"]
            steps = np.concatenate([r["clocks"] for r in self.rows])
            raw = {name: packet[name] for name in ("ae_last", "ae_mean")}
            raw.update(acm=action_features(actions, steps, False),
                       dynamics=action_features(actions, steps, True))
        lengths = np.r_[0, np.cumsum(self.lengths)]
        query_ids = [np.arange(lengths[i], lengths[i + 1]) for i in self.ids["train"]]
        train_queries = np.concatenate(query_ids)
        self.features = {}
        self.stats = {}
        for name, array in raw.items():
            training = array[train_queries]
            center = training.mean(axis=0)
            scale = np.maximum(training.std(axis=0), .0001)
            self.stats[name] = (center, scale)
            self.features[name] = self.pad(normalize(array, center, scale))
        self.task = torch.tensor([TASKS.index(r["task"]) for r in self.rows], device=device)
        label_weight = list(map(targets, self.rows))
        self.label, self.weight = [self.pad(np.concatenate(x)) for x in zip(*label_weight, strict=True)]
        y = self.label[self.ids["train"]]
        w = self.weight[self.ids["train"]]
        pos, neg = (y * w).sum((0, 1)), ((1 - y) * w).sum((0, 1))
        if torch.any(pos <= 0) or torch.any(neg <= 0):
            raise ValueError("Missing class in training targets")
        self.pos_weight = (neg / pos).clamp(1, 30)
        self.loss_scale = (w * (1 - y + y * self.pos_weight)).sum((0, 1)) / len(y)

    def pad(self, values):
        result = np.zeros((len(self.rows), int(self.lengths.max()), values.shape[-1]), dtype=np.float32)
        start = 0
        for i, n in enumerate(self.lengths):
            result[i, :n] = values[start:start + n]
            start += n
        if start != len(values):
            raise ValueError("Feature and query lengths disagree")
        return torch.from_numpy(result).to(self.device)

    def rows_for(self, split):
        return [self.rows[i] for i in self.ids[split]]

    def inputs(self, config, index):
        action = self.features["dynamics" if config.enhanced_action else "acm"]
        hidden = self.features[config.hidden]
        return (action[index] if config.route != "SAFE-LSTM" else None,
                hidden[index] if config.route != "ActProbe" else None, self.task[index])


def predict(model, data, config, split, verify=False):
    model.eval()
    ids = data.ids[split]
    scores = []
    with torch.inference_mode():
        for index in np.array_split(ids, ceil(len(ids) / 64)):
            action, hidden, task = data.inputs(config, index)
            logits, _ = model(action, hidden, task)
            if verify and len(scores) == 0:
                state = None
                segments = []
                for i in range(logits.shape[1]):
                    segment, state = model(None if action is None else action[:, i:i+1],
                                           None if hidden is None else hidden[:, i:i+1], task, state)
                    segments.append(segment)
                torch.testing.assert_close(torch.cat(segments, dim=1), logits, atol=3e-5, rtol=3e-5)
            output = logits.sigmoid().cpu().numpy()
            scores.extend(value[:data.lengths[i]] for i, value in zip(index, output, strict=True))
    return scores


def selection_score(rows, scores):
    metrics = ranking_metrics(rows, scores)
    return (metrics["a25"]["ap"] + metrics["a50"]["ap"]) / 2


def fit(data, config, seed, epochs):
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    name = "dynamics" if config.enhanced_action else "acm"
    model = Probe(config.route, data.features[name].shape[-1]).to(data.device)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=data.pos_weight)
    objective = torch.tensor([.65, 1., 1., .45, config.terminal_weight], device=data.device)
    if config.baseline:
        objective[:-1] = 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    dev_rows = data.rows_for("development")
    best_score = -np.inf
    best = None
    log = []
    for epoch in range(epochs):
        model.train()
        order = generator.permutation(data.ids["train"])
        running = []
        for batch in np.array_split(order, ceil(len(order) / 48)):
            prediction, _ = model(*data.inputs(config, batch))
            errors = loss_fn(prediction, data.label[batch]) * data.weight[batch]
            loss = (errors.sum(dim=(0, 1)) * objective / data.loss_scale).sum() / len(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            running.append(float(loss.detach()))
        dev = predict(model, data, config, "development")
        if config.baseline:
            quality = ranking_metrics(dev_rows, dev)["terminal"]["max_auroc"]
        else:
            quality = selection_score(dev_rows, dev)
        log.append({"epoch": epoch + 1, "loss": float(np.mean(running)), "development_score": quality})
        if quality > best_score:
            best_score = quality
            best = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
    model.load_state_dict(best)
    print(f"{config} seed={seed} dev={best_score:.4f}", flush=True)
    return model, {"seed": seed, "best_score": best_score,
                   "best_epoch": max(log, key=lambda row: row["development_score"])["epoch"], "epochs": log}


def ensemble(members):
    return [np.stack(query_scores).mean(axis=0) for query_scores in zip(*members, strict=True)]


def save_weights(out, name, config, models, data):
    features = {key: tuple(torch.as_tensor(a) for a in data.stats[key]) for key in ("acm", "dynamics", config.hidden)}
    torch.save({"config": asdict(config), "heads": HEADS, "tasks": TASKS, "scaling": features,
                "members": [{k: v.detach().cpu() for k, v in model.state_dict().items()} for model in models]},
               out / f"{name}.pt")


def clock_control(data):
    """Fit a smoothed task/time risk table using training windows only."""
    training = data.rows_for("train")
    max_queries = int(data.lengths.max())
    positive = np.zeros((len(TASKS), max_queries, len(HEADS)))
    count = np.zeros_like(positive)
    for row in training:
        label, weight = targets(row)
        task = TASKS.index(row["task"])
        positive[task, :len(label)] += label * weight
        count[task, :len(label)] += weight
    global_rate = positive.sum((0, 1)) / count.sum((0, 1))
    prior_strength = 6.
    risk = (positive + global_rate * prior_strength) / (count + prior_strength)
    cal, test = data.rows_for("calibration"), data.rows_for("test")
    cal_scores, test_scores = [[risk[TASKS.index(row["task"]), :len(row["clocks"])] for row in rows]
                               for rows in (cal, test)]
    report = {"ranking": ranking_metrics(test, test_scores), "event_operating_points": {}}
    for head, horizon in enumerate(HORIZONS):
        for budget in BUDGETS:
            cut = threshold(cal, [s[:, head] for s in cal_scores], horizon, budget)
            groups = {"all": range(len(test)),
                      "video_confirmed": [i for i, row in enumerate(test) if row["status"] == "labeled"]}
            report["event_operating_points"][f"{HEADS[head]}@{int(budget * 100)}"] = {
                "calibration": cut, "test": {name: evaluate([test[i] for i in ids], [test_scores[i][:, head] for i in ids],
                                                           horizon, cut["value"])[0] for name, ids in groups.items()}}
    return report


def terminal_at_budget(cal_rows, cal_scores, test_rows, test_scores):
    maxima = np.array([score[:, 4].max() for row, score in zip(cal_rows, cal_scores, strict=True) if row["success"]])
    cut = ceil((len(maxima) + 1) * .9)
    cutoff = float(np.partition(maxima, cut - 1)[cut - 1]) if cut <= len(maxima) else 1.
    count = Counter()
    for row, score in zip(test_rows, test_scores, strict=True):
        label = "success" if row["success"] else "failure"
        count[label] += 1
        count[f"{label}_alarm"] += bool((score[:, 4] > cutoff).any())
    return {"threshold": cutoff, "calibration_successes": len(maxima), "test": dict(count)}


def compare(data, models, out):
    cal = data.rows_for("calibration")
    test = data.rows_for("test")
    groups = {"all": list(range(len(test))),
              "video_confirmed": [i for i, row in enumerate(test) if row["status"] == "labeled"],
              "weak": [i for i, row in enumerate(test) if row["status"] != "labeled"]}
    groups.update({task: [i for i, row in enumerate(test) if row["task"] == task] for task in TASKS})
    reports, match = {}, {}
    for name, record in models.items():
        config, members = record
        cal_scores = ensemble([predict(model, data, config, "calibration", verify=True) for model in members])
        test_scores = ensemble([predict(model, data, config, "test") for model in members])
        report = {"config": asdict(config),
                  "ranking": {key: ranking_metrics([test[i] for i in indices], [test_scores[i] for i in indices])
                              for key, indices in groups.items()}}
        reports[name] = report
        if config.terminal_weight:
            report["terminal_operating_point"] = terminal_at_budget(cal, cal_scores, test, test_scores)
        else:
            for metrics in report["ranking"].values():
                metrics.pop("terminal", None)
        if config.baseline:
            report["ranking"] = {key: {"terminal": metrics["terminal"]} if "terminal" in metrics else {}
                                 for key, metrics in report["ranking"].items()}
            continue
        report["event_operating_points"] = {}
        for head, horizon in enumerate(HORIZONS):
            for budget in BUDGETS:
                key = f"{HEADS[head]}@{int(100 * budget)}"
                selected = threshold(cal, [score[:, head] for score in cal_scores], horizon, budget)
                report["event_operating_points"][key] = {"calibration": selected, "test": {}}
                for group, indices in groups.items():
                    rows = [test[i] for i in indices]
                    risk = [test_scores[i][:, head] for i in indices]
                    result, details = evaluate(rows, risk, horizon, selected["value"])
                    report["event_operating_points"][key]["test"][group] = result
                    if group in ("all", "video_confirmed"):
                        match[name, key, group] = rows, details
        filename = out / f"{name}-query-scores.jsonl.gz"
        with gzip.open(filename, "wt") as file:
            for split, rows, values in (("calibration", cal, cal_scores), ("test", test, test_scores)):
                for row, score in zip(rows, values, strict=True):
                    file.write(json.dumps({"id": row["id"], "split": split, "status": row["status"],
                                           "success": row["success"], "clocks": row["clocks"],
                                           "events": row["events"], "scores": {head: values.tolist() for head, values
                                               in zip(HEADS, score.T, strict=True) if head != "terminal" or config.terminal_weight}},
                                          ensure_ascii=False) + "\n")
                if split == "test":
                    for detail in match[name, "a50@10", "all"][1]:
                        file.write(json.dumps({"split": "test_a50_at_10_alarm_matches", **detail}) + "\n")
    intervals = {}
    for key in ("a25@10", "a50@10", "a50@20"):
        for group in ("all", "video_confirmed"):
            for left, right in (("SAFE-LSTM", "ActProbe"), ("Fusion", "ActProbe"), ("Fusion", "SAFE-LSTM")):
                rows, first = match[left, key, group]
                _, second = match[right, key, group]
                intervals[f"{left} minus {right}, {key}, {group}"] = paired_recall(rows, first, second)
    return reports, intervals


def report_run(data, models, out):
    models_report, intervals = compare(data, models, out)
    for name, report in models_report.items():
        report["checkpoint_sha256"] = sha256((out / f"{name}.pt").read_bytes()).hexdigest()
    write_json(out / "results.json", {"annotation_sha256": data.manifest["annotation_sha256"],
                                     "split_seed": data.manifest["split_seed"],
                                     "splits": dict(Counter(row["split"] for row in data.manifest["episodes"])),
                                     "models": models_report, "task_and_clock_control": clock_control(data),
                                     "paired_recall_difference_ci95": intervals})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    data = RaceData(args.cache, args.device)
    if args.evaluate_only:
        saved = {}
        for route in ROUTES:
            for name in (route, f"{route}-terminal"):
                checkpoint, members = load_weights(args.out / f"{name}.pt", args.device)
                saved[name] = Config(**checkpoint["config"]), members
        report_run(data, saved, args.out)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    configs = {
        "ActProbe": [Config("ActProbe"), Config("ActProbe", enhanced_action=True),
                     Config("ActProbe", enhanced_action=True, terminal_weight=0)],
        "SAFE-LSTM": [Config("SAFE-LSTM"), Config("SAFE-LSTM", hidden="ae_mean"),
                      Config("SAFE-LSTM", hidden="ae_last", terminal_weight=0)],
        "Fusion": [Config("Fusion", enhanced_action=True), Config("Fusion", enhanced_action=True, hidden="ae_mean"),
                   Config("Fusion", enhanced_action=True, terminal_weight=0)],
    }
    models, training = {}, {}
    for route, candidates in configs.items():
        ran = [(config, *fit(data, config, SEEDS[0], args.epochs)) for config in candidates]
        config, primary, log = max(ran, key=lambda item: item[2]["best_score"])
        members = [primary]
        training[route] = {"selection": [{"config": asdict(c), **result} for c, _, result in ran], "selected": [log]}
        for seed in SEEDS[1:]:
            model, result = fit(data, config, seed, args.epochs)
            members.append(model)
            training[route]["selected"].append(result)
        models[route] = config, members
        save_weights(args.out, route, config, members, data)
        term = Config(route, terminal_weight=1., baseline=True)
        baseline, result = fit(data, term, SEEDS[0], args.epochs)
        name = f"{route}-terminal"
        models[name] = term, [baseline]
        training[name] = result
        save_weights(args.out, name, term, [baseline], data)
    write_json(args.out / "training.json", training)
    print("Development model selection frozen. Calibrating and evaluating.", flush=True)
    report_run(data, models, args.out)
    print("Evaluation complete.", flush=True)


if __name__ == "__main__":
    main()

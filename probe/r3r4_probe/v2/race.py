"""Choose probe architecture, supervision and risk thresholds within the 80% split."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import gzip
import json
from math import ceil
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.utils.extmath import randomized_svd
import torch
from torch import nn

from prepare import layout_key, order, write_json
from features import (BLOCKS, HEADS, TASKS, RiskNetwork, Setting, flatten_blocks,
                      history_signal, phase_signal, plan_signal, vlm_combined)
from labels import build_targets
from metrics import evaluate, negative_mask, paired_recall, ranking_metrics, threshold

SEEDS = (37, 157, 443)
REFERENCE = Setting("safe", width=48, pre=0., temporal_delta=False)
CAL_BUDGETS = (.05, .10, .15, .20)


class Dataset:
    def __init__(self, cache):
        self.manifest = json.loads((cache / "manifest.json").read_text())
        self.rows = self.manifest["episodes"] + self.manifest["legacy_episodes"]
        self.n_recent = len(self.manifest["episodes"])
        self.lengths = np.array([len(r["clocks"]) for r in self.rows])
        self.n_steps = int(self.lengths.max())
        self.offsets = np.r_[0, np.cumsum(self.lengths)]
        self.recent_queries = self.offsets[self.n_recent]
        self.phase = self.pad(phase_signal(np.concatenate([r["clocks"] for r in self.rows])))
        self.task = torch.tensor([TASKS.index(r["task"]) for r in self.rows])
        rowlist = self.manifest["episodes"]
        self.validation = np.array([i for i, row in enumerate(rowlist) if row["fold"] < 0])
        by_stratum = defaultdict(set)
        for row in rowlist:
            key = layout_key(row)
            if row["fold"] >= 0:
                by_stratum[key[:2]].add(key)
        calibration = {key for cells in by_stratum.values() for key in order(cells, "calibration")[:round(.1 * len(cells))]}
        self.calibration = np.array([i for i, r in enumerate(rowlist) if layout_key(r) in calibration])
        self.fit = np.array([i for i, r in enumerate(rowlist) if r["fold"] >= 0 and layout_key(r) not in calibration])
        self.legacy = np.array([i for i in range(self.n_recent, len(self.rows)) if layout_key(self.rows[i]) not in calibration])
        self.features = {name: np.load(cache / f"{name}.npy", mmap_mode="r")
                         for name in ("ae", "ae_mean", "ae_slots", "vlm_last", "vlm_mid")}
        plan = np.load(cache / "action.npy", mmap_mode="r")
        recent_clock = np.concatenate([row["clocks"] for row in rowlist])
        self.features["plan"] = plan_signal(plan, recent_clock)
        previous = np.empty_like(plan)
        previous[1:] = plan[:-1]
        previous[recent_clock == 0] = 0
        old_clock = np.concatenate([row["clocks"] for row in self.rows[self.n_recent:]])
        old = np.load(cache / "legacy_action_history.npy", mmap_mode="r")
        self.features["history"] = np.concatenate([history_signal(previous, recent_clock), history_signal(old, old_clock)])
        self.target_cache = {}
        self.feature_cache = {}

    def rows_for(self, ids):
        return [self.rows[int(i)] for i in ids]

    def fold_ids(self, fold):
        return [np.array([i for i in self.fit if (self.rows[i]["fold"] == fold) == condition])
                for condition in (False, True)]

    def queries(self, rows):
        return np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in rows])

    def pad(self, value):
        episode_count = len(self.rows) if len(value) == self.offsets[-1] else self.n_recent
        if len(value) != self.offsets[episode_count]:
            raise ValueError("Incorrect query count")
        result = np.zeros((episode_count, self.n_steps, value.shape[-1]), dtype=np.float32)
        for i, offset in enumerate(self.offsets[:episode_count]):
            result[i, :self.lengths[i]] = value[offset:self.offsets[i + 1]]
        return torch.from_numpy(result)

    def labels(self, weak_empty):
        if weak_empty not in self.target_cache:
            packed = [build_targets(r, weak_empty) for r in self.rows]
            self.target_cache[weak_empty] = tuple(self.pad(np.concatenate(parts)) for parts in zip(*packed, strict=True))
        return self.target_cache[weak_empty]

    def input(self, config, fit, fold):
        key = (config.bank, fold, bool(config.legacy))
        if key in self.feature_cache:
            return self.feature_cache[key]
        transform_specs = {}
        ids = self.queries(fit)
        rng = np.random.default_rng(2309)
        # Thin only the unsupervised fit of the projected basis. All queries train the supervised model.
        subsample = rng.choice(ids, size=min(len(ids), 4096), replace=False)
        for name, reduced in BLOCKS[config.bank]:
            raw = self.features["vlm_last"] if name == "vlm_combined" else self.features[name]
            sample = raw[subsample].astype(np.float32)
            if name == "vlm_combined":
                sample = vlm_combined(sample)
            modalities = [sample] if sample.ndim == 2 else list(sample.transpose(1, 0, 2))
            transform_specs[name] = []
            for block in modalities:
                center = block.mean(axis=0)
                scale = np.maximum(block.std(axis=0), max(float(np.median(block.std(axis=0))) * .10, 1e-5))
                projection = {"center": center, "scale": scale}
                if reduced:
                    standardized = np.clip((block - center) / scale, -7, 7)
                    _, singular, vectors = randomized_svd(standardized, n_components=reduced, n_iter=2,
                                                          n_oversamples=12, random_state=721)
                    projection.update(basis=vectors.T.copy(), basis_scale=np.maximum(singular / len(block) ** .5, .02))
                transform_specs[name].append(projection)
        x = self.pad(flatten_blocks(self.features, config, transform_specs))
        self.feature_cache[key] = (x, transform_specs)
        return x, transform_specs


class DevScore:
    def __init__(self, rows):
        self.negs = [(i, negative_mask(row, 50)) for i, row in enumerate(rows)]
        self.events = []
        self.groups = []
        self.label = np.concatenate([build_targets(r)[0][:, 2] for r in rows])
        self.known = np.concatenate([build_targets(r)[1][:, 2] > 0 for r in rows])
        self.tasks = []
        for i, row in enumerate(rows):
            self.groups.append(layout_key(row))
            clock = np.asarray(row["clocks"])
            available = set()
            for event in row["events"]:
                lead = event["a"] - clock
                found = np.flatnonzero((lead > 0) & (lead <= 50))
                if len(found) and int(found[-1]) not in available:
                    k = int(found[-1])
                    self.events.append((i, k, int(lead[k])))
                    self.tasks.append(TASKS.index(row["task"]))
                    available.add(k)
        self.totals = np.bincount(self.tasks, minlength=len(TASKS))

    def assess(self, scores):
        a50 = [p[:, 2] for p in scores]
        valid_neg = np.array([score[mask].max() for (i, mask), score in zip(self.negs, a50, strict=True) if mask.any()])
        event = np.array([a50[i][k] for i, k, _ in self.events])
        lead = np.array([lead for _, _, lead in self.events])
        measures = []
        early = {}
        for budget in (.05, .10, .15, .20):
            cut = np.quantile(valid_neg, 1 - budget, method="higher")
            found = event > cut
            per_task = np.bincount(self.tasks, weights=found, minlength=len(TASKS))
            per_task = (per_task / np.maximum(self.totals, 1))[self.totals > 0].mean()
            measures.append(.52 * found.mean() + .23 * per_task + .25 * (found & (lead > 10)).mean())
            early[str(budget)] = float(found.mean())
        ap = float(average_precision_score(self.label[self.known], np.concatenate(a50)[self.known]))
        return {"quality": float(.85 * np.mean(measures) + .15 * ap), "ap": ap, "early": early}


@torch.inference_mode()
def predict(model, x, data, ids):
    model.eval()
    scores = []
    for group in np.array_split(ids, ceil(len(ids) / 96)):
        logits, _ = model(x[group], data.phase[group], data.task[group])
        values = logits.sigmoid().numpy()
        scores.extend(v[:data.lengths[i]] for i, v in zip(group, values, strict=True))
    return scores


def train(data, config, fold, seed, epochs, *, all_folds=False):
    fit, dev = (data.fit, None) if all_folds else data.fold_ids(fold)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x, projectors = data.input(config, fit, None if all_folds else fold)
    model = RiskNetwork(config, x.shape[-1])
    y, w = data.labels(config.weak_empty)
    head_weight = torch.tensor([.30, .55, 1., config.state, .12, .30, .50, config.pre])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=.02)

    def train_epochs(ids, legacy_weight, rounds):
        w_fit = w[ids].clone()
        w_fit[ids >= data.n_recent] *= legacy_weight
        pos = (y[ids] * w_fit).sum((0, 1))
        neg = ((1 - y[ids]) * w_fit).sum((0, 1))
        pos_weight = (neg / pos.clamp_min(1)).clamp(1, 12)
        magnitude = (neg + pos * pos_weight) / len(ids)
        loss = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
        for epoch in range(1, rounds + 1):
            model.train()
            order_ids = rng.permutation(len(ids))
            for batch in np.array_split(order_ids, ceil(len(ids) / 64)):
                index = ids[batch]
                values, _ = model(x[index], data.phase[index], data.task[index])
                labels = y[index]
                errors = loss(values, labels)
                if config.focal:
                    errors *= (values.sigmoid() - labels).abs().pow(config.focal)
                obj = ((errors * w_fit[batch]).sum((0, 1)) / magnitude.clamp_min(.001) * head_weight).sum() / len(batch)
                optimizer.zero_grad(set_to_none=True)
                obj.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 4.)
                optimizer.step()
            yield epoch

    if config.legacy or config.legacy_pretrain:
        if config.bank != "history":
            raise ValueError("Legacy episodes provide only executed action history")
        known = {layout_key(data.rows[i]) for i in fit}
        additional = np.array([i for i in data.legacy if layout_key(data.rows[i]) in known and
                               (not config.legacy_reviewed or data.rows[i]["status"] == "labeled")])
        if config.legacy_pretrain:
            for _ in train_epochs(additional, 1., config.legacy_pretrain):
                pass
            optimizer.state.clear()
        if config.legacy:
            fit = np.r_[fit, additional]

    key, best, history = None, None, []
    scoring = None if all_folds else DevScore(data.rows_for(dev))
    for epoch in train_epochs(fit, config.legacy, epochs):
        if scoring:
            record = scoring.assess(predict(model, x, data, dev))
            history.append({"epoch": epoch, **record})
            if key is None or record["quality"] > key:
                key = record["quality"]
                best = {k: t.detach().clone() for k, t in model.state_dict().items()}
    if best is not None:
        model.load_state_dict(best)
    return model, x, projectors, history


def settings():
    initial = [
        REFERENCE,
        Setting("plan", arch="gru", pre=0.),
        Setting("history", arch="gru"),
        Setting("history", arch="gru", legacy=.55),
        Setting("safe"),
        Setting("safe_mean"),
        Setting("safe_slots", arch="gru"),
        Setting("safe_slots", arch="gru", pre=0., state=0.),
        Setting("safe_slots", arch="mlp"),
        Setting("vlm", width=64),
        Setting("vlm_dual", width=64),
        Setting("vlm_mid", width=64),
        Setting("vlm_both", width=64),
        Setting("vlm_dual", arch="mlp", width=48),
        Setting("fusion", arch="gru", width=72),
        Setting("fusion_slots", arch="gru", width=72),
        Setting("fusion_slots", arch="gru", width=72, focal=1., pre=.5),
        Setting("fusion_slots", arch="gru", width=72, weak_empty=.08),
    ]
    return initial


def midpoint(rows, scores):
    # The threshold calibration procedure measures probability of any high negative window per episode.
    return {head: {str(budget): threshold(rows, [s[:, HEADS.index(head)] for s in scores], horizon, budget)
                   for budget in CAL_BUDGETS} for head, horizon in (("a25", 25), ("a50", 50))}


def report_group(rows, scores, cutoffs, head):
    index = HEADS.index(head)
    horizon = 25 if head == "a25" else 50
    return {key: evaluate(rows, [p[:, index] for p in scores], horizon, point["value"])[0]
            for key, point in cutoffs[head].items()}


def fit_clock(rows):
    totals = np.zeros((len(TASKS), 25, len(HEADS)))
    positives = np.zeros_like(totals)
    for row in rows:
        label, weight = build_targets(row)
        idx = TASKS.index(row["task"])
        totals[idx, :len(label)] += weight
        positives[idx, :len(label)] += label * weight
    level = positives.sum((0, 1)) / np.maximum(1, totals.sum((0, 1)))
    return ((positives + 6. * level) / (totals + 6.)).astype(np.float32)


def grouped_results(rows, scores, cuts):
    groups = {"all": list(range(len(rows))),
              "confirmed": [i for i, row in enumerate(rows) if row["status"] == "labeled"],
              "prior_blind": [i for i, row in enumerate(rows) if row.get("prior_blind")]}
    groups.update({task: [i for i, row in enumerate(rows) if row["task"] == task] for task in TASKS})
    output = {}
    for name, subset in groups.items():
        if subset:
            member_rows = [rows[i] for i in subset]
            score = [scores[i] for i in subset]
            output[name] = {"ranking": ranking_metrics(member_rows, [v[:, :5] for v in score]),
                            "a25": report_group(member_rows, score, cuts, "a25"),
                            "a50": report_group(member_rows, score, cuts, "a50")}
    return output


def save_model(path, config, projectors, models, cuts):
    transforms = {name: [{k: torch.from_numpy(v) for k, v in spec.items()} for spec in specifications]
                  for name, specifications in projectors.items()}
    torch.save({"schema": "rd-ab-probe-v2", "config": asdict(config), "heads": HEADS, "tasks": TASKS,
                "transforms": transforms, "models": [model.state_dict() for model in models], "thresholds": cuts}, path)


def blend(values):
    return [np.asarray(members).mean(axis=0) for members in zip(*values, strict=True)]


def log_scores(path, rows, scores):
    with gzip.open(path, "wt") as dest:
        for row, score in zip(rows, scores, strict=True):
            fields = {key: row[key] for key in ("id", "task", "fold", "status", "success", "events", "clocks", "steps")}
            dest.write(json.dumps(fields | {"scores": dict(zip(HEADS, score.T.tolist(), strict=True))}, ensure_ascii=False) + "\n")


def main(args):
    torch.set_num_threads(args.threads)
    data = Dataset(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    registry = {}
    leaderboard = {}
    internal = {}
    dev_ids = {}
    oof = {}
    def run(setting, fold, epochs):
        key = setting.name
        registry[key] = setting
        output = leaderboard.setdefault(key, {})
        _, dev = data.fold_ids(fold)
        dev_ids[fold] = dev
        model, x, _, trace = train(data, setting, fold, SEEDS[0], epochs)
        record = max(trace, key=lambda row: row["quality"])
        output[str(fold)] = {"best": record, "curve": trace}
        oof[key, fold] = predict(model, x, data, dev)
        print(f"{key} / fold{fold}: {record['quality']:.4f} AP={record['ap']:.4f} @ {record['epoch']}", flush=True)
        write_json(args.out / "search.json", leaderboard)

    for setting in settings():
        run(setting, 0, args.screen_epochs)
    families = {"safe": lambda c: c.bank.startswith("safe"),
                "vlm": lambda c: c.bank.startswith("vlm"),
                "fusion": lambda c: c.bank.startswith("fusion"),
                "history": lambda c: c.bank == "history"}
    ordered = sorted(leaderboard, key=lambda name: leaderboard[name]["0"]["best"]["quality"], reverse=True)
    finalists = set(ordered[:5]) | {REFERENCE.name, Setting("plan", arch="gru", pre=0.).name}
    for family, match in families.items():
        hits = [name for name in ordered if match(registry[name])]
        finalists.update(hits[:2] if family == "history" else hits[:1])
    for name in sorted(finalists):
        for fold in (1, 2):
            run(registry[name], fold, args.screen_epochs)
    # Second pass refines the highest-scoring latent routes, still within the iteration pool.
    def quality(name):
        return np.mean([x["best"]["quality"] for x in leaderboard[name].values()])

    initial_top = sorted(finalists, key=quality, reverse=True)[:args.refine_top]
    for name in initial_top:
        original = registry[name]
        variants = [replace(original, dropout=.27, lr=.0007),
                    replace(original, width=32, dropout=.24, lr=.0023),
                    replace(original, pre=.65 if original.pre <= .25 else 0., focal=.7)]
        for setting in variants:
            if setting.name in finalists:
                continue
            for fold in (0, 1, 2):
                run(setting, fold, args.refine_epochs)
            finalists.add(setting.name)
    ordered = sorted(finalists, key=quality, reverse=True)
    categories = {category: next(name for name in ordered if match(registry[name])) for category, match in families.items()}
    selected = ordered[0]
    compare = list(dict.fromkeys([selected, REFERENCE.name, Setting("plan", arch="gru", pre=0.).name,
                                  *categories.values(), Setting("history", arch="gru", legacy=.55).name,
                                  Setting("history", arch="gru").name]))
    internal = {
        "selected": selected, "per_family": categories, "comparison": compare,
        "ordered": [(name, float(quality(name))) for name in ordered],
        "fold_groups": {str(fold): len({layout_key(data.rows[i]) for i in ids}) for fold, ids in dev_ids.items()},
        "fit_episodes": len(data.fit), "calibration_episodes": len(data.calibration),
        "validation_episodes": len(data.validation), "legacy_available_after_calibration_exclusion": len(data.legacy),
    }
    write_json(args.out / "frozen_selection.json", internal)
    for name in compare:
        rows = sum((data.rows_for(dev_ids[fold]) for fold in (0, 1, 2)), [])
        scores = sum((oof[name, fold] for fold in (0, 1, 2)), [])
        log_scores(args.out / f"oof-{name}.jsonl.gz", rows, scores)
    print(f"Frozen before validation: {selected}", flush=True)
    cal_rows = data.rows_for(data.calibration)
    test_rows = data.rows_for(data.validation)
    all_result = {}
    final_predictions = {}
    for name in compare:
        config = registry[name]
        epochs = int(np.median([x["best"]["epoch"] for x in leaderboard[name].values()]))
        epochs = max(3, epochs)
        members, cal_values, test_values = [], [], []
        for seed in SEEDS[:args.members]:
            model, x, transforms, _ = train(data, config, 0, seed, epochs, all_folds=True)
            cal_values.append(predict(model, x, data, data.calibration))
            test_values.append(predict(model, x, data, data.validation))
            members.append(model)
        cal_scores, test_scores = blend(cal_values), blend(test_values)
        cuts = midpoint(cal_rows, cal_scores)
        path = args.out / f"{name}.pt"
        save_model(path, config, transforms, members, cuts)
        final_predictions[name] = test_scores
        all_result[name] = {"config": asdict(config), "sha256": sha256(path.read_bytes()).hexdigest(),
                            "epochs": epochs, "calibration": cuts, "validation": grouped_results(test_rows, test_scores, cuts)}
        if name == selected:
            log_scores(args.out / "selected-calibration.jsonl.gz", cal_rows, cal_scores)
        log_scores(args.out / f"val-{name}.jsonl.gz", test_rows, test_scores)
        print(f"Measured {name}", flush=True)
    clock = fit_clock(data.rows_for(data.fit))
    cal = [clock[TASKS.index(r["task"]), :len(r["clocks"])] for r in cal_rows]
    test = [clock[TASKS.index(r["task"]), :len(r["clocks"])] for r in test_rows]
    cut = midpoint(cal_rows, cal)
    all_result["clock"] = {"calibration": cut, "validation": grouped_results(test_rows, test, cut)}
    final_predictions["clock"] = test
    intervals = {}
    for group, ids in {"all": range(len(test_rows)), "confirmed": [i for i,r in enumerate(test_rows) if r["status"] == "labeled"]}.items():
        partial = [test_rows[i] for i in ids]
        def match(name):
            cut = all_result[name]["calibration"]["a50"]["0.1"]["value"]
            return evaluate(partial, [final_predictions[name][i][:, 2] for i in ids], 50, cut)[1]
        first = match(selected)
        for name in (REFERENCE.name, "clock"):
            intervals[f"{group}/{selected}-minus-{name}"] = paired_recall(partial, first, match(name))
    assignments = {"fit": sorted({layout_key(data.rows[i]) for i in data.fit}),
                   "calibration": sorted({layout_key(data.rows[i]) for i in data.calibration}),
                   "validation": sorted({layout_key(data.rows[i]) for i in data.validation})}
    write_json(args.out / "assignment.json", assignments)
    write_json(args.out / "results.json", {"selection": internal,
               "annotation_sha256": data.manifest["annotation_sha256"],
               "legacy_annotation_sha256": data.manifest["legacy_annotation_sha256"],
               "validation_prior_unseen_layouts": data.manifest["prior_closed_loop_layouts_in_validation"],
               "results": all_result, "early_recall_difference_ci95": intervals})
    print("Holdout passed into reporting after selection freeze.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--screen-epochs", type=int, default=8)
    parser.add_argument("--refine-epochs", type=int, default=10)
    parser.add_argument("--refine-top", type=int, default=3)
    parser.add_argument("--members", type=int, choices=range(1, 4), default=3)
    main(parser.parse_args())

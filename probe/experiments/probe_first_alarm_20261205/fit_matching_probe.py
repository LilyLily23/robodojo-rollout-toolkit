"""Fit matched reference probes without borrowing the current layout's examples."""
import argparse
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

from benchmark import (ROOT, evaluate, file_sha256, first_flags, load_development, load_evaluation,
                       read_json, thresholds, write_json)
from fit_score_fusion import best_cut

TASKS = ("build_tower", "fold_clothes", "make_kong", "pour_liquid_into_cup", "put_bottles_into_dustbin", "stack_bowls")
VIEW_WEIGHTS = {
    "mixed": (1., 1., 1., .65),
    "visual": (1., 1.15, .20, .35),
    "expert": (.30, .45, 1.10, 1.),
}
VIEWS = ("early", "late", "expert", "proprio")
KS = (8, 24, 48)
PHASE_PENALTIES = (.10, .30)
MAX_NEIGHBORS = max(KS)


@dataclass(frozen=True)
class Design:
    family: str
    phase_penalty: float
    neighbors: int
    onset_boost: float
    interval_boost: float


def ids_task(ids):
    return np.array([TASKS.index(case.split("_", 1)[1].rsplit("_", 2)[0]) for case in ids])


def pool(cohort, split, keep=None, targets=True):
    with np.load(ROOT / f"layers/{split}.npz", allow_pickle=False) as data:
        if cohort.ids != data["ids"].tolist() or not np.array_equal(data["steps"], cohort.steps):
            raise ValueError("Layer cache mismatch")
        views = {name: data[name] for name in VIEWS if name != "proprio"}
    views["proprio"] = cohort.features["proprio"]
    valid = cohort.valid & keep[:, None] if keep is not None else cohort.valid
    e, time = np.nonzero(valid)
    output = {
        "views": {name: values[valid] for name, values in views.items()},
        "steps": cohort.steps[valid], "locations": (e, time), "task": ids_task(cohort.ids)[e],
        "shape": cohort.steps.shape,
    }
    if targets:
        masks = cohort.masks()
        confidence = np.select((cohort.status == "labeled", cohort.status == "automatic"), (1., .72), default=.35)
        confidence = np.where(cohort.has_a | (cohort.status == "labeled"), confidence,
                              np.where(cohort.status == "automatic", .18, 0.))
        output["labels"] = np.stack((masks["near"][valid], masks["active"][valid]), axis=-1).astype(np.float32)
        output["weights"] = confidence[e].astype(np.float32)
    return output


def view_fit(train):
    bank = {}
    for name, values in train["views"].items():
        sufficient = train["weights"] > 0
        if name == "proprio":
            sufficient &= train["steps"] > 0
        valid = values[sufficient]
        center, spread = valid.mean(0), valid.std(0).clip(.0001)
        normalized = ((valid - center) / spread).clip(-7, 7)
        _, fitted_scale, basis = randomized_svd(
            normalized, n_components=min(48, normalized.shape[1]), n_iter=3, random_state=51231,
        )
        # Partial whitening avoids promoting every small direction to unit variance.
        axis = ((fitted_scale / np.sqrt(len(valid))).clip(.08) ** .50).astype(np.float32)
        bank[name] = (center, spread, basis.T.copy(), axis)
    return bank


def project(data, bank):
    engine = []
    for name in VIEWS:
        center, spread, basis, axis = bank[name]
        values = ((data["views"][name] - center) / spread).clip(-7, 7)
        reduced = (values @ basis) / axis
        if name == "proprio":
            reduced[data["steps"] == 0] = 0
        norms = np.linalg.norm(reduced, axis=1, keepdims=True).clip(.001)
        engine.append(reduced / norms)
    return engine


def distance_bank(train, eval_data, x, y):
    keep = train["weights"] > 0
    out = {}
    for group in range(len(TASKS)):
        take = np.flatnonzero((train["task"] == group) & keep)
        probes = np.flatnonzero(eval_data["task"] == group)
        if not len(probes):
            continue
        if len(take) < MAX_NEIGHBORS:
            raise ValueError("Insufficient same-task reference evidence for the requested neighbor count")
        times = (np.abs(eval_data["steps"][probes, None] - train["steps"][None, take]) / 200.).clip(0, 4).astype(np.float32)
        distances = [1. - a[probes] @ b[take].T for a, b in zip(y, x, strict=True)]
        out[group] = (take, probes, times, distances)
    return out


def compute_predictions(train, eval_data, bank):
    x, y = project(train, bank), project(eval_data, bank)
    combined = {(family, phase, count): np.zeros((len(eval_data["steps"]), 2), dtype=np.float32)
                for family, phase, count in product(VIEW_WEIGHTS, PHASE_PENALTIES, KS)}
    for take, probes, times, distances in distance_bank(train, eval_data, x, y).values():
        for family, weights in VIEW_WEIGHTS.items():
            base = sum(weight * d for weight, d in zip(weights, distances, strict=True)) / sum(weights)
            for phase in PHASE_PENALTIES:
                total = base + phase * times
                top = np.argpartition(total, MAX_NEIGHBORS - 1, axis=1)[:, :MAX_NEIGHBORS]
                distances_top = np.take_along_axis(total, top, axis=1)
                order = np.argsort(distances_top, axis=1)
                top = np.take_along_axis(top, order, axis=1)
                value = np.take_along_axis(distances_top, order, axis=1)
                index = take[top]
                mass = np.exp(-4. * (value - value[:, :1])) * train["weights"][index]
                numer = np.cumsum(mass[..., None] * train["labels"][index], axis=1)
                denom = mass.cumsum(axis=1)
                prior = np.array([.14, .23], dtype=np.float32)
                for k in KS:
                    combined[family, phase, k][probes] = (numer[:, k - 1] + 1.5 * prior) / (denom[:, k - 1, None] + 1.5)
    result = {}
    for name, values in combined.items():
        packed = np.zeros((*eval_data["shape"], 2), dtype=np.float32)
        packed[eval_data["locations"]] = values
        result[name] = packed
    return result


def combine(signature, scores, design):
    margins = signature[:, :, 2:] - thresholds()[2:]
    onset = margins[:, :, 0] + design.onset_boost * (scores[:, :, 0] - .28)
    interval = margins[:, :, 1] + design.interval_boost * (scores[:, :, 1] - .40)
    if design.onset_boost < 0:
        onset = scores[:, :, 0] - .28
    if design.interval_boost < 0:
        interval = scores[:, :, 1] - .40
    return np.maximum(onset, interval)


def crossfit(fit, storage):
    result = {}
    for fold in sorted(set(fit.fold)):
        training = pool(fit, "fit", fit.fold != fold)
        validation = pool(fit, "fit", fit.fold == fold, targets=False)
        predictions = compute_predictions(training, validation, view_fit(training))
        for key, value in predictions.items():
            if key not in result:
                result[key] = np.zeros_like(value)
            result[key][fit.fold == fold] = value[fit.fold == fold]
        print(f"Fit fold {fold} completed for {sum(fit.fold == fold)} episodes", flush=True)
    np.savez_compressed(storage, **{f"{family}/{phase}/{k}": value for (family, phase, k), value in result.items()})
    return result


def freeze():
    fit, cal = (load_development(split, features=True) for split in ("fit", "calibration"))
    fit_masks, cal_masks = fit.masks(), cal.masks()
    fit_reference, cal_reference = [
        evaluate(first_flags((data.base[:, :, 2:] > thresholds()[2:] + 1e-6).any(-1), data.valid), data)
        for data in (fit, cal)
    ]
    oof = crossfit(fit, ROOT / "matching_oof.npz")
    training = pool(fit, "fit")
    cal_data = pool(cal, "calibration", targets=False)
    cal_candidates = compute_predictions(training, cal_data, view_fit(training))

    selected = {}
    for key, local in oof.items():
        for onset, interval in product((0., .24, .48, .75, -1.), (0., .20, .42, .66, -1.)):
            if not onset and not interval or (onset < 0) != (interval < 0):
                continue
            design = Design(*key, onset, interval)
            score = combine(fit.base, local, design)
            name = "同阶段近邻独立探针" if onset < 0 else "同阶段近邻辅助探针"
            cut, counts, ranking = best_cut(score, fit, fit_masks, (.58, .42), fit_reference)
            if name not in selected or ranking > selected[name][0]:
                selected[name] = ranking, design, cut, counts.tolist()
    results = {}
    cal_scores = {}
    for name, (_, shape, cut, fit_counts) in selected.items():
        key = shape.family, shape.phase_penalty, shape.neighbors
        score = combine(cal.base, cal_candidates[key], shape)
        threshold, _, _ = best_cut(score, cal, cal_masks, (.58, .42), cal_reference)
        metrics = evaluate(first_flags(score > threshold, cal.valid), cal, cal_masks)
        results[name] = {"shape": asdict(shape), "cutoff": threshold, "oof_cutoff": cut,
                         "oof_counts": fit_counts, "calibration": metrics}
        cal_scores[name] = score
        print(name, metrics, flush=True)
    np.savez_compressed(ROOT / "matching_calibration_scores.npz", **cal_scores)
    write_json(ROOT / "frozen_matching.json", {
        "evaluation_seen": False, "layout_group_folds": [int(np.count_nonzero(fit.fold == x)) for x in sorted(set(fit.fold))],
        "layer_fit_sha256": file_sha256(ROOT / "layers/fit.npz"),
        "matching_oof_sha256": file_sha256(ROOT / "matching_oof.npz"),
        "candidates": results,
    })


def score_frozen():
    from benchmark import evaluate

    fit = load_development("fit", features=True)
    target, _ = load_evaluation(features=True)
    reference, evaluation = pool(fit, "fit"), pool(target, "evaluation", targets=False)
    candidate = read_json(ROOT / "frozen_matching.json")["candidates"]
    scores = compute_predictions(reference, evaluation, view_fit(reference))
    out = {}
    for name, config in candidate.items():
        design = Design(**config["shape"])
        key = design.family, design.phase_penalty, design.neighbors
        value = combine(target.base, scores[key], design)
        out[name] = value
        print(name, evaluate(first_flags(value > config["cutoff"], target.valid), target), flush=True)
    np.savez_compressed(ROOT / "matching_evaluation_scores.npz", **out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "evaluate"))
    parser.add_argument("--threads", type=int, default=10)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        (freeze if args.operation == "freeze" else score_frozen)()


if __name__ == "__main__":
    main()

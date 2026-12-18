"""Fit causal state and near-onset directions from task/phase-matched pairs."""
import argparse
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from benchmark import (ROOT, evaluate, first_flags, load_development, load_evaluation, read_json, thresholds, write_json)
from fit_matching_probe import ids_task, pool, project, view_fit, VIEWS
from fit_score_fusion import best_cut

VIEW_FAMILIES = {
    "visual": (1., 1., 0., 0.),
    "expert": (0., 0., 1., .70),
    "mixed": (1., 1., .85, .65),
}
PHASES = (50, 125, 200)
PENALTIES = (.25, 1.25)


@dataclass(frozen=True)
class Setting:
    family: str
    phase_width: int
    regularization: float


def observation_folds(cohort, split, use, weak):
    data = pool(cohort, split, use)
    i = data["locations"][0]
    have_a = cohort.has_a[i]
    determined = (cohort.status[i] == "labeled") | have_a
    normal = ~data["labels"].astype(bool).any(axis=-1)
    known = data["weights"] > 0
    eligible = cohort.masks()["outside"][data["locations"]]
    if not weak:
        known &= determined
    data["case"] = i
    data["normal"] = normal & known & eligible
    return data


def transform(data, views, family):
    return np.concatenate([weight * value for weight, value in zip(VIEW_FAMILIES[family], views, strict=True) if weight],
                          axis=1)


def pairs(data, channel, phase_width, rng, repeats=6):
    positive = np.flatnonzero((data["labels"][:, channel] > 0) & (data["weights"] > 0))
    normal = np.flatnonzero(data["normal"])
    pos, neg, mass = [], [], []
    for task in np.unique(data["task"]):
        pos_by_task = positive[data["task"][positive] == task]
        normal_by_task = normal[data["task"][normal] == task]
        for index in pos_by_task:
            near = (np.abs(data["steps"][normal_by_task] - data["steps"][index]) <= phase_width)
            distinct = (data["case"][normal_by_task] != data["case"][index])
            select = normal_by_task[near & distinct]
            if not len(select):
                continue
            pair = rng.choice(select, size=min(len(select), repeats), replace=False)
            pos.extend([index] * len(pair))
            neg.extend(pair.tolist())
            mass.extend((data["weights"][index] * data["weights"][pair]).tolist())
    p, n = np.asarray(pos, dtype=int), np.asarray(neg, dtype=int)
    if p.size == 0:
        raise ValueError("No matched opposite-phase examples")
    return p, n, np.asarray(mass, dtype=np.float32)


def fit_directions(data, features, setting):
    reg = setting.regularization
    rng = np.random.default_rng(72631)
    coefficients = []
    for channel in range(2):
        p, n, weight = pairs(data, channel, setting.phase_width, rng)
        delta = features[p] - features[n]
        x = np.concatenate((delta, -delta), axis=0)
        y = np.r_[np.ones(len(delta), dtype=bool), np.zeros(len(delta), dtype=bool)]
        model = LogisticRegression(C=reg, solver="liblinear", fit_intercept=False, random_state=84)
        model.fit(x, y, sample_weight=np.tile(weight, 2))
        coef = model.coef_[0].astype(np.float32)
        denom = np.linalg.norm(coef)
        coefficients.append(coef / max(denom, 1e-4))
    return np.stack(coefficients, axis=-1)


def normal_reference(data, points):
    bins = np.searchsorted([150, 300, 450, 650, 850], data["steps"], side="right")
    count = 6
    output = np.zeros((len(np.unique(data["task"])), count, points.shape[-1]), dtype=np.float32)
    for task in np.unique(data["task"]):
        known = (data["task"] == task) & data["normal"]
        weights = data["weights"][known]
        prior = (points[known] * weights[:, None]).sum(axis=0) / max(weights.sum(), .01)
        for i in range(count):
            select = known & (bins == i)
            mass = data["weights"][select]
            output[task, i] = ((points[select] * mass[:, None]).sum(axis=0) + 12 * prior) / (12 + mass.sum())
    return output


def apply_directions(data, features, coef, normal, scale):
    bins = np.searchsorted([150, 300, 450, 650, 850], data["steps"], side="right")
    values = (features @ coef - normal[data["task"], bins]) / scale
    output = np.zeros((*data["shape"], 2), dtype=np.float32)
    output[data["locations"]] = values
    return output


def fit_readout(train, fit_views, setting):
    coef = fit_directions(train, fit_views, setting)
    points = fit_views @ coef
    normal = normal_reference(train, points)
    scales = points[train["weights"] > 0].std(axis=0).clip(.02)
    return coef, normal, scales


def combine(base, reading, weight):
    margins = base[:, :, 2:] - thresholds()[2:]
    if weight == 0:
        return (reading - np.array([.35, .20])).max(axis=-1)
    return (margins + weight * np.clip(reading - np.array([.38, .30]), -5, 5)).max(axis=-1)


def freeze():
    fit, cal = (load_development(split, features=True) for split in ("fit", "calibration"))
    fit_m, cal_m = fit.masks(), cal.masks()
    fit_base, cal_base = [
        evaluate(first_flags((cohort.base[:, :, 2:] > thresholds()[2:] + 1e-6).any(-1), cohort.valid), cohort)
        for cohort in (fit, cal)
    ]
    roster = [Setting(*p) for p in product(VIEW_FAMILIES, PHASES, PENALTIES)]
    oof = {setting: np.zeros((*fit.steps.shape, 2), dtype=np.float32) for setting in roster}
    diagnostics = {}
    for fold in sorted(set(fit.fold)):
        tr = observation_folds(fit, "fit", fit.fold != fold, weak=False)
        va = observation_folds(fit, "fit", fit.fold == fold, weak=False)
        bank = view_fit(tr)
        x, y = project(tr, bank), project(va, bank)
        for setting in roster:
            a, b = (transform(source, views, setting.family) for source, views in ((tr, x), (va, y)))
            coef, normal, scale = fit_readout(tr, a, setting)
            projected = apply_directions(va, b, coef, normal, scale)
            oof[setting][fit.fold == fold] = projected[fit.fold == fold]
            # Diagnostic within the matched rows. This is distinct from the episode-level headline.
            if setting.phase_width == 125 and setting.regularization == .25:
                paired_auc = []
                auc_matrix = []
                for label in (0, 1):
                    p, n, weights = pairs(va, label, 125, np.random.default_rng(319))
                    values = projected[va["locations"]]
                    hit = .5 + .5 * np.sign(values[p] - values[n])
                    auc_matrix.append(np.average(hit, weights=weights, axis=0).tolist())
                    whole = np.concatenate((p, n))
                    paired_auc.append(float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], values[whole, label],
                                                          sample_weight=np.tile(weights, 2))))
                diagnostics[f"{setting.family}/fold-{fold}"] = {
                    "paired_order_fraction_by_label_and_head": auc_matrix, "separate_matched_auc": paired_auc,
                }
        print(f"Matched readouts fold {fold}: completed {len(roster)} configurations", flush=True)

    ranked = {}
    for recipe, readings in oof.items():
        for weight in (0., .045, .085, .15, .22):
            name = "同阶段正负配对独立探针" if not weight else "同阶段正负配对辅助探针"
            values = combine(fit.base, readings, weight)
            cut, counts, quality = best_cut(values, fit, fit_m, (.60, .40), fit_base)
            if name not in ranked or quality > ranked[name][0]:
                ranked[name] = quality, recipe, weight, cut, counts.tolist()
    tr = observation_folds(fit, "fit", None, weak=False)
    va = pool(cal, "calibration", targets=False)
    bank = view_fit(tr)
    x, y = project(tr, bank), project(va, bank)
    saved = {}
    scores = {}
    coords = {}
    for name, (_, setting, weight, fit_cut, fit_counts) in ranked.items():
        a, b = (transform(source, views, setting.family) for source, views in ((tr, x), (va, y)))
        coef, normal, scale = fit_readout(tr, a, setting)
        output = combine(cal.base, apply_directions(va, b, coef, normal, scale), weight)
        cut, _, _ = best_cut(output, cal, cal_m, (.60, .40), cal_base)
        saved[name] = {
            "shape": asdict(setting), "weight": weight, "cutoff": cut,
            "oof_cutoff": fit_cut, "oof_counts": fit_counts,
            "calibration": evaluate(first_flags(output > cut, cal.valid), cal, cal_m),
        }
        scores[name] = output
        coords.update({f"{name}/{key}": value for key, value in zip(("coef", "normal", "score_scale"),
                                                                   (coef, normal, scale), strict=True)})
        print(name, saved[name]["calibration"], flush=True)
    coords.update({f"{name}/{i}": value for name, parts in bank.items() for i, value in enumerate(parts)})
    np.savez_compressed(ROOT / "paired_model.npz", **coords)
    np.savez_compressed(ROOT / "paired_calibration_scores.npz", **scores)
    write_json(ROOT / "paired_development_diagnostics.json", {
        "protocol": "Independent layout-fold matched pairs within task; results are developmental diagnostics.",
        "row_definition": ["near", "active"], "column_definition": ["near head", "active head"],
        "diagnostics": diagnostics,
    })
    write_json(ROOT / "frozen_paired.json", {"evaluation_seen": False, "candidates": saved})


def score_frozen():
    target, _ = load_evaluation(features=True)
    va = pool(target, "evaluation", targets=False)
    registry = ROOT / "frozen_paired.json"
    out = {}
    with np.load(ROOT / "paired_model.npz", allow_pickle=False) as archive:
        bank = {key: tuple(archive[f"{key}/{i}"] for i in range(4)) for key in VIEWS}
        views = project(va, bank)
        for name, row in read_json(registry)["candidates"].items():
            definition = Setting(**row["shape"])
            features = transform(va, views, definition.family)
            args = [archive[f"{name}/{key}"] for key in ("coef", "normal", "score_scale")]
            out[name] = combine(target.base, apply_directions(va, features, *args), row["weight"])
    np.savez_compressed(ROOT / "paired_evaluation_scores.npz", **out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        (freeze if args.action == "freeze" else score_frozen)()


if __name__ == "__main__":
    main()

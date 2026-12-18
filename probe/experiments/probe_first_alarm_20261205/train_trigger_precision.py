"""Train branch-specific precision at plausible first-alarm queries."""
import itertools
from dataclasses import asdict, dataclass

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_calibration import published
from benchmark import (ROOT, evaluate, file_sha256, first_flags, load_development,
                       threshold_curve, thresholds, write_json)
from fit_context_thresholds import coordinates

FEATURE_VIEWS = ("score_logistic", "score_tree", "hidden_logistic")


def observations(cohort, view, projections=None):
    margins = cohort.base - thresholds()
    before = np.concatenate((margins[:, :1], margins[:, :-1]), axis=1)
    last_gap = np.diff(cohort.steps, axis=1, prepend=cohort.steps[:, :1])
    groups, _ = coordinates(cohort)
    step = (np.maximum(cohort.steps, 0) / 500.)[..., None]
    task = np.eye(6)[groups, None]
    task = np.broadcast_to(task, (*cohort.steps.shape, 6))
    past_max = np.concatenate((margins[:, :1], np.maximum.accumulate(margins[:, :-1], axis=1)), axis=1)
    # Past changes and branch agreement are available before executing the current plan.
    base = [margins, before, margins - before, np.minimum(margins[..., :2], margins[..., 2:]),
            margins - past_max, step, step ** 2, task, (np.maximum(last_gap, 0) / 50.)[..., None]]
    fit = projections is None
    if view == "hidden_logistic":
        projections = {} if fit else projections
        for key, width in (("vision", 12), ("ae", 12), ("proprio", 10)):
            queries = cohort.features[key]
            dims = (*queries.shape[:2], width)
            selected = queries[cohort.valid]
            if fit:
                scaler = StandardScaler().fit(selected)
                reduce = PCA(n_components=width, svd_solver="randomized", random_state=602).fit(scaler.transform(selected))
                projections[key] = (scaler, reduce)
            scaler, reduce = projections[key]
            value = np.zeros(dims, dtype=np.float32)
            value[cohort.valid] = reduce.transform(scaler.transform(selected))
            base.append(value)
    return np.concatenate(base, axis=-1), projections


def make_model(view):
    if view == "score_tree":
        return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=11, max_depth=4,
                                              min_samples_leaf=30, learning_rate=.07,
                                              l2_regularization=6., random_state=140)
    return LogisticRegression(C=.25, solver="lbfgs", max_iter=150)


def fit_models(cohort, view):
    x, projections = observations(cohort, view)
    targets = cohort.masks()
    margin = cohort.base - thresholds()
    plausible = ((margin[..., :2] > -.12).any(-1) | (margin[..., 2:] > -.18).any(-1)) & cohort.valid
    weight = np.where(published(cohort) > 0, 1.6, 1.)
    trust = np.select((cohort.status == "labeled", cohort.status == "automatic"), (1., .75), default=.4)
    trust = np.where(cohort.has_a | (cohort.status == "labeled"), trust, np.where(cohort.status == "automatic", .32, 0.))
    weight = weight * trust[:, None] / np.sqrt(np.maximum(1, plausible.sum(axis=1))[:, None])
    selected = plausible & (weight > 0)
    scaler = StandardScaler().fit(x[selected])
    matrix = scaler.transform(x[selected])
    classifiers = {}
    for name in ("near", "combined"):
        model = make_model(view)
        model.fit(matrix, targets[name][selected], sample_weight=weight[selected])
        classifiers[name] = model
    return {"view": view, "projection": projections, "scale": scaler, "classifiers": classifiers}


def predict(cohort, model):
    p, _ = observations(cohort, model["view"], model["projection"])
    records = model["scale"].transform(p.reshape(-1, p.shape[-1]))
    channels = [learner.predict_proba(records)[:, 1].reshape(cohort.steps.shape)
                for learner in model["classifiers"].values()]
    return np.stack(channels, axis=-1)


def subset(cohort, keep):
    mask = np.flatnonzero(keep)
    return type(cohort)([cohort.ids[i] for i in mask], cohort.steps[mask], cohort.base[mask],
                        [cohort.events[i] for i in mask], cohort.status[mask], cohort.success[mask],
                        cohort.fold[mask], {k: v[mask] for k, v in cohort.features.items()},
                        [cohort.names[i] for i in mask])


@dataclass(frozen=True)
class Policy:
    view: str
    risk_mode: str
    onset_penalty: float
    active_penalty: float
    active_v3: float
    onset_protect: float
    branch_bias: float

    def score(self, data, likelihood):
        v4, v3, lit_near, lit_active = (data.base - thresholds()).transpose(2, 0, 1)
        p_near, p_combined = likelihood.transpose(2, 0, 1)
        active = self.active_v3 * v3 + (1. - self.active_v3) * lit_active
        if self.risk_mode == "one_sided":
            # Suppress an unsupported near-threshold crossing. Strong onset remains decisive.
            onset = lit_near - self.onset_penalty * np.maximum(.42 - p_near, 0.)
            active -= self.active_penalty * np.maximum(.58 - p_combined, 0.)
        else:
            onset = lit_near + self.onset_penalty * (p_near - .42)
            active += self.active_penalty * (p_combined - .58)
        guarded = lit_near - self.onset_protect
        return np.maximum(np.maximum(onset, guarded), active + self.branch_bias)


PREFERENCES = {"首报可信度起点优先": (.70, .30), "首报可信度合计优先": (.35, .65),
               "首报可信度抗误报": (.52, .48)}


def best(signal, labels, baseline, preference, cap):
    cuts, counts = threshold_curve(signal, labels)
    ids = np.flatnonzero(counts[:, 2] <= cap)
    votes = counts[ids]
    near, combined, outside = votes.T
    utility = preference[0] * near + preference[1] * combined
    shortfall = np.maximum(baseline["near"] - near, 0) + np.maximum(baseline["combined"] - combined, 0)
    objectives = (utility - .08 * outside - .13 * shortfall, -outside, near, combined)
    j = np.lexsort(tuple(reversed(objectives)))[-1]
    return (tuple(k[j] for k in objectives), float(cuts[ids[j]]), votes[j].tolist())


def freeze():
    fit, cal = (load_development(s, features=True) for s in ("fit", "calibration"))
    upstream = {name: evaluate(first_flags(published(c) > 0, c.valid), c) for name, c in (("fit", fit), ("cal", cal))}
    oof, cal_scores, models = {}, {}, {}
    for view in FEATURE_VIEWS:
        output = np.zeros((*fit.steps.shape, 2), dtype=np.float32)
        for fold in sorted(set(fit.fold)):
            held = fit.fold == fold
            model = fit_models(subset(fit, ~held), view)
            output[held] = predict(subset(fit, held), model)
        oof[view] = output
        models[view] = fit_models(fit, view)
        cal_scores[view] = predict(cal, models[view])
        print(f"{view}: conditionally trained on layout-separated proposals", flush=True)
    fit_masks, cal_masks = fit.masks(), cal.masks()
    winners = {}
    grid = itertools.product(FEATURE_VIEWS, ("one_sided", "score_residual"), (.20, .45, .75), (.15, .45),
                             (0., .45), (.04, .12), (0., .045))
    count = 0
    for params in grid:
        policy = Policy(*params)
        score = policy.score(fit, oof[policy.view])
        for tag, pref in PREFERENCES.items():
            limit = .125 if tag.endswith("抗误报") else .15
            rank, _, tally = best(score, fit_masks, upstream["fit"], pref, int(len(fit.ids) * limit))
            if tag not in winners or rank > winners[tag][0]:
                winners[tag] = (rank, policy, tally)
        count += 1
    results = {}
    for tag, (_, policy, fit_tally) in winners.items():
        scores = policy.score(cal, cal_scores[policy.view])
        cap = int(len(cal.ids) * (.125 if tag.endswith("抗误报") else .15))
        _, cutoff, _ = best(scores, cal_masks, upstream["cal"], PREFERENCES[tag], cap)
        validated = evaluate(first_flags(scores > cutoff, cal.valid), cal)
        results[tag] = {"policy": asdict(policy), "cutoff": cutoff, "calibration": validated,
                        "fit_counts_near_combined_outside": fit_tally}
        print(tag, validated, flush=True)
    checkpoint = ROOT / "trigger_precision_models.joblib"
    joblib.dump(models, checkpoint, compress=3)
    write_json(ROOT / "frozen_trigger_precision_second_pass.json", {
        "scope": "Follow-up family proposed after the first 408 benchmark. All numerical weights and thresholds use only the original development split.",
        "trials": count, "weights_sha256": file_sha256(checkpoint), "candidates": results,
    })


if __name__ == "__main__":
    with threadpool_limits(limits=6):
        freeze()

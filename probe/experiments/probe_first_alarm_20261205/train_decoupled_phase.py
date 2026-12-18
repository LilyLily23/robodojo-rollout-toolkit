"""Fuse strict lead directions and sustained-state directions as separate heads."""
import itertools
from dataclasses import asdict, dataclass

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from audit_calibration import published
from benchmark import (ROOT, evaluate, file_sha256, first_flags, load_development, read_json, thresholds, write_json)
from fit_matching_probe import ids_task, pool, project, view_fit
from fit_paired_readouts import normal_reference
from phase_subspace import direction, pairs
from train_trigger_precision import best

VIEWS = {"late_vlm": (1,), "visual_ae": (0, 1, 2), "all": (0, 1, 2, 3)}
PREFERENCES = {"解耦阶段起点优先": (.72, .28), "解耦阶段平衡": (.54, .46), "解耦阶段合计优先": (.30, .70),
               "正交阶段平衡": (.54, .46)}


def select_features(data, which):
    return np.concatenate([data[i] for i in VIEWS[which]], axis=1)


def fit_models(cohort, keep=None):
    data = pool(cohort, "fit", keep)
    current, step = data["locations"]
    masks = cohort.masks()
    data["normal"] = (masks["outside"] & ~masks["near"])[current, step] & (data["weights"] > 0)
    data["normal"] &= cohort.has_a[current] | (cohort.status[current] == "labeled")
    bank = view_fit(data)
    projected = project(data, bank)
    matched = pairs(data, cohort)
    models = {}
    for tag in VIEWS:
        x = select_features(projected, tag)
        lead, active = (direction(x, matched[p]) for p in ("strict_lead", "sustained"))
        lead_residual = lead - (lead @ active) * active
        active_residual = active - (active @ lead) * lead
        coefficients = np.column_stack((lead, active, lead_residual, active_residual))
        values = x @ coefficients
        scales = values[data["normal"]].std(axis=0).clip(.01)
        models[tag] = coefficients, normal_reference(data, values), scales
    return bank, models


def readings(cohort, split, model, keep=None, layers_path=None):
    bank, learners = model
    if layers_path is None:
        data = pool(cohort, split, keep=keep, targets=False)
    else:
        data = pool_physical(cohort, layers_path)
    x = project(data, bank)
    bins = np.searchsorted((150, 300, 450, 650, 850), data["steps"], side="right")
    results = {}
    for tag, (coef, normal, scale) in learners.items():
        view = select_features(x, tag)
        z = (view @ coef - normal[data["task"], bins]) / scale
        padded = np.zeros((*cohort.steps.shape, z.shape[-1]), dtype=np.float32)
        padded[data["locations"]] = z
        results[tag] = padded
    return results


def pool_physical(cohort, layers_path):
    with np.load(layers_path, allow_pickle=False) as layer:
        if layer["ids"].tolist() != cohort.ids or not np.array_equal(layer["steps"], cohort.steps):
            raise ValueError("Unaligned phase layer archive")
        observed = cohort.valid
        data = {"views": {k: layer[k][observed] for k in ("early", "late", "expert")},
                "steps": cohort.steps[observed], "locations": np.nonzero(observed), "shape": observed.shape}
    data["task"] = ids_task(cohort.ids)[data["locations"][0]]
    data["views"]["proprio"] = cohort.features["proprio"][observed]
    return data


@dataclass(frozen=True)
class Alarm:
    view: str
    orthogonal: bool
    onset_change: float
    state_change: float
    onset_min: float
    state_min: float
    v3_mix: float

    def score(self, cohort, values):
        _, v3, onset, active = (cohort.base - thresholds()).transpose(2, 0, 1)
        head = values[..., 2:] if self.orthogonal else values[..., :2]
        lead, sustained = head.transpose(2, 0, 1)
        shifted_onset = onset + self.onset_change * np.clip(lead - self.onset_min, -.8, 2.)
        combined_active = self.v3_mix * v3 + (1. - self.v3_mix) * active
        shifted_active = combined_active + self.state_change * np.clip(sustained - self.state_min, -.8, 2.)
        return np.maximum(shifted_onset, shifted_active)


def freeze():
    development, cal = (load_development(s, features=True) for s in ("fit", "calibration"))
    dev = {view: np.zeros((*development.steps.shape, 4), dtype=np.float32) for view in VIEWS}
    for fold in sorted(set(development.fold)):
        keep = development.fold == fold
        model = fit_models(development, ~keep)
        for view, feature in readings(development, "fit", model, keep).items():
            dev[view][keep] = feature[keep]
    model = fit_models(development)
    val = readings(cal, "calibration", model)
    baseline = [evaluate(first_flags(published(c) > 0, c.valid), c) for c in (development, cal)]
    chosen = {}
    grid = itertools.product(VIEWS, (False, True), (.025, .055, .095), (.025, .06), (.25, .60), (.35, .7), (0., .5))
    dev_masks, cal_masks = development.masks(), cal.masks()
    trials = 0
    for values in grid:
        rule = Alarm(*values)
        score = rule.score(development, dev[rule.view])
        for name, preference in PREFERENCES.items():
            if name == "正交阶段平衡" and not rule.orthogonal:
                continue
            rank, _, totals = best(score, dev_masks, baseline[0], preference, int(.15 * len(development.ids)))
            if name not in chosen or rank > chosen[name][0]:
                chosen[name] = (rank, rule, totals)
        trials += 1
    results = {}
    for name, (_, rule, fit_counts) in chosen.items():
        score = rule.score(cal, val[rule.view])
        _, cutoff, _ = best(score, cal_masks, baseline[1], PREFERENCES[name], int(.15 * len(cal.ids)))
        calibrated = evaluate(first_flags(score > cutoff, cal.valid), cal)
        results[name] = {"shape": asdict(rule), "cutoff": cutoff, "calibration": calibrated,
                         "fit_counts_near_combined_outside": fit_counts}
        print(name, calibrated)
    path = ROOT / "decoupled_phase_models.joblib"
    joblib.dump(model, path, compress=3)
    write_json(ROOT / "frozen_decoupled_phase_followup.json", {
        "scope": "Strict pre-A and sustained directions; a follow-up on development after the main benchmark.",
        "weights_sha256": file_sha256(path), "trials": trials, "candidates": results,
    })


def frozen_predictions(cohort, split, layers_path=None):
    settings = read_json(ROOT / "frozen_decoupled_phase_followup.json")
    path = ROOT / "decoupled_phase_models.joblib"
    if file_sha256(path) != settings["weights_sha256"]:
        raise ValueError("Unexpected decoupled direction weights")
    arrays = readings(cohort, split, joblib.load(path), layers_path=layers_path)
    result = {}
    for name, entry in settings["candidates"].items():
        rule = Alarm(**entry["shape"])
        result[name] = rule.score(cohort, arrays[rule.view]), entry["cutoff"]
    return result


if __name__ == "__main__":
    with threadpool_limits(8):
        freeze()

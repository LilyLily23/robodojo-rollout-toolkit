"""Test distinct middle-layer camera and contextualized-text readouts for q50."""
from itertools import product

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_calibration import published
from benchmark import ROOT, evaluate, file_sha256, first_flags, load_development, read_json, thresholds, write_json
from fit_matching_probe import pool
from fit_paired_readouts import normal_reference
from phase_subspace import direction, pairs
from train_trigger_precision import best

LOCATIONS = {"head": (0,), "wrists": (1, 2), "context_text": (3,), "head_context": (0, 3)}
PREFERENCES = {"中层上下文起点校正": (.77, .23), "中层多视角阶段补充": (.45, .55)}


def snapshot(cohort, data, slots):
    e, t = data["locations"]
    views = cohort.features["vision"][e, t].reshape(len(e), 4, 96)
    return views[:, slots].reshape(len(e), -1)


def project(scale, x):
    z = np.clip(scale.transform(x), -6, 6)
    return z / np.linalg.norm(z, axis=1, keepdims=True).clip(.001)


def fit(cohort, taken=None):
    data = pool(cohort, "fit", taken)
    e, t = data["locations"]
    data["normal"] = (cohort.masks()["outside"][e, t] & (data["weights"] > 0)
                      & (cohort.has_a[e] | (cohort.status[e] == "labeled")))
    paired = pairs(data, cohort)
    models = {}
    for name, slots in LOCATIONS.items():
        raw = snapshot(cohort, data, slots)
        scale = StandardScaler().fit(raw[data["normal"]])
        x = project(scale, raw)
        axes = np.column_stack([direction(x, paired[phase]) for phase in ("strict_lead", "sustained")])
        score = x @ axes
        center = normal_reference(data, score)
        spread = score[data["normal"]].std(axis=0).clip(.015)
        models[name] = (scale, axes, center, spread)
    return models


def predict(cohort, models, select=None):
    from fit_matching_probe import ids_task
    valid = cohort.valid if select is None else cohort.valid & select[:, None]
    e, q = np.nonzero(valid)
    phase = np.searchsorted([150, 300, 450, 650, 850], cohort.steps[e, q], side="right")
    task = ids_task(cohort.ids)[e]
    data = {"locations": (e, q)}
    outputs = {}
    for name, slots in LOCATIONS.items():
        scaler, axes, center, spread = models[name]
        x = project(scaler, snapshot(cohort, data, slots))
        f = np.zeros((*cohort.steps.shape, 2), dtype=np.float32)
        f[e, q] = (x @ axes - center[task, phase]) / spread
        outputs[name] = f
    return outputs


def signal(cohort, readout, setting):
    onset_readout, state_readout, alpha, beta, clip_floor = setting
    lead = readout[onset_readout][..., 0]
    sustained = readout[state_readout][..., 1]
    f, a = (cohort.base[..., 2:] - thresholds()[2:]).transpose(2, 0, 1)
    f += alpha * np.clip(lead - .48, clip_floor, 1.5)
    a += beta * np.clip(sustained - .50, -0.7, 1.5)
    return np.maximum(f, a)


def freeze():
    full, cal = (load_development(s, features=True) for s in ("fit", "calibration"))
    data = {k: np.zeros((*full.steps.shape, 2), dtype=np.float32) for k in LOCATIONS}
    for fold in sorted(set(full.fold)):
        held = full.fold == fold
        votes = predict(full, fit(full, ~held), held)
        for name in LOCATIONS:
            data[name][held] = votes[name][held]
    model = fit(full)
    cal_data = predict(cal, model)
    refs = [evaluate(first_flags(published(c) > 0, c.valid), c) for c in (full, cal)]
    fitted_masks, cal_masks = full.masks(), cal.masks()
    selected = {}
    for recipe in product(("context_text", "head_context"), ("head", "wrists"),
                          (.025, .055, .095), (.0, .035, .070), (-.6, 0.)):
        raw = signal(full, data, recipe)
        for name, pref in PREFERENCES.items():
            if name == "中层上下文起点校正" and (recipe[0] != "context_text" or recipe[3] != .0):
                continue
            quality, _, scores = best(raw, fitted_masks, refs[0], pref, int(.15 * len(full.ids)))
            if name not in selected or quality > selected[name][0]:
                selected[name] = quality, recipe, scores
    models = ROOT / "slot_phase_weights.joblib"
    joblib.dump(model, models, compress=3)
    frozen = {}
    for name, (_, recipe, development) in selected.items():
        raw = signal(cal, cal_data, recipe)
        _, cutoff, _ = best(raw, cal_masks, refs[1], PREFERENCES[name], int(.15 * len(cal.ids)))
        stats = evaluate(first_flags(raw > cutoff, cal.valid), cal, cal_masks)
        print(name, stats)
        frozen[name] = {"settings": list(recipe), "cutoff": cutoff, "calibration": stats,
                        "fit_counts_near_combined_outside": development}
    write_json(ROOT / "frozen_slot_phase_followup.json", {
        "scope": "Split q50 readouts by contextualized input token slots. Fit and calibrated on development only.",
        "weights_sha256": file_sha256(models), "candidates": frozen,
    })


def frozen_predictions(cohort):
    data = read_json(ROOT / "frozen_slot_phase_followup.json")
    weights = ROOT / "slot_phase_weights.joblib"
    if file_sha256(weights) != data["weights_sha256"]:
        raise ValueError("Token-slot readout weights changed")
    readouts = predict(cohort, joblib.load(weights))
    return {name: (signal(cohort, readouts, recipe["settings"]), recipe["cutoff"])
            for name, recipe in data["candidates"].items()}


if __name__ == "__main__":
    with threadpool_limits(6):
        freeze()

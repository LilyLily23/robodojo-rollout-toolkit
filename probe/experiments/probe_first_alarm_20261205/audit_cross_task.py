"""Diagnose cross-task transfer of raw near-onset and state heads on development only."""
import argparse
from collections import defaultdict

import numpy as np
import torch

from benchmark import ROOT, METRIC_NAMES, first_flags, load_development, threshold_curve, write_json
from search_multistate_probe import Config, TASKS, data_for, fit_one, layers_for, read

RECIPES = (
    Config("intermediate", "recurrent", "point", False),
    Config("action_expert", "recurrent", "point", False),
    Config("all_views", "recurrent", "multi_state", False),
    Config("all_views", "recurrent", "risk_set", False),
)
SEEDS = (47457, 47503)


def task_ids(cohort):
    return np.array([case.split("_", 1)[1].rsplit("_", 2)[0] for case in cohort.ids])


def vote(predictions, cohort, keep):
    masks = cohort.masks()
    return {
        "episodes": int(keep.sum()), "episodes_with_a": int(cohort.has_a[keep].sum()),
        **{key: int((predictions & masks[key][keep]).sum()) for key in (*METRIC_NAMES, "early", "active")},
    }


def cut_points(score, cal, mask):
    win = {name: value[mask] for name, value in cal.masks().items()}
    cutoffs, counts = threshold_curve(score.astype(np.float64), win)
    picked = np.flatnonzero(counts[:, 2] <= int(.15 * mask.sum()))
    near, combined, outside = counts[picked].T
    rank = np.lexsort((combined, near, -outside, .60 * near + .40 * combined))
    return float(cutoffs[picked[rank[-1]]])


def combined_head(heads, recipe):
    near, active = heads[..., 0], heads[..., 1]
    if recipe.target != "point":
        near = .80 * near + .20 * heads[..., 2:4].max(-1)
        active = active - .10 * heads[..., 4]
    return np.maximum(near, active)


def name(recipe):
    return f"{recipe.view}/{recipe.target}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fit, calibration = (load_development(split, features=True) for split in ("fit", "calibration"))
    fit_layers, cal_layers = layers_for(fit, "fit"), layers_for(calibration, "calibration")
    fit_tasks, cal_tasks = task_ids(fit), task_ids(calibration)
    results = {}
    totals = {name(cfg): defaultdict(int) for cfg in RECIPES}
    for task in TASKS:
        test_mask = fit_tasks == task
        cal_mask = cal_tasks != task
        fitting, params = data_for(fit, fit_layers, np.flatnonzero(~test_mask))
        testing, _ = data_for(fit, fit_layers, np.flatnonzero(test_mask), params)
        threshold_cal, _ = data_for(calibration, cal_layers, np.flatnonzero(cal_mask), params)
        rows = {}
        for recipe in RECIPES:
            models = [fit_one(fitting, recipe, seed) for seed in SEEDS]
            dev = combined_head(np.stack([read(model, threshold_cal) for model in models]).mean(0), recipe)
            threshold = cut_points(dev, calibration, cal_mask)
            test = combined_head(np.stack([read(model, testing) for model in models]).mean(0), recipe)
            first = first_flags(test.astype(np.float64) > threshold, fit.valid[test_mask])
            values = vote(first, fit, test_mask)
            for key, count in values.items():
                totals[name(recipe)][key] += count
            rows[name(recipe)] = {"cutoff": threshold, **values}
            print(task, name(recipe), values, flush=True)
        results[task] = rows
        write_json(ROOT / "cross_task_development.json", {
            "scope": "Training, normalization and threshold choice exclude target task. Scored on fit-side layouts of that task. Uses raw views only.",
            "complete_tasks": len(results), "by_task": results, "totals": {k: dict(v) for k, v in totals.items()},
        })


if __name__ == "__main__":
    main()

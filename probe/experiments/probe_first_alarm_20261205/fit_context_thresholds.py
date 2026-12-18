"""Fit shrinkage-limited task and phase corrections on development alarms."""
import itertools
import numpy as np

from benchmark import (ROOT, OUTSIDE_BUDGET, evaluate, file_sha256, first_flags, load_development,
                       read_json, threshold_curve, thresholds, write_json)
from fit_score_fusion import Fusion

TASKS = ("build_tower", "fold_clothes", "make_kong", "pour_liquid_into_cup", "put_bottles_into_dustbin", "stack_bowls")
EDGES = (200, 450)
CENTERED_SHIFTS = np.array((-.12, -.08, -.04, 0., .04, .08, .12))
VARIANTS = {
    "任务阈值校准": (True, False, .60, .050),
    "任务与阶段阈值校准": (True, True, .60, .042),
    "高收缩任务与阶段阈值校准": (True, True, .64, .120),
}


def coordinates(cohort):
    cohort_tasks = [case.split("_", 1)[1].rsplit("_", 2)[0] for case in cohort.ids]
    groups = np.array([TASKS.index(t) for t in cohort_tasks])
    phases = np.searchsorted(np.asarray(EDGES), cohort.steps, side="right")
    return groups, phases


def apply_offsets(scores, cohort, task_shift, phase_shift):
    tasks, phases = coordinates(cohort)
    task_shift = np.asarray(task_shift)
    phase_shift = np.asarray(phase_shift)
    return scores + task_shift[tasks, None] + phase_shift[phases]


def selection(scores, valid, masks, with_a, budget, near_weight, external_penalty=0.):
    masks = dict(masks, valid=valid)
    cuts, counts = threshold_curve(scores, masks)
    allowed = np.flatnonzero(counts[:, 2] <= budget)
    if not allowed.size:
        raise ValueError("No cutoff within the specified budget")
    points = counts[allowed]
    utility = (near_weight * points[:, 0] + (1 - near_weight) * points[:, 1]) / with_a
    ranking = np.lexsort((points[:, 1], points[:, 0], -points[:, 2], utility))
    best = int(ranking[-1])
    cutoff = float(cuts[allowed[best]])
    return cutoff, points[best].tolist(), float(utility[best]) - external_penalty


def learn(score, cohort, masks, setting):
    task_on, phase_on, near_weight, shrinkage = setting
    task_group, phase_group = coordinates(cohort)
    task = np.zeros(len(TASKS))
    phase = np.zeros(len(EDGES) + 1)
    budget = int(OUTSIDE_BUDGET * len(cohort.ids))
    pos = int(cohort.has_a.sum())
    options = tuple(itertools.chain(
        ((task, i) for i in range(len(task)) if task_on),
        ((phase, i) for i in range(len(phase)) if phase_on),
    ))
    for _ in range(3):
        for subset, k in options:
            best = None
            for shift in CENTERED_SHIFTS:
                subset[k] = shift
                risk = score + task[task_group, None] + phase[phase_group]
                reg = shrinkage * (np.mean((task / .12)**2) + .75 * np.mean((phase / .12)**2))
                cut, counts, objective = selection(risk, cohort.valid, masks, pos, budget, near_weight, reg)
                rank = (objective, -counts[2], counts[0], counts[1], -abs(shift))
                if best is None or rank > best[0]:
                    best = rank, float(shift)
            subset[k] = best[1]
    return task, phase


def main():
    fit, cal = (load_development(name) for name in ("fit", "calibration"))
    fit_masks, cal_masks = fit.masks(), cal.masks()
    frozen = ROOT / "frozen_fusion.json"
    config = read_json(frozen)
    # Shapes were selected on OOF only. Compare their phase corrections on the same fit side.
    candidates = {}
    cal_scores = {}
    for name, settings in VARIANTS.items():
        best = None
        for family, data in config["candidates"].items():
            fusion = Fusion(**data["shape"])
            fit_base = fusion.score(fit.base, thresholds())
            task, phase = learn(fit_base, fit, fit_masks, settings)
            fit_score = apply_offsets(fit_base, fit, task, phase)
            cut, counts, value = selection(
                fit_score, fit.valid, fit_masks, fit.has_a.sum(), int(OUTSIDE_BUDGET * len(fit.ids)), settings[2],
                settings[3] * (np.mean((task / .12)**2) + .75 * np.mean((phase / .12)**2)),
            )
            ranking = (value, -counts[2], counts[0], counts[1])
            if best is None or ranking > best[0]:
                best = ranking, family, task, phase, cut, counts
        _, family, task, phase, fit_cut, fit_counts = best
        data = config["candidates"][family]
        score = apply_offsets(Fusion(**data["shape"]).score(cal.base, thresholds()), cal, task, phase)
        cut, _, _ = selection(score, cal.valid, cal_masks, cal.has_a.sum(), int(OUTSIDE_BUDGET * len(cal.ids)), settings[2])
        cal_counts = evaluate(first_flags(score > cut, cal.valid), cal, cal_masks)
        candidates[name] = {
            "base_shape": data["shape"], "shape_family": family, "tasks": TASKS,
            "task_shift": task.tolist(), "phase_shift": phase.tolist(), "phase_edges": EDGES,
            "cutoff": cut, "fit_cutoff": fit_cut, "fit_counts_near_combined_outside": fit_counts,
            "calibration": cal_counts, "settings": settings,
        }
        cal_scores[name] = score
        print(name, fit_counts, cal_counts, flush=True)
    np.savez_compressed(ROOT / "context_calibration_scores.npz", **cal_scores)
    write_json(ROOT / "frozen_context.json", {
        "evaluation_seen": False, "fusion_source_sha256": file_sha256(frozen),
        "candidates": candidates,
    })


if __name__ == "__main__":
    main()

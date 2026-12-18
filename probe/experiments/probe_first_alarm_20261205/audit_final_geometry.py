"""Stress the interpretation of frozen first alarms without retuning any threshold."""
from copy import copy
from collections import defaultdict

import numpy as np

from benchmark import METRIC_NAMES, ROOT, counts_by_episode, evaluate, load_evaluation, read_json, write_json

SHIFTS = (-10, -5, 0, 5, 10)


def shifted(events, delta_a=0, delta_b=0):
    moved = []
    for row in events:
        evidence = {**row, "a": max(0, row["a"] + delta_a)}
        if row.get("b") is not None:
            evidence["b"] = max(evidence["a"] + 1, row["b"] + delta_b)
        moved.append(evidence)
    return moved


def within_task(cohort, first):
    masks = cohort.masks()
    tasks = defaultdict(list)
    for i, key in enumerate(cohort.ids):
        task = key.split("_", 1)[1].rsplit("_", 2)[0]
        tasks[task].append(i)
    by_episode = {method: counts_by_episode(rows, masks, cohort.has_a) for method, rows in first.items()}
    return {task: {name: dict(zip(("episodes_with_a", *METRIC_NAMES), values[idx].sum(0).tolist(), strict=True),
                             episodes=len(idx))
                   for name, values in by_episode.items()} for task, idx in tasks.items()}


def changes(first, source, alternative, mask):
    rows = []
    for i, case in enumerate(source.ids):
        tick_old = source.steps[i, first["已发布 V5"][i]]
        tick_new = source.steps[i, first[alternative][i]]
        if len(tick_old) and len(tick_new) and tick_old[0] == tick_new[0]:
            continue
        old_hit = [key for key in METRIC_NAMES if (first["已发布 V5"][i] & mask[key][i]).any()]
        new_hit = [key for key in METRIC_NAMES if (first[alternative][i] & mask[key][i]).any()]
        if old_hit != new_hit:
            rows.append(dict(case=case, a_b=source.events[i], old_step=tick_old.tolist(),
                             new_step=tick_new.tolist(), old=old_hit, new=new_hit))
    return rows


def main():
    evaluation, _ = load_evaluation()
    summary = read_json(ROOT / "results_first_alarm.json")
    with np.load(ROOT / "evaluation_first_alarms.npz", allow_pickle=False) as f:
        if not np.array_equal(f["steps"], evaluation.steps) or f["ids"].tolist() != evaluation.ids:
            raise ValueError("Frozen first alarms and annotations do not align")
        flags = {n: f[n] for n in summary["scores"]}
    if any((row.sum(axis=1) > 1).any() for row in flags.values()):
        raise ValueError("More than one reported first alarm in a trajectory")
    anchor = evaluation.masks()
    stable = []
    for a, b in [(x, 0) for x in SHIFTS] + [(0, x) for x in SHIFTS if x]:
        cohort = copy(evaluation)
        cohort.events = [shifted(x, a, b) for x in evaluation.events]
        stable.append({"a_shift": a, "b_shift": b,
                       "scores": {name: evaluate(row, cohort) for name, row in flags.items()}})
    if stable[2]["scores"] != summary["scores"]:
        raise ValueError("Zero-shift audit disagrees with frozen comparison")
    write_json(ROOT / "evaluation_geometry_audit.json", {
        "scope": "Perturbations and task input coverage are diagnostic and do not alter the main protocol.",
        "observable_q50_ceiling": {k: int(anchor[k].any(axis=1).sum()) for k in ("near", "combined", "early")},
        "by_task": within_task(evaluation, flags), "label_offsets": stable,
        "illustrative_case_differences": {name: changes(flags, evaluation, name, anchor)
                                          for name in summary["pareto"] if name != "已发布 V5"},
    })
    print("Unchanged 408 scores verified at zero shift; clock ceiling and sensitivity archived")


if __name__ == "__main__":
    main()

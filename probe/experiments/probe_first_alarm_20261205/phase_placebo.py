"""Compare strictly pre-A scores with task-, step-, and fold-matched pseudo-A."""
from collections import defaultdict

import numpy as np

from benchmark import ROOT, load_development, write_json
from event_profile import CHANNELS, ids_task, normal_bank, outside_guard

EDGES = np.asarray((-150, -100, -75, -50, -25, -10, 0, 10, 25, 50, 100, 150))


def mid_rank(score, reference):
    return ((reference < score).mean(axis=0) + (reference <= score).mean(axis=0)) / 2


def phase_contrasts(fit):
    bank, tasks = normal_bank(fit), ids_task(fit.ids)
    offsets = [defaultdict(list) for _ in range(len(EDGES) - 1)]
    rng = np.random.default_rng(51206)
    for i, case in enumerate(fit.ids):
        if not fit.events[i] or fit.status[i] == "pending":
            continue
        a = fit.events[i][0]["a"]
        group = case.split("_", 1)[1]
        eligible = fit.valid[i] & outside_guard(fit.events[i][1:], fit.steps[i])
        for j in np.flatnonzero(eligible):
            t = int(fit.steps[i, j])
            k = int(np.searchsorted(EDGES, t - a, side="right")) - 1
            if not 0 <= k < len(offsets):
                continue
            normals = {}
            for other, tick, layout in bank[tasks[i], t]:
                if layout != group and fit.fold[other] == fit.fold[i]:
                    normals.setdefault(layout, []).append(fit.base[other, tick])
            if len(normals) < 4:
                continue
            other_layouts = rng.choice(sorted(normals), size=min(9, len(normals)), replace=False)
            normal = np.stack([normals[g][rng.integers(len(normals[g]))] for g in other_layouts])
            actual = mid_rank(fit.base[i, j], normal[1:])
            placebo = mid_rank(normal[0], normal[1:])
            offsets[k][group].append(np.stack((actual, placebo)))
    return offsets


def summarize(offsets):
    rng = np.random.default_rng(837)
    result = []
    for lo, hi, groups in zip(EDGES[:-1], EDGES[1:], offsets, strict=True):
        if not groups:
            continue
        points = np.stack([np.mean(scores, axis=0) for scores in groups.values()])
        empirical = points.mean(axis=0)
        delta = points[:, 0] - points[:, 1]
        draws = rng.integers(len(points), size=(4000, len(points)))
        result.append({"interval": [int(lo), int(hi)], "layout_groups": len(groups),
                       "observations": sum(map(len, groups.values())), "true_rank": empirical[0].tolist(),
                       "placebo_rank": empirical[1].tolist(), "delta_rank": delta.mean(axis=0).tolist(),
                       "delta_ci95_layout": np.quantile(delta[draws].mean(axis=1), (.025, .975), axis=0).T.tolist()})
    return result


if __name__ == "__main__":
    development = load_development("fit")
    summary = summarize(phase_contrasts(development))
    write_json(ROOT / "phase_placebo_development.json", {"scope": "Development OOF and first annotated A only.",
               "normal_matching": "Exact task, control step and OOF fold; distinct layouts and label guard.",
               "channels": list(CHANNELS), "bins_left_closed": summary})
    for row in summary:
        print(row["interval"], row["layout_groups"], np.round(row["delta_rank"], 3).tolist())

"""Assess strict-lead and sustained-error directions after within-stage matching."""
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from benchmark import ROOT, load_development, write_json
from event_profile import outside_guard
from fit_matching_probe import pool, project, view_fit


def pairs(data, source):
    episodes, columns = data["locations"]
    normal = defaultdict(list)
    event_row = defaultdict(list)
    layout = [c.split("_", 1)[1] for c in source.ids]
    for j, (i, t) in enumerate(zip(episodes, columns, strict=True)):
        if source.status[i] == "pending":
            continue
        tick = source.steps[i, t]
        events = source.events[i]
        key = data["task"][j], int(tick)
        firm = bool(events) or source.status[i] == "labeled"
        if firm and outside_guard(events, np.array([tick]))[0]:
            normal[key].append(j)
        active = [e for e in events if tick >= e["a"] and (e.get("b") is None or tick < e["b"])]
        strict_lead = not active and any(10 < e["a"] - tick <= 50 for e in events)
        sustained = any(tick >= e["a"] + 25 for e in active) and not any(abs(e["a"] - tick) <= 10 for e in events)
        if strict_lead:
            event_row["strict_lead"].append((j, key))
        if sustained:
            event_row["sustained"].append((j, key))
    rng = np.random.default_rng(5172)
    result = {}
    for phase, cap in event_row.items():
        sample = []
        for j, key in cap:
            origin = layout[episodes[j]]
            eligible = defaultdict(list)
            for n in normal[key]:
                partner = layout[episodes[n]]
                if partner != origin:
                    eligible[partner].append(n)
            if len(eligible) < 3:
                continue
            names = rng.choice(sorted(eligible), min(6, len(eligible)), replace=False)
            partner = [rng.choice(eligible[n]) for n in names]
            pseudo = partner[0]
            for n in partner[1:]:
                sample.append((j, n, pseudo, episodes[j]))
        result[phase] = np.asarray(sample, dtype=int).reshape(-1, 4)
    return result


def direction(x, selected):
    j, n, _, episode = selected.T
    vectors = x[j] - x[n]
    _, identity, sizes = np.unique(episode, return_inverse=True, return_counts=True)
    weight = 1 / np.sqrt(sizes[identity])
    pairwise = LogisticRegression(C=.15, solver="liblinear", fit_intercept=False, random_state=342)
    pairwise.fit(np.r_[vectors, -vectors], np.r_[np.ones(len(j)), np.zeros(len(j))], sample_weight=np.tile(weight, 2))
    vector = pairwise.coef_[0]
    return vector / np.linalg.norm(vector).clip(.001)


def held_order(x, selected, lead, active):
    j, n, pseudo, ep = selected.T
    actual, placebo = x[j] - x[n], x[pseudo] - x[n]
    orthogonal_lead = lead - (lead @ active) * active
    orthogonal_active = active - (active @ lead) * lead
    vectors = np.column_stack((lead, active, orthogonal_lead, orthogonal_active))
    groups, inverse = np.unique(ep, return_inverse=True)
    sizes = np.bincount(inverse)
    weight = 1. / sizes[inverse]
    return {
        "paired_episode_count": len(groups),
        "order_actual_above_matched": np.average(.5 + .5 * np.sign(actual @ vectors), axis=0, weights=weight).tolist(),
        "order_placebo_above_matched": np.average(.5 + .5 * np.sign(placebo @ vectors), axis=0, weights=weight).tolist(),
    }


def main():
    fit = load_development("fit", features=True)
    result = {}
    for held in sorted(set(fit.fold)):
        train, valid = (pool(fit, "fit", mask) for mask in (fit.fold != held, fit.fold == held))
        learned = view_fit(train)
        tr, va = project(train, learned), project(valid, learned)
        tp, vp = pairs(train, fit), pairs(valid, fit)
        result[int(held)] = {}
        groups = {"early_vlm": [0], "late_vlm": [1], "ae": [2], "proprio": [3], "combined": [0, 1, 2, 3]}
        for name, pick in groups.items():
            x, y = (np.concatenate([series[i] for i in pick], axis=1) for series in (tr, va))
            lead = direction(x, tp["strict_lead"])
            active = direction(x, tp["sustained"])
            result[int(held)][name] = {"direction_cosine": float(lead @ active),
                                       **{phase: held_order(y, rows, lead, active) for phase, rows in vp.items()}}
    write_json(ROOT / "phase_subspace_development.json", {
        "scope": "Strict A lead and sustained benchmarks on OOF development layouts, exact task and query-time matching.",
        "strict_lead": "[a-50,a-10), currently outside all active errors.",
        "sustained": "At least 25 steps into an active error, away from any A.",
        "columns": ["strict_lead", "sustained", "strict_lead_minus_sustained", "sustained_minus_strict_lead"],
        "folds": result,
    })
    print("Development phase directions and orthogonalized held-layout controls exported")


if __name__ == "__main__":
    with threadpool_limits(limits=8):
        main()

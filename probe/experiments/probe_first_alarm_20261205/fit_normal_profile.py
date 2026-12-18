"""Calibrate both branches against typical out-of-window scores at similar phases."""
from itertools import product

import numpy as np

from audit_calibration import published
from benchmark import (ROOT, OUTSIDE_BUDGET, evaluate, first_flags, load_development, threshold_curve,
                       thresholds, write_json)
from fit_context_thresholds import EDGES, TASKS, coordinates
from fit_score_fusion import best_cut, scores_key


class NormalProfile:
    def __init__(self, onset_v4, active_v3, q, strength, shift_basis=None):
        self.onset_v4 = onset_v4
        self.active_v3 = active_v3
        self.q = q
        self.strength = strength
        self.shift_basis = None if shift_basis is None else np.asarray(shift_basis)

    def branches(self, cohort):
        v4, v3, onset, active = (cohort.base - thresholds()).transpose(2, 0, 1)
        return np.stack((self.onset_v4 * v4 + (1 - self.onset_v4) * onset,
                         self.active_v3 * v3 + (1 - self.active_v3) * active), axis=-1)

    def fit(self, cohort):
        branch = self.branches(cohort)
        tasks, phases = coordinates(cohort)
        # Only use firm normal observations. One maximum per episode and phase avoids
        # weighting a trajectory in proportion to its observed elapsed time.
        guard = np.ones_like(cohort.valid)
        for i, events in enumerate(cohort.events):
            for e in events:
                end = True if e.get("b") is None else cohort.steps[i] < e["b"] + 50
                guard[i] &= ~((cohort.steps[i] >= e["a"] - 75) & end)
        trusted = (cohort.status != "pending") & (cohort.has_a | (cohort.status == "labeled"))
        reference = cohort.valid & trusted[:, None] & guard
        self.shift_basis = np.zeros((len(TASKS), len(EDGES) + 1, branch.shape[-1]))
        pivot = np.quantile(branch[reference], self.q, axis=0)
        for k in range(len(EDGES) + 1):
            valid = reference & (phases == k)
            has_sample = valid.any(axis=1)
            if not has_sample.any():
                continue
            peak = np.where(valid[..., None], branch, -np.inf).max(axis=1)
            pooled = np.quantile(peak[has_sample], self.q, axis=0)
            for i in range(len(TASKS)):
                rows = (tasks == i) & has_sample
                count = int(rows.sum())
                local = np.quantile(peak[rows], self.q, axis=0) if count else pooled
                blend = count / (count + 35.)
                self.shift_basis[i, k] = np.clip(blend * (local - pooled) + .45 * (pooled - pivot), -.15, .15)

    def score(self, cohort, bias):
        tasks, phases = coordinates(cohort)
        moves = self.shift_basis[tasks[:, None], phases]
        scaled = self.branches(cohort) - self.strength * moves
        return np.maximum(scaled[..., 0], scaled[..., 1] + bias)


def main():
    fit, cal = (load_development(s) for s in ("fit", "calibration"))
    fit_masks, cal_masks = fit.masks(), cal.masks()
    refs = [evaluate(first_flags(published(data) > 0, data.valid), data) for data in (fit, cal)]
    preferences = {"正常分布校正起点优先": (.65, .35), "正常分布校正合计优先": (.25, .75)}
    winners = {}
    trial_count = 0
    fit_cap = int(len(fit.ids) * OUTSIDE_BUDGET)
    for params in product((0., .5, 1.), (0., .5), (.80, .90, .95), (.55, 1.)):
        model = NormalProfile(*params)
        model.fit(fit)
        for bias in (-.07, -.02, .03):
            trial_count += 1
            _, votes = threshold_curve(model.score(fit, bias), fit_masks)
            allowed = votes[votes[:, 2] <= fit_cap]
            for name, pref in preferences.items():
                ranking = scores_key(allowed, fit, pref, refs[0])
                idx = np.lexsort(tuple(reversed(ranking)))[-1]
                rank = tuple(row[idx] for row in ranking)
                if name not in winners or rank > winners[name][0]:
                    winners[name] = (rank, params, model, bias, allowed[idx].tolist())
    candidates = {}
    for name, (_, params, model, bias, fit_counts) in winners.items():
        data = model.score(cal, bias)
        cutoff, _, _ = best_cut(data, cal, cal_masks, preferences[name], refs[1])
        cal_counts = evaluate(first_flags(data > cutoff, cal.valid), cal)
        candidates[name] = {
            "settings": list(params), "shift_basis": model.shift_basis.tolist(), "bias": bias, "cutoff": cutoff,
            "fit_counts_near_combined_outside": fit_counts, "calibration": cal_counts,
        }
        print(name, fit_counts, cal_counts)
    write_json(ROOT / "frozen_normal.json", {
        "scope": "Normal state robust shifts fit from 1482 OOF episodes, one cutoff on independent 150.",
        "evaluation_seen": False, "trials": trial_count, "candidates": candidates,
    })


if __name__ == "__main__":
    main()

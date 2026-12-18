"""Select a causal alarm using instantaneous and accrued state evidence."""
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from benchmark import (ROOT, OUTSIDE_BUDGET, evaluate, first_flags, load_development,
                       threshold_curve, thresholds, write_json)
from audit_calibration import published
from fit_score_fusion import best_cut, scores_key


@dataclass(frozen=True)
class TemporalGate:
    onset_weight_v4: float
    onset_history: float
    min_overlap: float
    instant_discount: float
    history_strength: float
    instant_mix_v3: float

    def score(self, base, steps, release):
        v4, v3, onset_v5, active_v5 = (base - release).transpose(2, 0, 1)
        onset = self.onset_weight_v4 * v4 + (1. - self.onset_weight_v4) * onset_v5
        state = self.instant_mix_v3 * v3 + (1. - self.instant_mix_v3) * active_v5
        valid = steps >= 0
        state_evidence = np.zeros_like(state)
        onset_readout = onset.copy()
        for j in range(1, steps.shape[1]):
            active = valid[:, j]
            delta = np.where(active, steps[:, j] - steps[:, j - 1], 50)
            span = delta / 50.
            previous_state = state[:, j - 1] + self.min_overlap
            state_evidence[:, j] = np.clip(
                span * previous_state + np.exp(-span) * state_evidence[:, j - 1], 0., .35)
            onset_change = onset[:, j] - np.maximum(onset[:, j - 1], -.25)
            onset_readout[:, j] += self.onset_history * np.clip(onset_change, -.15, .20)
        state_readout = state - self.instant_discount + self.history_strength * state_evidence
        return np.maximum(onset_readout, state_readout)


def select(fit, cal):
    release = thresholds()
    fit_masks, cal_masks = fit.masks(), cal.masks()
    refs = [evaluate(first_flags(published(data) > 0, data.valid), data) for data in (fit, cal)]
    cutoff_budget = int(OUTSIDE_BUDGET * len(fit.ids))
    # Instantaneous onset stays available. A mildly elevated state reading can accumulate
    # evidence only from executed query history and must remain elevated on the current query.
    grid = product((0., .4, .8), (0., .25, .5), (.05, .10), (.02, .07, .11), (.35, .70, 1.), (0., .5))
    preferences = {"时序门控起点优先": (.72, .28), "时序门控合计优先": (.32, .68)}
    winners = {}
    trials = 0
    for item in grid:
        model = TemporalGate(*item)
        trials += 1
        _, counts = threshold_curve(model.score(fit.base, fit.steps, release), fit_masks)
        eligible = counts[counts[:, 2] <= cutoff_budget]
        for name, target in preferences.items():
            keys = scores_key(eligible, fit, target, refs[0])
            idx = np.lexsort(tuple(reversed(keys)))[-1]
            key = tuple(arr[idx] for arr in keys)
            if name not in winners or key > winners[name][0]:
                winners[name] = (key, model, eligible[idx].tolist())
    candidates = {}
    for name, (_, model, fit_counts) in winners.items():
        signal = model.score(cal.base, cal.steps, release)
        cut, _, _ = best_cut(signal, cal, cal_masks, preferences[name], refs[1])
        cal_result = evaluate(first_flags(signal > cut, cal.valid), cal)
        candidates[name] = {"shape": asdict(model), "cutoff": cut,
                            "fit_counts_near_combined_outside": fit_counts, "calibration": cal_result}
        print(name, fit_counts, cal_result, flush=True)
    return {"scope": "Causal evidence recurrence; OOF shape selection and a separate scalar cutoff.",
            "evaluation_seen": False, "trials": trials, "candidates": candidates}


def main():
    fit, cal = (load_development(s) for s in ("fit", "calibration"))
    write_json(ROOT / "frozen_temporal.json", select(fit, cal))


if __name__ == "__main__":
    main()

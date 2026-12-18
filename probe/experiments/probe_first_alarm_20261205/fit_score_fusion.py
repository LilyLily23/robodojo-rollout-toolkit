"""Choose causal V4/V5 score fusion on OOF predictions, then calibrate one cutoff."""
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from benchmark import (ROOT, PRIOR, OUTSIDE_BUDGET, evaluate, file_sha256, first_flags,
                       load_development, threshold_curve, thresholds, write_json)


@dataclass(frozen=True)
class Fusion:
    onset_v4: float
    interval_v3: float
    interval_bias: float
    onset_support: float
    onset_rise: float
    interval_scaling: float

    def score(self, base, release_thresholds):
        margins = base - release_thresholds
        v4, v3, v5, v5_active = margins.transpose(2, 0, 1)
        onset = self.onset_v4 * v4 + (1 - self.onset_v4) * v5
        onset -= self.onset_support * np.maximum(onset - np.minimum(v4, v5), 0)
        onset += self.onset_rise * np.clip(onset - np.pad(onset[:, :-1], ((0, 0), (1, 0)), mode="edge"), 0, .35)
        interval = self.interval_v3 * v3 + (1 - self.interval_v3) * v5_active
        return np.maximum(onset, self.interval_scaling * interval + self.interval_bias)


PREFERENCES = {
    "起点优先融合": (.80, .20),
    "起点合计平衡融合": (.55, .45),
    "合计优先融合": (.28, .72),
}


def scores_key(counts, cohort, preferences, baseline):
    a = cohort.has_a.sum()
    near, combined, outside = counts.T
    near_gain = (near - baseline["near"]) / a
    combined_gain = (combined - baseline["combined"]) / a
    utility = preferences[0] * near_gain + preferences[1] * combined_gain
    # One alarm difference only breaks a tie in the weighted hit objective.
    return utility, -outside, near, combined


def best_cut(signal, cohort, masks, preferences, baseline):
    cuts, counts = threshold_curve(signal, masks)
    eligible = np.flatnonzero(counts[:, 2] <= int(OUTSIDE_BUDGET * len(cohort.ids)))
    key = scores_key(counts[eligible], cohort, preferences, baseline)
    order = np.lexsort(tuple(v for v in key[::-1]))
    if not order.size:
        raise ValueError("No cutoff within the out-of-window budget")
    pos = int(eligible[order[-1]])
    return float(cuts[pos]), counts[pos], tuple(float(v[order[-1]]) for v in key)


def main():
    fit, cal = (load_development(name) for name in ("fit", "calibration"))
    fit_masks, cal_masks = fit.masks(), cal.masks()
    release = thresholds()
    reference = {
        name: evaluate(first_flags((data.base[:, :, 2:] > release[2:] + 1e-6).any(-1), data.valid), data)
        for name, data in (("fit", fit), ("calibration", cal))
    }
    grid = product((0., .25, .5, .75, 1.), (0., .5, 1.), (-.08, 0., .08),
                   (0., .35), (-.25, 0., .25), (.70, 1.15))
    roster = [Fusion(*params) for params in grid]
    chosen = {}
    fit_choices = {}
    for policy in roster:
        scores = policy.score(fit.base, release)
        cuts, counts = threshold_curve(scores, fit_masks)
        eligible = np.flatnonzero(counts[:, 2] <= int(OUTSIDE_BUDGET * len(fit.ids)))
        for name, preference in PREFERENCES.items():
            key = scores_key(counts[eligible], fit, preference, reference["fit"])
            order = np.lexsort(tuple(v for v in key[::-1]))
            best = order[-1]
            ranking = tuple(float(v[best]) for v in key)
            if name not in chosen or ranking > chosen[name][0]:
                chosen[name] = ranking, policy
                fit_choices[name] = float(cuts[eligible[best]]), counts[eligible[best]].tolist()
    output = {}
    for name, (_, policy) in chosen.items():
        gate = policy.score(cal.base, release)
        chosen_cut, _, _ = best_cut(gate, cal, cal_masks, PREFERENCES[name], reference["calibration"])
        fit_cut, fit_hits = fit_choices[name]
        selected_cal = evaluate(first_flags(gate > chosen_cut, cal.valid), cal, cal_masks)
        output[name] = {
            "shape": asdict(policy), "cutoff": chosen_cut, "fit_cutoff": fit_cut,
            "fit_counts_near_combined_outside": fit_hits,
            "calibration": selected_cal,
        }
        print(name, fit_hits, selected_cal, flush=True)
    write_json(ROOT / "frozen_fusion.json", {
        "scope": "Select fusion shapes on 1482 OOF and a scalar cutoff on 150 independent calibration episodes.",
        "evaluation_seen": False,
        "grid_size": len(roster),
        "reference": reference,
        "weights_near_combined": PREFERENCES,
        "release_thresholds": release.tolist(),
        "score_file_sha256": {key: file_sha256(PRIOR / key) for key in
                              ("fit-oof-scores.jsonl.gz", "development-scores.jsonl.gz")},
        "candidates": output,
    })


if __name__ == "__main__":
    main()

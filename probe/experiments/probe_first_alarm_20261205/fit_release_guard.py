"""Search small paired onset/state rule changes with explicit V5 noninferiority."""
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from audit_calibration import published
from benchmark import ROOT, first_flags, load_development, thresholds, write_json


@dataclass(frozen=True)
class Branch:
    offset: float
    weak_guard: float
    rescue_floor: float
    rescue_support: float

    def above(self, signal, support, base):
        hard = signal.astype(np.float64) > base + 1e-6 + self.offset
        relative = signal.astype(np.float64) - base
        hard &= (relative > .08) | (support > self.weak_guard)
        extra = (relative > self.rescue_floor) & (support > self.rescue_support)
        return hard | extra


def channels(cohort):
    release = thresholds()
    v4, v3, f, active = cohort.base.transpose(2, 0, 1)
    return f, v4.astype(np.float64) - release[0], active, v3.astype(np.float64) - release[1], release


def forecasts(cohort, onset, state):
    f, v4, a, v3, release = channels(cohort)
    return (onset.above(f, v4, release[2]) | state.above(a, v3, release[3])) & cohort.valid


def coordinates(flags, max_step):
    return np.where(flags.any(axis=-1), flags.argmax(axis=-1), max_step)


def pair_counts(cohort, onset, states):
    f, v4, a, v3, release = channels(cohort)
    end = cohort.steps.shape[1]
    ticks_onset = np.stack([coordinates(r.above(f, v4, release[2]) & cohort.valid, end) for r in onset])
    ticks_active = np.stack([coordinates(r.above(a, v3, release[3]) & cohort.valid, end) for r in states])
    metrics = cohort.masks()
    windows = np.stack([np.pad(metrics[k], ((0, 0), (0, 1))) for k in ("near", "combined", "outside")])
    case_index = np.arange(len(cohort.ids))
    out = np.empty((len(onset), len(states), 3), dtype=np.int32)
    for j, onset_at in enumerate(ticks_onset):
        first = np.minimum(onset_at, ticks_active)
        out[j] = windows[:, case_index, first].sum(axis=-1).T
    return out


def rank_key(delta, near_weight):
    near, combined, outside = delta.T
    objective = near_weight * near + (1. - near_weight) * combined - .075 * outside
    return np.lexsort((combined, near, -outside, objective))


def main():
    fit, cal = (load_development(s) for s in ("fit", "calibration"))
    disabled = float("-inf")
    release = Branch(0., disabled, float("inf"), float("inf"))
    on = [release]
    active = [release]
    for offset, weak, rescue in product((-.025, 0., .025), (disabled, -.22, -.12, -.04),
                                        ((-1., float("inf")), (-.125, .10), (-.08, .05), (-.04, .01))):
        on.append(Branch(offset, weak, *rescue))
    for offset, weak, rescue in product((-.06, -.025, 0., .015), (disabled, -.10, -.04, -.01),
                                        ((-1., float("inf")), (-.13, .07), (-.06, .035), (-.02, .01))):
        active.append(Branch(offset, weak, *rescue))
    fit_counts, cal_counts = (pair_counts(data, on, active).reshape(-1, 3) for data in (fit, cal))
    for data in (fit, cal):
        current = forecasts(data, release, release)
        assert np.array_equal(first_flags(current, data.valid), first_flags(published(data) > 0, data.valid))
    ref_fit, ref_cal = fit_counts[0], cal_counts[0]
    fd, cd = fit_counts - ref_fit, cal_counts - ref_cal
    eligible_fit = np.flatnonzero((fd[:, 0] >= -3) & (fd[:, 1] >= -3) & (fd[:, 2] <= 0))
    candidates = {}
    for name, pref in (("发布阈值保留起点优先", .72), ("发布阈值保留合计优先", .35)):
        # Freeze a shortlist from OOF. Calibration can choose a safe operating rule,
        # including automatically retaining the published rule in absence of gains.
        fit_rank = rank_key(fd[eligible_fit], pref)
        roster = eligible_fit[fit_rank[-20:]]
        roster = np.unique(np.r_[roster, 0])
        ok = (cd[roster, 0] >= 0) & (cd[roster, 1] >= 0) & (cd[roster, 2] <= 0)
        permitted = roster[ok]
        chosen = int(permitted[rank_key(cd[permitted], pref)[-1]])
        if not np.any(cd[chosen]):
            chosen = 0
        i, j = divmod(chosen, len(active))
        def finite(row):
            return {k: float(v) if np.isfinite(v) else ("-inf" if v < 0 else "inf") for k, v in asdict(row).items()}
        candidates[name] = {"onset": finite(on[i]), "active": finite(active[j]),
                            "fit_delta_near_combined_outside": fd[chosen].tolist(),
                            "calibration_delta_near_combined_outside": cd[chosen].tolist(),
                            "used_release": chosen == 0}
        print(name, candidates[name]["calibration_delta_near_combined_outside"], "use release", chosen == 0)
    write_json(ROOT / "frozen_release_guard_followup.json", {
        "scope": "Small branch edits, first-alarm OOF shortlist and development noninferiority calibration.",
        "comparisons": len(on) * len(active), "candidates": candidates,
    })


if __name__ == "__main__":
    main()

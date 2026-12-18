"""Determine whether missed first alarms are preempted or absent at the frozen cutoff."""
from collections import Counter

import numpy as np
import torch

from benchmark import ROOT, first_flags, load_evaluation, read_json, write_json
from evaluate_frozen import data_and_traces


def main():
    torch.set_num_threads(3)
    cohort, logged = load_evaluation(features=True)
    traces, cutoffs = data_and_traces(cohort, logged)
    masks = cohort.masks()
    suite = read_json(ROOT / "results_first_alarm.json")["scores"]
    names = ("已发布 V5", "高收缩任务与阶段阈值校准", "多状态折外辅助读出",
             "V5 与阶段恢复头融合", "合计优先融合")
    above = {"原版 V3+V4": logged[..., 0]}
    above.update({name: (traces[name].astype(np.float64) > cutoffs[name]) & cohort.valid for name in names})
    first = {name: first_flags(signal, cohort.valid) for name, signal in above.items()}
    event_case = cohort.has_a
    categories = {}
    for name, signal in above.items():
        categories[name] = {}
        f = first[name]
        for key in ("near", "combined"):
            first_hit = (f & masks[key]).any(axis=1)
            later = (signal & masks[key]).any(axis=1) & ~first_hit
            outside_first = (f & masks["outside"]).any(axis=1)
            if int(first_hit.sum()) != suite[name][key]:
                raise ValueError(f"First-alarm audit does not reproduce {name} {key}")
            absent = event_case & ~(first_hit | later)
            categories[name][key] = {
                "first_hit": int(first_hit.sum()), "later_alarm_within_target": int(later.sum()),
                "of_later_alarm_has_outside_first": int((later & outside_first).sum()),
                "no_alarm_in_target_at_frozen_cutoff": int(absent.sum()),
            }
    key_cases = {}
    for name in names[1:]:
        base, candidate = first["已发布 V5"], first[name]
        policies = {}
        for window in ("near", "combined", "outside"):
            a = (base & masks[window]).any(axis=1)
            b = (candidate & masks[window]).any(axis=1)
            later = (above[name] & masks[window]).any(axis=1)
            summary = Counter()
            for t in np.flatnonzero(a ^ b):
                if a[t]:
                    summary["lost_first_but_later_still_crosses" if later[t] else "lost_threshold_crossing"] += 1
                if b[t]:
                    summary["gained_first_window_alarm"] += 1
            policies[window] = dict(summary)
        key_cases[name] = policies
    write_json(ROOT / "alarm_preemption_diagnostic.json", {
        "scope": "Diagnostic of sequence behavior beyond the reported first alarm. The 408 main metrics are unchanged.",
        "onto_each_frozen_method": categories, "changes_relative_to_released_v5": key_cases,
    })
    print("Separated first-alarm preemption from missing query evidence")


if __name__ == "__main__":
    main()

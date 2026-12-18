"""Replay score-only probes on existing fixed-midpoint adaptive observations."""
import json

import numpy as np

from audit_calibration import published
from benchmark import Cohort, NIGHT, PRIOR, ROOT, evaluate, first_flags, read_json, read_rows, thresholds, write_json
from fit_context_thresholds import apply_offsets
from fit_normal_profile import NormalProfile
from fit_score_fusion import Fusion
from fit_temporal_gate import TemporalGate


def load():
    traces = {row["id"]: row["rows"] for path in ROOT.glob("dense_replay/*.jsonl.gz") for row in read_rows(path)}
    arm = "uniform_observe"
    with (NIGHT / "annotation/merged/rollouts.jsonl").open() as source:
        labels = {r["id"]: r["automated_control_record"] for r in map(json.loads, source) if r["arm"] == arm}
    if len(traces) != 408 or traces.keys() != labels.keys():
        raise ValueError("Retained dense capture/label roster mismatch")
    ids = sorted(traces)
    shape = (len(ids), max(map(len, traces.values())))
    times = np.full(shape, -1, dtype=np.int32)
    readings = np.zeros((*shape, 4), dtype=np.float32)
    original_alarm = np.zeros(shape, dtype=bool)
    released_v5 = np.zeros(shape, dtype=bool)
    case_ids = []
    for i, path in enumerate(ids):
        round_name, _, task, selector, layout = path.split("/")
        case_ids.append(f"{round_name}_{task}_s{selector.removeprefix('selector')}_l{layout.removeprefix('layout')}")
        track = np.asarray(traces[path])
        n = len(track)
        times[i, :n] = track[:, 0]
        if times[i, 0] != 0 or not np.isin(np.diff(times[i, :n]), (10, 15, 25, 40, 50)).all():
            raise ValueError(f"Unexpected fixed-midpoint replay clock in {path}")
        readings[i, :n] = track[:, 1:5]
        original_alarm[i, :n] = track[:, 6]
        released_v5[i, :n] = track[:, 5]
    cohort = Cohort(case_ids, times, readings, [labels[case]["events"] for case in ids],
                    np.full(len(ids), "state_rule"), np.zeros(len(ids), dtype=bool), np.full(len(ids), -1), {}, ids)
    return cohort, original_alarm, released_v5


def main():
    cohort, alarm, v5 = load()
    original = "原运行 V3+V4 行为报警"
    traces = {original: first_flags(alarm, cohort.valid), "已发布 V5": first_flags(v5, cohort.valid)}
    cutoff = thresholds()
    for family in ("fusion", "context", "normal", "temporal"):
        for name, row in read_json(ROOT / f"frozen_{family}.json")["candidates"].items():
            if family in ("fusion", "context"):
                fused = Fusion(**row["base_shape" if family == "context" else "shape"])
                score = fused.score(cohort.base, cutoff)
                if family == "context":
                    score = apply_offsets(score, cohort, row["task_shift"], row["phase_shift"])
            elif family == "normal":
                model = NormalProfile(*row["settings"], shift_basis=row["shift_basis"])
                score = model.score(cohort, row["bias"])
            else:
                score = TemporalGate(**row["shape"]).score(cohort.base, cohort.steps, cutoff)
            traces[name] = first_flags(score.astype(np.float64) > row["cutoff"], cohort.valid)
    masks = cohort.masks()
    output = {name: evaluate(alarm, cohort, masks) for name, alarm in traces.items()}
    prior = read_json(PRIOR / "first_alarm_comparison.json")["uniform_observe"]
    metrics = ("near", "combined", "outside")
    if any(output[original][key] != prior[key] for key in metrics):
        raise ValueError(f"Archived dense original alarms did not reproduce: {output[original]}")
    if not np.array_equal(traces["已发布 V5"], first_flags(published(cohort) > 0, cohort.valid)):
        raise ValueError("Archived V5 alarms and score cutoffs disagree")
    write_json(ROOT / "archived_dense_conditioned_replay.json", {
        "scope": "Shadow replay on fixed-midpoint capture schedule from original V3+V4; timing and acted trajectories retained.",
        "warning": "A replacement policy would change its own queries and shadow transition. This analysis measures scores on the archived observations.",
        "scores": output,
    })
    print("All 408 archived midpoint trajectories and original first alarms verified")


if __name__ == "__main__":
    main()

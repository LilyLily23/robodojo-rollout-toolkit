"""Calibrate threshold sensitivity to layout and round, using development only."""
import argparse
from collections import defaultdict

import numpy as np

from benchmark import (ROOT, METRIC_NAMES, OUTSIDE_BUDGET, evaluate, first_flags,
                       load_development, read_json, threshold_curve, thresholds, write_json)
from fit_score_fusion import Fusion, best_cut


def cutoff_for(score, valid, masks, ids, positive):
    chosen = {key: masks[key][ids] for key in (*METRIC_NAMES, "valid")}
    cut, counts = threshold_curve(score[ids], chosen)
    accepted = np.flatnonzero(counts[:, 2] <= int(OUTSIDE_BUDGET * len(ids)))
    values = counts[accepted]
    utility = (.59 * values[:, 0] + .41 * values[:, 1]) / max(int(positive[ids].sum()), 1)
    rank = np.lexsort((values[:, 1], values[:, 0], -values[:, 2], utility))
    return float(cut[int(accepted[rank[-1]])])


def published(cohort):
    return (cohort.base[..., 2:] - thresholds()[2:] - 1e-6).max(axis=-1)


def variant_scores(cal):
    found = {"已发布 V5": published(cal)}
    configs = {}
    fusion = read_json(ROOT / "frozen_fusion.json")
    for name, row in fusion["candidates"].items():
        found[name] = Fusion(**row["shape"]).score(cal.base, thresholds())
        configs[name] = row
    for family in ("first_alarm", "context", "phase", "matching", "paired", "multistate"):
        with np.load(ROOT / f"{family}_calibration_scores.npz", allow_pickle=False) as raw:
            found.update({name: raw[name].astype(np.float64) for name in raw.files})
        configs.update(read_json(ROOT / f"frozen_{family}.json")["candidates"])
    return found, configs


def layout_groups(cal):
    boxes = defaultdict(list)
    for i, case in enumerate(cal.ids):
        boxes[case.split("_", 1)[1]].append(i)
    if not all(len(indices) == 2 for indices in boxes.values()):
        raise ValueError("Calibration layouts should each include both rounds")
    return np.asarray(list(boxes.values()))


def bootstrap(score, cal, masks, n):
    groups = layout_groups(cal)
    rng = np.random.default_rng(4917)
    cutoffs = np.zeros(n, dtype=np.float64)
    rows = np.zeros((n, 3), dtype=np.float64)
    for index, trial in enumerate(rng.integers(len(groups), size=(n, len(groups)))):
        train = groups[trial].ravel()
        oob = groups[np.setdiff1d(np.arange(len(groups)), trial)].ravel()
        cut = cutoff_for(score, cal.valid, masks, train, cal.has_a)
        cutoffs[index] = cut
        flags = first_flags(score[oob] > cut, cal.valid[oob])
        den = (cal.has_a[oob].sum(), cal.has_a[oob].sum(), len(oob))
        rows[index] = [float((flags & masks[name][oob]).sum()) / max(int(d), 1)
                       for name, d in zip(METRIC_NAMES, den, strict=True)]
    names = (.05, .50, .95)
    return {
        "cutoff_quantiles": np.quantile(cutoffs, names).tolist(),
        "leave_unsampled_layouts_out_quantiles": {
            name: np.quantile(rows[:, j], names).tolist() for j, name in enumerate(METRIC_NAMES)
        },
    }


def conservative_round_cut(scores, cal, masks):
    valid = cal.valid
    cuts, counts = threshold_curve(scores, masks)
    groups = [np.array([case.startswith(round_id) for case in cal.ids]) for round_id in ("round-03", "round-04")]
    allowed = np.flatnonzero(counts[:, 2] <= int(OUTSIDE_BUDGET * len(cal.ids)))
    rank = None
    for index in allowed:
        predictions = first_flags(scores > cuts[index], valid)
        rates = []
        for include in groups:
            outside = (predictions[include] & masks["outside"][include]).sum()
            if outside > int(OUTSIDE_BUDGET * include.sum()):
                break
            near = (predictions[include] & masks["near"][include]).sum()
            combined = (predictions[include] & masks["combined"][include]).sum()
            rates.append(float((.59 * near + .41 * combined) / max(int(cal.has_a[include].sum()), 1)))
        if len(rates) == 2:
            value = (min(rates), float(np.mean(rates)), -int(counts[index, 2]), int(counts[index, 0]))
            if rank is None or value > rank[0]:
                rank = (value, float(cuts[index]))
    if rank is None:
        raise ValueError("No cutoff meeting within-round budget")
    return rank[1]


def anchored_blend(traces, configs, masks, weights):
    transform = {}
    value = 0.
    for name, weight in weights.items():
        trace = traces[name]
        cut = configs.get(name, {}).get("cutoff", 0.)
        part = trace[masks["valid"]]
        scale = max(float(np.quantile(part, .75) - np.quantile(part, .25)), .001)
        transform[name] = {"weight": weight, "cutoff": cut, "scale": scale}
        value += weight * np.clip((trace - cut) / scale, -4., 4.)
    return value, transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1800)
    args = parser.parse_args()
    calibration = load_development("calibration")
    masks = calibration.masks()
    traces, configs = variant_scores(calibration)
    baseline = evaluate(first_flags(traces["已发布 V5"] > 0, calibration.valid), calibration, masks)
    for name, data in traces.items():
        cut = configs.get(name, {}).get("cutoff", 0.)
        if name in configs:
            direct = evaluate(first_flags(data.astype(np.float64) > cut, calibration.valid), calibration, masks)
            if direct != configs[name]["calibration"]:
                raise ValueError(f"Calibration trace mismatches frozen {name}: {direct} vs {configs[name]['calibration']}")
    record = {}
    rules = {
        "V5 跨轮重校准": {"已发布 V5": 1.},
        "V5 与阶段恢复头融合": {"已发布 V5": .55, "阶段匹配首报排序与恢复头": .45},
        "多状态与配对辅助融合": {"多状态折外辅助读出": .55, "同阶段正负配对辅助探针": .45},
        "V4/V5 融合与近邻补充": {"合计优先融合": .60, "同阶段近邻辅助探针": .40},
    }
    selection = {}
    for name, weights in rules.items():
        value, transform = anchored_blend(traces, configs, masks, weights)
        cut = conservative_round_cut(value, calibration, masks)
        selected = evaluate(first_flags(value > cut, calibration.valid), calibration, masks)
        selection[name] = {"components": transform, "cutoff": cut, "calibration": selected}
        traces[name] = value
        print(name, selected, flush=True)
    write_json(ROOT / "frozen_robust.json", {
        "evaluation_seen": False, "candidates": selection,
        "protocol": "Both rounds and pooled calibration must pass the outside budget; choose worst-round hit utility.",
    })
    for name, value in traces.items():
        record[name] = bootstrap(value.astype(np.float64, copy=False), calibration, masks, args.samples)
        print(f"Completed calibration sensitivity: {name}", flush=True)
    write_json(ROOT / "calibration_resampling.json", {
        "protocol": "Calibration layout bootstrap, selecting cutoffs on each resample and scoring unsampled layouts.",
        "repeats": args.samples, "baseline_calibration": baseline, "bootstrap": record,
    })


if __name__ == "__main__":
    main()

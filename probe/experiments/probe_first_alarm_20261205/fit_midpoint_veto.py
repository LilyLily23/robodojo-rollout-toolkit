"""Cross-fit a veto for weak midpoint-only alarms without changing base plans."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from benchmark import ROOT, read_json, write_json
from cadence_transfer import case_key, compare_by_layout, count, evaluate, load
from evaluate_physical_features import capture, predictions, reference_profiles

SUPPORT = ("高收缩任务与阶段阈值校准", "多状态折外辅助读出", "V5 与阶段恢复头融合",
           "中层上下文起点校正", "中层多视角阶段补充", "阶段匹配首报排序与恢复头")


@dataclass(frozen=True)
class Rule:
    model: str
    support_cutoff: float
    bypass_margin: float
    use_q50_state_at_boundary: bool


def first_cut(row, dense, boundary, strong, corroboration, rule):
    j = 0
    for i, query in enumerate(row["capture"]):
        t = query["t"]
        if t % 50 == 0:
            alarms = boundary[j] if rule.use_q50_state_at_boundary else dense[i]
            j += 1
        else:
            alarms = dense[i] and (strong[i] > rule.bypass_margin or corroboration[i] > rule.support_cutoff)
        if alarms:
            return t
    return None


def load_scores(trace_root, feature_root, plan_file, partial):
    plan = {case_key(r): r for r in read_json(ROOT / plan_file)["full_development"]}
    rows = load(trace_root, "q25", plan)
    features = capture(feature_root, "q25", rows)
    keys = sorted(features)
    if not keys or (not partial and len(keys) != len(plan)):
        raise ValueError("Incomplete midpoint-veto comparison")
    bank = reference_profiles()
    _, reference, (readings, cuts) = predictions(rows, features, keys, False, bank)
    _, boundary, (bscore, _) = predictions(rows, features, keys, True, bank)
    offsets = {name: readings[name] - cuts[name] for name in SUPPORT}
    return rows, keys, readings["已发布 V5"], bscore["已发布 V5"], offsets, reference["已发布 V5"], boundary["已发布 V5"]


def votes(rows, keys, f, boundary, offsets, bank_scale, rule):
    alternative = []
    for i, key in enumerate(keys):
        score = f[i]
        aux = offsets[rule.model][i] / bank_scale[rule.model]
        first = first_cut(rows[key], score > 0, boundary[i] > 0, score, aux, rule)
        alternative.append(evaluate(rows[key]["truth"]["events"], first))
    return np.asarray(alternative, dtype=int)


def choose(options, dense, working, outside_budget):
    difference = (options[:, working, 1:] - dense[working, 1:]).sum(axis=1)
    near, combined, outside = difference.T
    use = np.flatnonzero((near >= 0) & (combined >= 0) & (outside <= outside_budget))
    score = 1.8 * near[use] + combined[use] - .65 * outside[use]
    chosen = int(use[np.lexsort((-use, -outside[use], score))[-1]])
    return chosen, difference[chosen].tolist()


def freeze(rows, keys, f, boundary, offsets, dense, raw_boundary):
    # Shared scale conventions are fixed prior to layout folds. Scales are computed
    # from the fitting side of each fold when selecting a standardized rule.
    grouped = defaultdict(list)
    for i, key in enumerate(keys):
        grouped[key[1:]].append(i)
    pool = [None] + [Rule(*q) for q in product(SUPPORT, (-.25, -.08, 0.),
                                               (.09, .18, .28), (False, True))]
    all_data = np.ones(len(keys), dtype=bool)
    def estimate(keep):
        scale = {}
        for name, x in offsets.items():
            observed = np.concatenate([x[i, :len(rows[keys[i]]["capture"])] for i in np.flatnonzero(keep)])
            scale[name] = max(float(np.percentile(observed, 90) - np.percentile(observed, 10)), .001)
        return scale
    def assess(scale):
        return np.stack([dense] + [votes(rows, keys, f, boundary, offsets, scale, rule) for rule in pool[1:]])
    held = dense.copy()
    for blocks in grouped.values():
        keep = all_data.copy()
        keep[blocks] = False
        points = assess(estimate(keep))
        chosen, _ = choose(points, dense, keep, 0)
        held[blocks] = points[chosen, blocks]
    scale = estimate(all_data)
    chosen, dev_delta = choose(assess(scale), dense, all_data, 0)
    write_json(ROOT / "frozen_midpoint_veto_development.json", {
        "scope": "Original q25 development layouts only, frozen before the third observation-only physical arm was scored.",
        "rule": None if chosen == 0 else asdict(pool[chosen]), "scale": scale, "development_delta": dev_delta,
        "dense_v5": count(dense), "boundary_v5": count(raw_boundary), "veto_crossfit": count(held),
        "veto_vs_dense_paired_intervals_pp": compare_by_layout(keys, dense, held),
    })
    print("Midpoint veto selected against dense V5 and locked")


def apply(rows, keys, f, boundary, offsets, dense, raw_boundary, output):
    registry = read_json(ROOT / "frozen_midpoint_veto_development.json")
    item = registry["rule"]
    if item is None:
        veto = dense
    else:
        veto = votes(rows, keys, f, boundary, offsets, registry["scale"], Rule(**item))
    write_json(output, {
        "scope": "Fixed midpoint veto transferred from q25 development; evaluation on new-seed layout contrast.",
        "rule": item, "dense_v5": count(dense), "boundary_v5": count(raw_boundary), "veto": count(veto),
        "veto_vs_dense_paired_intervals_pp": compare_by_layout(keys, dense, veto),
    })
    print("Frozen midpoint veto evaluated on the separately captured trajectories")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("traces", type=Path)
    cli.add_argument("features", type=Path)
    cli.add_argument("--new-seed-output", type=Path)
    cli.add_argument("--partial", action="store_true")
    args = cli.parse_args()
    plan = "q50_new_seed_plan.json" if args.new_seed_output else "q25_development_plan.json"
    torch.set_num_threads(3)
    data = load_scores(args.traces, args.features, plan, args.partial)
    if args.new_seed_output:
        apply(*data, args.new_seed_output)
    else:
        freeze(*data)


if __name__ == "__main__":
    with threadpool_limits(6):
        main()

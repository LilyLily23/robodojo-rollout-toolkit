"""Analyze plan disagreement at supplemental queries, with layouts left out."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from benchmark import ROOT, read_json, thresholds, write_json
from cadence_transfer import case_key, compare_by_layout, count, evaluate, first_alarm, load

QUANTILES = (.80, .90, .95, .98)


def phase(t):
    return int(np.searchsorted([200, 450], t, side="right"))


def safe_window(t, events):
    return not any(e["a"] - 75 <= t and (e.get("b") is None or t < e["b"] + 50) for e in events)


def normal_bank(train):
    bank = defaultdict(list)
    for key, row in train:
        for q in row["capture"]:
            overlap = q["overlap_action_mse"]
            t = q["t"]
            if overlap is not None and t % 50 and safe_window(t, row["truth"]["events"]):
                bank[key[1], phase(t)].append(overlap)
                bank[key[1], -1].append(overlap)
    return bank


def conditional_levels(bank, task, tick):
    evidence = bank.get((task, phase(tick)), [])
    prior = bank.get((task, -1), [])
    if len(prior) < 5:
        return np.full(len(QUANTILES), np.inf)
    quantiles = np.quantile(prior, QUANTILES)
    if len(evidence) < 5:
        return quantiles
    weight = len(evidence) / (len(evidence) + 20.)
    return weight * np.quantile(evidence, QUANTILES) + (1. - weight) * quantiles


def triggers(key, row, bank, release):
    table = {}
    times = []
    for q in row["capture"]:
        t = q["t"]
        if t % 50 == 0 or q["overlap_action_mse"] is None:
            continue
        level = q["overlap_action_mse"] >= conditional_levels(bank, key[1], t)
        margin = max(q["dense"][0] - release[2], q["dense"][1] - release[3])
        times.append((t, level, margin))
    for index, support in product(range(len(QUANTILES)), (-np.inf, -.10, -.04, .0)):
        table[index, support] = next((t for t, level, margin in times if level[index] and margin > support), None)
    return table


def earlier(base, supplement):
    return min((t for t in (base, supplement) if t is not None), default=None)


def votes(rows, levels, release):
    out = defaultdict(list)
    for key, row in rows:
        default = first_alarm(row["capture"], "boundary")
        truth = row["truth"]["events"]
        out[None].append(evaluate(truth, default))
        for setting, candidate in triggers(key, row, levels, release).items():
            out[setting].append(evaluate(truth, earlier(default, candidate)))
    return out


def calibrate(options):
    base = np.asarray(options[None]).sum(0)
    selected = None
    best = (0, 0)
    for setting, vote in options.items():
        _, near, combined, outside = np.asarray(vote).sum(0) - base
        if outside <= 0 and near >= 0 and combined >= 0:
            quality = (2 * near + combined, -outside)
            if quality > best:
                best, selected = quality, setting
    return selected


def diagnostics(rows, bank):
    total = defaultdict(list)
    for key, row in rows:
        events = row["truth"]["events"]
        for q in row["capture"]:
            t, overlap = q["t"], q["overlap_action_mse"]
            if t % 50 == 0 or overlap is None:
                continue
            region = [any(e["a"] - 50 <= t < e["a"] - 10 for e in events),
                      any(e["a"] + 25 <= t and (e.get("b") is None or t < e["b"]) for e in events),
                      safe_window(t, events)]
            high = overlap >= conditional_levels(bank, key[1], t)[1]
            for k, keep in zip(("strict_lead", "sustained", "outside_guard"), region, strict=True):
                if keep:
                    total[k].append(bool(high))
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    params = parser.parse_args()
    plan = {case_key(row): row for row in read_json(ROOT / "q25_development_plan.json")["full_development"]}
    raw = load(params.root, "q25", plan)
    if raw.keys() != plan.keys():
        raise ValueError("Action-overlap diagnostic requires all prespecified q25 development runs")
    keys = sorted(raw)
    grouped = defaultdict(list)
    for i, key in enumerate(keys):
        grouped[key[1:]].append(i)
    baseline = [None] * len(keys)
    alternative = [None] * len(keys)
    outcome = defaultdict(list)
    choices = []
    release = thresholds()
    for layout, indices in grouped.items():
        test = [(keys[i], raw[keys[i]]) for i in indices]
        train = [(key, raw[key]) for i, key in enumerate(keys) if i not in indices]
        bank = normal_bank(train)
        selected = calibrate(votes(train, bank, release))
        votes_held = votes(test, bank, release)
        for j, i in enumerate(indices):
            baseline[i] = votes_held[None][j]
            alternative[i] = votes_held[selected][j]
        for name, results in diagnostics(test, bank).items():
            if results:
                outcome[name].append({"layout": list(layout), "rate": float(np.mean(results)), "queries": len(results)})
        level, support = (None, None) if selected is None else selected
        choices.append({"layout": list(layout), "quantile": None if level is None else QUANTILES[level],
                        "v5_support": support if support is None or np.isfinite(support) else "unrestricted"})
    write_json(ROOT / "action_overlap_development.json", {
        "scope": "Same q25-executed paths and within-task/phase normalization from other development layouts.",
        "baseline": count(baseline), "crossfit_overlap_supplement": count(alternative),
        "paired_intervals_pp": compare_by_layout(keys, baseline, alternative),
        "above_normal_q90_by_phase": {k: {"equal_layout_rate": float(np.mean([x["rate"] for x in v])),
                                         "by_layout": v} for k, v in outcome.items()}, "choices": choices,
    })
    print("Q25 action disagreement diagnostics and held-layout alarm audit archived")


if __name__ == "__main__":
    main()

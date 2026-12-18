#!/usr/bin/env python3
"""Test train-only transient negatives and reserve one control step for the command."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from data import (ARCHIVE, BENCHMARK, HERE, REFERENCES, TRAIN, VISUAL, checked_file, counts, inventory,
                  require, sha256_file, train_layouts, write_jsonl)
from capture_data import write_json
from evaluate import (BUDGET, case_row, comparisons, fold_plan, score_digest, score_rows, select_route,
                      summarize_route, threshold, verify_prefix)
from learn import SPECS, fit_dispatch, fit_lstm, fit_method, readout_factory
from race import freeze, read_frozen, source_receipt


METHODS = ("existing-logreg", "tug-next", "tug-next-matched", "tug-next-matched-transient")
BASELINE = "existing-logreg__direct"


def settled_negatives(captures, refs):
    from monitor import tower_state

    allowed = train_layouts()
    result = {}
    for cap in captures:
        source = refs[cap.id]
        if source["label_source"] == VISUAL or source["target"] != "negative" or not source["success"]:
            continue
        require(cap.split == "train" and cap.layout in allowed[cap.selector], f"{cap.id}: truth is train-only")
        path = checked_file(cap.folder, cap.receipt, "objstate.npz")
        with np.load(path, allow_pickle=False) as states:
            active, shift, drop, upright, speed, spin = tower_state(*(states[field] for field in
                ("rigid_pos", "rigid_quat", "rigid_linvel", "rigid_angvel")))
        movement = ((drop >= .006) | ((shift >= .015) & (upright < .98)) | ((speed > .08) & (spin > 1.2)))
        moved = (active & movement).any(axis=1)
        runs = np.flatnonzero(np.diff(np.r_[False, moved, False])).reshape(-1, 2)
        settled = [[int(first + 1), int(stop)] for first, stop in runs if 3 <= stop - first <= 25
                   and stop + 12 <= len(moved) and not moved[stop:stop + 12].any()]
        if settled:
            result[cap.id] = {"id": cap.id, "layout": cap.layout, "selector": cap.selector, "round": cap.round,
                              "split": cap.split, "objstate_sha256": source["objstate_sha256"],
                              "temporary_excursions": settled}
    return result


def dispatch_variants(train, refs, signals):
    early_refs = dict(refs)
    for cap in train:
        ref = refs[cap.id]
        if ref["window"] is not None:
            left, right = ref["window"]
            early_refs[cap.id] = {**ref, "window": [left, right - 1] if left < right else None}
    slot = fit_dispatch(train, refs, signals)["slot"]
    command = fit_dispatch(train, early_refs, signals)["slot"]
    return {"direct": None, "slot": slot, "command": command | {"command_reserve_steps": 1}}


def model_for(name, train, refs, reinforced, phases, signals, args):
    if name in SPECS:
        return fit_method(name, train, refs, phases, signals, args.epochs, args.torch_threads)
    use_recovered = name.endswith("-transient")
    spec = replace(SPECS["tug-next"], design="hard")
    model = fit_lstm(train, reinforced if use_recovered else refs, signals, spec, args.epochs, args.torch_threads)
    return model | {"training_variant": spec.__dict__ | {"expanded_transient_proxy": use_recovered}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=TRAIN)
    parser.add_argument("--references", type=Path, default=REFERENCES)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args()
    started = perf_counter()
    out = args.output_dir.resolve()
    require(HERE in out.parents, "Development outputs must be under the probe race directory")
    out.mkdir()
    captures, visual, refs, phases, signals, inputs = inventory(args.manifest, args.references, args.archive, out)
    transients = settled_negatives(captures, refs)
    require(transients, "No qualifying settled proxy disturbances")
    transient_file = out / "train-transient-negatives.jsonl"
    write_jsonl(transient_file, transients.values())
    inputs["supplemental_transients"] = {"path": str(transient_file), "sha256": sha256_file(transient_file)}
    reinforced = refs | {key: {**refs[key], "transient_proxy_excursion_steps": [left for left, _ in row["temporary_excursions"]]}
                         for key, row in transients.items()}
    reviewed = [refs[cap.id] for cap in visual]
    print(f"verified {len(captures)} train episodes, {len(transients)} transient geometry negatives", flush=True)
    all_cases, all_points, folds = {}, {}, []
    for plan in fold_plan(visual, refs):
        fold, held, calibration = plan["fold"], plan["test"], plan["cal"]
        blocked = plan["test_keys"] | plan["cal_keys"]
        train = [cap for cap in captures if cap.layout_key not in blocked]
        require(plan["test_keys"].isdisjoint(plan["cal_keys"]), "Development grouping overlaps")
        dispatch = dispatch_variants(train, refs, signals)
        details = {"fold": fold, "split_seed": plan["split_seed"], "test_layouts": sorted(plan["test_keys"]),
                   "calibration_layouts": sorted(plan["cal_keys"]), "train_layouts": sorted({cap.layout_key for cap in train}),
                   "test_ids": [cap.id for cap in held], "calibration_ids": [cap.id for cap in calibration],
                   "transient_fit_episodes": sum(cap.id in transients for cap in train), "fits": {}, "thresholds": {}}
        for name in METHODS:
            clock = perf_counter()
            model = model_for(name, train, refs, reinforced, phases, signals, args)
            predictions = score_rows(held + calibration, signals, readout_factory, model, dispatch)
            for mode, rows in predictions.items():
                key = f"{name}__{mode}"
                cutoff = threshold(calibration, rows)
                details["thresholds"][key] = cutoff
                all_cases.setdefault(key, {}).update({cap.id: case_row(refs[cap.id], rows[cap.id], cutoff, fold) for cap in held})
                all_points.setdefault(key, {}).update({cap.id: rows[cap.id] for cap in held})
            details["fits"][name] = {"fit": model.get("fit", model.get("readout", {}).get("fit")),
                                     "seconds": perf_counter() - clock}
            print(f"fold {fold} {name} {perf_counter() - clock:.1f}s", flush=True)
        folds.append(details)
    ids = {cap.id for cap in visual}
    require(all(cases.keys() == ids for cases in all_cases.values()), "Incomplete layout-held-out case coverage")
    metrics = {route: summarize_route(reviewed, cases, all_points[route]) for route, cases in all_cases.items()}
    selection, within_budget = select_route(metrics)
    details = out / "development-predictions"
    details.mkdir()
    for route, values in metrics.items():
        values["vs_existing_logreg"] = comparisons(reviewed, all_cases[route], all_cases[BASELINE])
        values["vs_tug_next_same_timing"] = comparisons(reviewed, all_cases[route], all_cases[f"tug-next__{route.split('__')[1]}"])
        values["vs_same_readout_direct"] = comparisons(reviewed, all_cases[route], all_cases[f"{route.split('__')[0]}__direct"])
        path = details / f"{route}.jsonl"
        write_jsonl(path, (row | {"test_fold": all_cases[route][key]["fold"]} for key, row in all_points[route].items()))
        values["points_sha256"] = score_digest(all_points[route])
        values["prediction_file_sha256"] = sha256_file(path)
        print(f"{route}: timely {values['timely_recall']['numerator']}/{values['timely_recall']['denominator']} "
              f"command in window {values['command_in_window']['numerator']}/{values['command_in_window']['denominator']} "
              f"false {values['episode_false_alarm']['numerator']}/{values['episode_false_alarm']['denominator']}", flush=True)
    output_models = out / "frozen"
    output_models.mkdir()
    full_dispatch = dispatch_variants(captures, refs, signals)
    sources = source_receipt()
    this_source = {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__))}
    inputs["iteration_fit_source"] = this_source
    receipts, fitted = {}, {}
    for route in dict.fromkeys((selection, "tug-next__command", "tug-next-matched-transient__command")):
        name, mode = route.split("__", 1)
        if name not in fitted:
            fitted[name] = model_for(name, captures, refs, reinforced, phases, signals, args)
        scheduler = full_dispatch[mode]
        model = freeze(output_models, route, fitted[name], scheduler, captures[0].policy_signature, inputs, sources)
        frozen = read_frozen(model)
        start = readout_factory(frozen["readout"])
        queries = sum(verify_prefix(cap, signals[cap.id], start, {mode: scheduler}) for cap in visual)
        receipts[route] = {"model_path": str(model), "sha256": sha256_file(model), "prefix_episodes": len(visual),
                           "prefix_queries": queries, "weights": frozen["readout"].get("weights")}
    report = {
        "evidence": "layout-held-out visual development", "dev_budget": BUDGET, "refs": reviewed,
        "development": counts(visual, refs), "transient_source": this_source, "inputs": inputs,
        "transient_episodes": len(transients), "transient_layouts": len({(item['selector'], item['layout']) for item in transients.values()}),
        "folds": folds, "metrics": metrics, "cases": all_cases, "selection": selection,
        "any_candidate_within_empirical_budget": within_budget, "frozen": receipts,
        "wall_seconds": perf_counter() - started,
    }
    write_json(out / "report.json", report)
    print(f"selected {selection}; {perf_counter() - started:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()

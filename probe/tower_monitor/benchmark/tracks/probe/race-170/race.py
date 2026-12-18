#!/usr/bin/env python3
"""Fit grouped train-only candidates or replay one frozen probe on a feature manifest."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy

from data import (ARCHIVE, BENCHMARK, HERE, REFERENCES, TRAIN, counts, inventory, load_captures,
                  load_signals, require, sha256_file, write_jsonl)
from capture_data import write_json
from evaluate import (BOOTSTRAP_DRAWS, BUDGET, case_row, comparisons, fold_plan, score_digest, score_rows,
                      select_route, summarize_route, threshold, verify_prefix)
from learn import SPECS, fit_dispatch, fit_method, readout_factory
from run import freeze_model

SCHEMA = "tower-probe-race-170/v1"
BASELINE = "existing-logreg__direct"
FAST = [name for name, spec in SPECS.items() if spec.family != "lstm"]
DISPATCH_MODELS = {"existing-logreg", "layout-logreg", "hard-logreg", "hard-window-logreg",
                   "hard-action-logreg", "hard-joint-logreg", "tug-next"}


def source_receipt():
    capture = BENCHMARK / "collection" / "capture"
    files = [*(HERE / name for name in ("data.py", "evaluate.py", "learn.py", "race.py")),
             *(HERE.parent / name for name in ("run.py", "capture_data.py", "models.py", "serial_budget.py")),
             *(BENCHMARK / name for name in ("score.py", "compare.py")), BENCHMARK.parent / "monitor.py",
             capture / "contract.py", capture / "validate.py"]
    return {str(path.relative_to(BENCHMARK.parent)): sha256_file(path) for path in files}


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {name: plain(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def freeze(output, route, model, scheduler, signature, inputs, sources):
    clean = dict(model)
    state = clean.pop("state", None)
    if state is not None:
        weights = output / f"{route}.weights.npz"
        with weights.open("xb") as stream:
            np.savez_compressed(stream, **state)
        clean["weights"] = {"name": weights.name, "sha256": sha256_file(weights)}
    path = output / f"{route}.model.json"
    method, mode = route.split("__", 1)
    write_json(path, plain({"schema": SCHEMA, "method": method, "mode": mode, "policy_signature": signature,
                            "fit_scope": "train-layouts", "readout": clean, "scheduler": scheduler,
                            "inputs": {name: entry["sha256"] for name, entry in inputs.items()},
                            "source_sha256": sources,
                            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}))
    return path


def read_frozen(path):
    model = json.loads(path.read_text())
    require(model["schema"] == SCHEMA and model["fit_scope"] == "train-layouts", "Invalid frozen model schema")
    require(model["source_sha256"] == source_receipt(), "Frozen model source fingerprint has changed")
    readout = model["readout"]
    if "weights" in readout:
        descriptor = readout["weights"]
        require(Path(descriptor["name"]).name == descriptor["name"], "Invalid frozen weights filename")
        filename = path.with_name(descriptor["name"])
        require(sha256_file(filename) == descriptor["sha256"], "Frozen weights fingerprint has changed")
        with np.load(filename, allow_pickle=False) as arrays:
            readout["state"] = {key: arrays[key] for key in arrays.files}
    if readout["family"] == "lstm":
        readout["center"] = np.asarray(readout["center"], dtype=np.float32)
        readout["scale"] = np.asarray(readout["scale"], dtype=np.float32)
    return model


def predict(args):
    model = read_frozen(args.model)
    captures = load_captures(args.manifest)
    require(all(cap.policy_signature == model["policy_signature"] for cap in captures), "Frozen policy signature mismatch")
    signals = load_signals(captures)
    rows = score_rows(captures, signals, readout_factory, model["readout"], {model["mode"]: model["scheduler"]})[model["mode"]]
    digest, inputs = sha256_file(args.model), sha256_file(args.manifest)
    write_jsonl(args.output, ({**row, "method": model["method"], "mode": model["mode"], "model_sha256": digest,
                               "manifest_sha256": inputs, "fit_scope": model["fit_scope"],
                               "input": "paired_pi05_action_expert_hidden_and_planned_commands"} for row in rows.values()))
    if args.verify_prefix:
        start = readout_factory(model["readout"])
        checked = [verify_prefix(cap, signals[cap.id], start, {model["mode"]: model["scheduler"]})
                   for cap in captures if len(cap.query_step) > 1]
        print(f"prefix and episode termination checks: {len(checked)} episodes, {sum(checked)} prefix queries")
    print(f"predict: {len(rows)} episodes, {sum(len(row['points']) for row in rows.values())} points; "
          f"manifest {inputs}; points {score_digest(rows)}")


def experiment(args):
    started = perf_counter()
    out = args.output_dir.resolve()
    require(HERE in out.parents, "Development outputs must be under the probe race directory")
    out.mkdir()
    methods = args.methods or (list(SPECS) if args.suite == "all" else FAST)
    require(len(set(methods)) == len(methods) and "existing-logreg" in methods,
            "Use distinct methods including the existing logistic baseline")
    captures, visual, refs, phases, signals, inputs = inventory(args.manifest, args.references, args.archive, out)
    print(f"verified {len(captures)} train episodes, {len(visual)} reviewed; {perf_counter() - started:.1f}s", flush=True)
    reviewed = [refs[cap.id] for cap in visual]
    write_jsonl(out / "training-pool-targets.jsonl", refs.values())
    inputs["training_pool_targets"] = {"path": str(out / "training-pool-targets.jsonl"),
                                      "sha256": sha256_file(out / "training-pool-targets.jsonl")}
    plans = fold_plan(visual, refs)
    all_cases, all_points, fold_results = {}, {}, []
    for plan in plans:
        fold, held, calibration = plan["fold"], plan["test"], plan["cal"]
        blocked = plan["test_keys"] | plan["cal_keys"]
        train = [cap for cap in captures if cap.layout_key not in blocked]
        require(plan["test_keys"].isdisjoint(plan["cal_keys"]), "Development grouping overlaps")
        schedules = fit_dispatch(train, refs, signals)
        details = {"fold": fold, "split_seed": plan["split_seed"], "test_layouts": sorted(plan["test_keys"]),
                   "calibration_layouts": sorted(plan["cal_keys"]), "training_layouts": sorted({cap.layout_key for cap in train}),
                   "test_ids": [cap.id for cap in held], "calibration_ids": [cap.id for cap in calibration],
                   "training": counts(train, refs), "test": counts(held, refs), "calibration": counts(calibration, refs),
                   "dispatch_fits": plain(schedules), "fits": {}, "thresholds": {}}
        for name in methods:
            t0 = perf_counter()
            model = fit_method(name, train, refs, phases, signals, args.epochs, args.torch_threads)
            compare_schedules = {"direct": None} | (schedules if name in DISPATCH_MODELS else {})
            rows = score_rows(held + calibration, signals, readout_factory, model, compare_schedules)
            for mode, predictions in rows.items():
                route = f"{name}__{mode}"
                cutoff = threshold(calibration, predictions)
                details["thresholds"][route] = cutoff
                dev_cases = {cap.id: case_row(refs[cap.id], predictions[cap.id], cutoff, fold) for cap in held}
                all_cases.setdefault(route, {}).update(dev_cases)
                all_points.setdefault(route, {}).update({cap.id: predictions[cap.id] for cap in held})
            details["fits"][name] = {"model": asdict(SPECS[name]), "fit": model.get("fit", model.get("readout", {}).get("fit")),
                                     "fit_and_development_replay_seconds": perf_counter() - t0}
            print(f"fold {fold} {name} {perf_counter() - t0:.1f}s", flush=True)
        fold_results.append(details)
    require(all(set(route) == {cap.id for cap in visual} for route in all_cases.values()), "Incomplete dev predictions")
    metrics = {route: summarize_route(reviewed, cases, all_points[route]) for route, cases in all_cases.items()}
    selection, within_budget = select_route(metrics)
    baseline = all_cases[BASELINE]
    null_model = {cap.id: {"outcome": "no_alarm"} for cap in visual}
    dev = out / "development-predictions"
    dev.mkdir()
    for route, summary in metrics.items():
        summary["layout_bootstrap"] = comparisons(reviewed, all_cases[route], null_model)
        summary["vs_existing_logreg"] = comparisons(reviewed, all_cases[route], baseline)
        path = dev / f"{route}.jsonl"
        write_jsonl(path, ({**row, "test_fold": all_cases[route][key]["fold"]} for key, row in all_points[route].items()))
        summary["development_points"] = {"file": path.name, "sha256": sha256_file(path),
                                         "points_sha256": score_digest(all_points[route])}
        print(f"{route}: timely {summary['timely_recall']['numerator']}/{summary['timely_recall']['denominator']}, "
              f"false {summary['episode_false_alarm']['numerator']}/{summary['episode_false_alarm']['denominator']}", flush=True)
    output_models = out / "frozen"
    output_models.mkdir()
    full_schedules = fit_dispatch(captures, refs, signals)
    sources = source_receipt()
    freeze_routes = dict.fromkeys([selection, BASELINE, "existing-logreg__fixed", "bridge-pca__direct", "tug-pre__direct"])
    trained, receipts = {}, {}
    for route in freeze_routes:
        if route not in metrics:
            continue
        name, mode = route.split("__", 1)
        if name not in trained:
            print(f"freeze {name}", flush=True)
            trained[name] = fit_method(name, captures, refs, phases, signals, args.epochs, args.torch_threads)
        model = trained[name]
        scheduler = None if mode == "direct" else full_schedules[mode]
        path = freeze(output_models, route, model, scheduler, captures[0].policy_signature, inputs, sources)
        frozen = read_frozen(path)
        start = readout_factory(frozen["readout"])
        n = sum(verify_prefix(cap, signals[cap.id], start, {mode: scheduler}) for cap in visual)
        receipts[route] = {"model_path": str(path), "model_sha256": sha256_file(path), "prefix_episodes_checked": len(visual),
                           "prefix_queries_checked": n, "weights": frozen["readout"].get("weights"),
                           "scheduler": plain(scheduler)}
    legacy = output_models / "existing-logreg-compatible.model.json"
    write_json(legacy, freeze_model(trained["existing-logreg"]["readout"], captures,
                                    Path(inputs["verified_inventory"]["path"]), Path(inputs["training_pool_targets"]["path"]),
                                    "race-170-reviewed-plus-train-R05-proxy/v1"))
    report = {
        "schema": SCHEMA, "evidence": "layout-held-out visual development", "configuration": {"methods": methods,
            "dispatch_methods": sorted(DISPATCH_MODELS), "epochs": args.epochs, "torch_threads": args.torch_threads,
            "dev_budget": BUDGET, "bootstrap_draws": BOOTSTRAP_DRAWS},
        "development": counts(visual, refs), "training_pool": counts(captures, refs),
        "classed_development_references": reviewed, "inputs": inputs, "source_sha256": sources,
        "timing": {"rpc_clock": "synchronous, no control steps advance through RPC and local scoring",
                   "rpc_latency_ms": None, "dispatch": "scheduled controller score emission; q risk readiness in query_audit",
                   "actuation": "nominal next command, physically unmeasured"},
        "dev_folds": fold_results, "metrics": metrics, "cases": all_cases,
        "selection": {"primary": selection, "any_candidate_within_empirical_dev_budget": within_budget,
                      "frozen": receipts, "legacy_model_sha256": sha256_file(legacy)},
        "wall_seconds": perf_counter() - started,
    }
    write_json(out / "report.json", report)
    print(f"selected {selection}; {perf_counter() - started:.1f}s -> {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("experiment", help="mine, fit, evaluate groups and freeze candidates")
    fit.add_argument("--manifest", type=Path, default=TRAIN)
    fit.add_argument("--references", type=Path, default=REFERENCES)
    fit.add_argument("--archive", type=Path, default=ARCHIVE, help="accepted six-round capture archive root")
    fit.add_argument("--output-dir", type=Path, required=True)
    fit.add_argument("--suite", choices=("fast", "all"), default="fast")
    fit.add_argument("--methods", nargs="+", choices=tuple(SPECS))
    fit.add_argument("--epochs", type=int, default=16)
    fit.add_argument("--torch-threads", type=int, default=2)
    fit.set_defaults(func=experiment)
    infer = sub.add_parser("predict", help="score a feature-only manifest using a frozen route")
    infer.add_argument("--manifest", type=Path, required=True)
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--verify-prefix", action="store_true")
    infer.set_defaults(func=predict)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

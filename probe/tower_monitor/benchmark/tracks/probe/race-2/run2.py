#!/usr/bin/env python3
"""Train on round-two iteration layouts or replay one frozen causal probe."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from captures import (ARCHIVE, BENCHMARK, HERE, REFERENCES, SPLITS, TRAIN, WHITE_LIST, allowlist, archive_rows,
                      archive_targets, capture_inventory, open_inputs, registered_inputs, require, review_targets,
                      sha256_file, write_json, write_jsonl)
from replay_probe import load_readouts, points_digest, replay_all, verify_prefix

SCHEMA = "tower-round2-probe/v1"


def source_fingerprint():
    code = [HERE / name for name in ("run2.py", "captures.py", "readout.py", "replay_probe.py")]
    code.append(HERE.parent / "capture_data.py")
    code += [BENCHMARK / "collection" / "capture" / name for name in ("validate.py", "contract.py")]
    code.append(SPLITS)
    return {str(path.relative_to(BENCHMARK.parent)): sha256_file(path) for path in code}


def describe(path):
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


def signature(episodes):
    supported = [ep for ep in episodes if ep.capture is not None]
    require(len({ep.capture.audit["episode_id"] for ep in supported}) == len(supported), "Duplicate capture across inventories")
    versions = {ep.capture.policy_signature for ep in supported}
    require(len(versions) <= 1, "Mixed whitebox policies across inventories")
    return next(iter(versions), None)


def verify_model(episodes, model):
    heads = load_readouts(model["threat"], model["loss"], model["terminal"])
    candidates = [ep for ep in episodes if len(ep.query) >= 2]
    return {"episodes": len(candidates), "queries": sum(verify_prefix(ep, heads, model["dispatch"]) for ep in candidates)}


def run_fit(args):
    from experiment import count, run_development
    import sklearn

    start = perf_counter()
    output = args.output_dir.resolve()
    require(HERE in output.parents, "Development artifacts must stay inside probe/race-2")
    output.mkdir()
    permitted = allowlist(args.layouts)
    inputs = registered_inputs(args.manifest, permitted)
    review = open_inputs(inputs, args.manifest.parent)
    targets = review_targets(args.references, review, permitted)
    refs = {row["id"]: row for row in targets_from_review(args.references)}
    training_meta = {name: describe(path) for name, path in
                     (("iteration_inputs", args.manifest), ("iteration_refs", args.references), ("iteration_layouts", args.layouts))}
    supplemental = []
    if not args.without_archive:
        archive = archive_rows(args.archive_inputs, permitted, inputs)
        require(not (set(archive) & set(inputs)), "Repeated ID across visual and archival training inputs")
        used = output / "used-archive-inputs.jsonl"
        write_jsonl(used, archive.values())
        supplemental = open_inputs(archive, args.archive_inputs.parent)
        proxy, truth = archive_targets(supplemental, permitted)
        targets.update(proxy)
        mined = output / "archive-proxy-targets.jsonl"
        write_jsonl(mined, (asdict(target) | truth[key] for key, target in proxy.items()))
        training_meta |= {"issued_archive_inputs": describe(args.archive_inputs), "used_archive_inputs": describe(used),
                          "proxy_targets": describe(mined)}
    episodes = review + supplemental
    versions = signature(episodes)
    require(versions is not None, "Training needs paired whitebox input")
    verified = output / "verified-captures.jsonl"
    write_jsonl(verified, capture_inventory(episodes))
    training_meta["verified_captures"] = describe(verified)
    methods = {str(path.relative_to(BENCHMARK.parent)): sha256_file(path) for path in
               (HERE / "experiment.py", BENCHMARK / "race2" / "metrics.py", BENCHMARK / "compare.py", BENCHMARK.parent / "monitor.py")}
    print(f"verified {len(review)} iteration episodes, {len(supplemental)} supplemental on the new layout whitelist; "
          f"{perf_counter()-start:.1f}s", flush=True)
    report, models, dev_predictions = run_development(episodes, review, targets, refs)
    scores_dir = output / "development-predictions"
    scores_dir.mkdir()
    prediction_receipt = {}
    for route, rows in dev_predictions.items():
        path = scores_dir / f"{route}.jsonl"
        write_jsonl(path, rows.values())
        prediction_receipt[route] = describe(path) | {"points_sha256": points_digest(rows)}
    frozen_dir = output / "frozen"
    frozen_dir.mkdir()
    sources = source_fingerprint()
    frozen = {}
    for route, model in models.items():
        path = frozen_dir / f"{route}.model.json"
        write_json(path, {"schema": SCHEMA, "route": route, "policy_signature": versions,
                          "inputs_sha256": {name: entry["sha256"] for name, entry in training_meta.items()},
                          "source_sha256": sources, "fit_source_sha256": methods, **model})
        frozen[route] = describe(path) | {"prefix": verify_model(review, model)}
    write_json(output / "report.json", report | {"dataset": count(episodes, targets), "development": count(review, targets),
               "frozen": frozen, "inputs": training_meta, "replay_source_sha256": sources, "fit_source_sha256": methods,
               "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                               "scikit_learn": sklearn.__version__}, "elapsed_s": perf_counter() - start,
               "development_predictions": prediction_receipt})
    print(f"selected {report['selected']}; terminal {report['selected_terminal']}; {perf_counter()-start:.1f}s", flush=True)


def targets_from_review(path):
    from capture_data import read_jsonl
    rows = read_jsonl(path)
    for row in rows.values():
        if row["coverage_verified"]:
            yield row
        else:
            yield row | {"target": "unknown", "threat_window": None, "loss_window": None, "window": None,
                         "terminal_failure": None, "terminal_source": None}


def run_predict(args):
    model = json.loads(args.model.read_text())
    require(model["schema"] == SCHEMA and model["source_sha256"] == source_fingerprint(), "Wrong version of frozen probe source")
    rows = registered_inputs(args.manifest)
    episodes = open_inputs(rows, args.manifest.parent)
    actual = signature(episodes)
    require(actual is None or actual == model["policy_signature"], "The model expects a different π0.5 capture provenance")
    predictions = replay_all(episodes, model["threat"], model["loss"], model["terminal"], model["dispatch"], timing=True)
    tools = {"model_sha256": sha256_file(args.model), "manifest_sha256": sha256_file(args.manifest), "route": model["route"]}
    if args.verify_prefix:
        receipt = verify_model(episodes, model)
        print(f"prefix checked {receipt['queries']} queries from {receipt['episodes']} episodes")
    write_jsonl(args.output, (predictions[key] | tools for key in rows))
    counts = {channel: sum(len(row.get(f"{channel}_points", [])) for row in predictions.values())
              for channel in ("threat", "loss", "terminal")}
    print(f"{len(episodes)} episode rows; scores {counts}; SHA-256 {points_digest(predictions)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("experiment", help="compare inner layout folds and freeze freshly fitted readouts")
    fit.add_argument("--manifest", type=Path, default=TRAIN)
    fit.add_argument("--references", type=Path, default=REFERENCES)
    fit.add_argument("--layouts", type=Path, default=WHITE_LIST)
    fit.add_argument("--archive-inputs", type=Path, default=ARCHIVE)
    fit.add_argument("--without-archive", action="store_true")
    fit.add_argument("--output-dir", type=Path, required=True)
    fit.set_defaults(func=run_fit)
    replay = commands.add_parser("predict", help="emit race-2 format streams from input-only JSONL")
    replay.add_argument("--manifest", type=Path, required=True)
    replay.add_argument("--model", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--verify-prefix", action="store_true")
    replay.set_defaults(func=run_predict)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

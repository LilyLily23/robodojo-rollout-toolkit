#!/usr/bin/env python3
"""Fit a train-only tower probe or emit scores from a frozen model."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import scipy

from capture_data import (HIDDEN_DIM, SPLITS, load_captures, load_phases, load_targets,
                          require, sha256_file, write_json, write_jsonl)
from models import (FIT_DEV, FIT_SMOKE, MODEL_SCHEMA, fit_logreg, fit_phase_pca,
                    forecast_rows, predict_rows)

HERE = Path(__file__).resolve().parent


def freeze_model(model, captures, manifest, targets, label_source, *, phases=None, smoke=False):
    require(isinstance(label_source, str) and label_source.strip(), "Specify the training label source/version")
    return {
        "schema": MODEL_SCHEMA, "hidden_dim": HIDDEN_DIM,
        "fit_scope": FIT_SMOKE if smoke else FIT_DEV,
        "policy_signature": captures[0].policy_signature,
        "label_source": label_source,
        "provenance": {
            "manifest_sha256": sha256_file(manifest), "targets_sha256": sha256_file(targets),
            "phases_sha256": sha256_file(phases) if phases else None,
            "layout_splits_sha256": sha256_file(SPLITS),
            "source_sha256": {name: sha256_file(HERE / name) for name in ("capture_data.py", "models.py", "run.py")},
            "input_whitebox_sha256": {cap.id: cap.receipt["files"]["record/whitebox.npz"]["sha256"] for cap in captures},
            "cpu_environment": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
        },
        **model,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="fit on train layouts only")
    fit.add_argument("--manifest", type=Path, required=True)
    fit.add_argument("--targets", type=Path, required=True, help="separate train-only reference JSONL")
    fit.add_argument("--label-source", required=True, help="version of training labels")
    fit.add_argument("--method", choices=("logreg", "phase-pca"), required=True)
    fit.add_argument("--supervision", choices=("next-chunk", "window"), default="next-chunk")
    fit.add_argument("--l2", type=float, default=0.02)
    fit.add_argument("--phases", type=Path, help="train-only query-aligned stage JSONL for PCA")
    fit.add_argument("--rank", type=int, default=8)
    fit.add_argument("--smoke", action="store_true", help="mark a development smoke that can only score train")
    fit.add_argument("--output", type=Path, required=True)
    for command, help_text in (("predict", "write benchmark score JSONL"),
                               ("forecast", "write candidates for planned within-chunk protection")):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--manifest", type=Path, required=True, help="approved feature-only episode manifest")
        sub.add_argument("--model", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--delay-steps", type=float, default=0.0, help="optional fixed nominal delay from each query")
        if command == "forecast":
            sub.add_argument("--lead-steps", type=int, default=5)
    args = parser.parse_args()
    if args.command == "fit":
        captures = load_captures(args.manifest, train_only=True)
        targets = load_targets(args.targets, captures)
        if args.method == "logreg":
            if args.phases:
                parser.error("--phases is used with --method phase-pca")
            model = fit_logreg(captures, targets, args.supervision, args.l2)
        else:
            if args.phases is None:
                parser.error("--method phase-pca needs --phases")
            phases, source = load_phases(args.phases, captures)
            model = fit_phase_pca(captures, targets, phases, source, args.rank)
        write_json(args.output, freeze_model(model, captures, args.manifest, args.targets, args.label_source,
                                             phases=args.phases, smoke=args.smoke))
    else:
        model = json.loads(args.model.read_text())
        captures = load_captures(args.manifest, train_only=model["fit_scope"] == FIT_SMOKE)
        scores = predict_rows(model, captures, args.delay_steps)
        rows = forecast_rows(model, scores, args.lead_steps) if args.command == "forecast" else scores
        model_digest = sha256_file(args.model)
        write_jsonl(args.output, ({**row, "model_sha256": model_digest} for row in rows))
    print(f"{args.command} {len(captures)} episodes -> {args.output}")


if __name__ == "__main__":
    main()

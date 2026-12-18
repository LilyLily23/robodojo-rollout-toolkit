#!/usr/bin/env python3
"""Refit one selected visual configuration on the approved training layouts and freeze its artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from multistate import fit as fit_states
from refine_head import fit as fit_hard
from stage import sha
from temporal_support import GRID, load_rows, optimize
from train_dense_head import load as load_dense
from train_dino import CHANNELS, fit, load_episodes, read_reference
from train_terminal import known, visual_row

TRACK = Path(__file__).resolve().parent
FAMILIES = ("binary-head", "separate-heads", "temporal-head", "state-head", "dense-head", "dense-state", "dense-separate")


def fit_terminal(human_features, refs, archive_features, archive_refs, destination, dense=False):
    samples, scores, ids = [], [], []
    for root, mapping in ((human_features, known(refs)), (archive_features, known(archive_refs))):
        for key, ref in mapping.items():
            _, _, x = visual_row(root / f"{key}.npz", ref, endpoint_only=True, dense=dense and root == human_features)
            samples.append(x)
            scores.append(int(ref["terminal_failure"]))
            ids.append(key)
    n_episodes = np.bincount(scores, minlength=2)
    if not np.all(n_episodes > 0):
        raise ValueError("Must train task-completion head with both accepted outcomes")
    x = np.concatenate(samples)
    y = np.concatenate([np.full(len(features), valid) for features, valid in zip(samples, scores)])
    weights = np.concatenate([np.full(len(features), len(x) / (2 * n_episodes[valid] * len(features)))
                              for features, valid in zip(samples, scores)])
    scaler = StandardScaler().fit(x, sample_weight=weights)
    model = LogisticRegression(C=.014, max_iter=160, tol=1e-4).fit(scaler.transform(x), y, sample_weight=weights)
    coefficient = (model.coef_[0] / scaler.scale_).astype(np.float32)
    bias = np.float32(model.intercept_[0] - scaler.mean_ @ coefficient)
    np.savez(destination, coef=coefficient, bias=bias)
    return {"accepted_episodes_by_class": n_episodes.tolist(), "fit_ids": ids}


def tree_digest(model_source):
    root = model_source.resolve(strict=True)
    files = sorted((root / "dinov2").rglob("*.py"))
    if not files:
        raise ValueError("Expected original DINOv2 Python source")
    return {str(path.relative_to(root)): sha(path) for path in [root / "LICENSE", *files]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("selection_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model-code", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--dense-features", type=Path)
    parser.add_argument("--dense-variant", choices=("full-head", "structure-crop", "crop-motion"))
    parser.add_argument("--loss-persist", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--terminal-archive", nargs=2, metavar=("FEATURES", "REFERENCES"), type=Path)
    args = parser.parse_args()
    dense = args.family.startswith("dense-")
    if dense != (args.dense_features is not None and args.dense_variant is not None):
        parser.error("Supply dense features and variant together for a dense configuration")
    if args.output.exists():
        raise FileExistsError(args.output)
    refs = read_reference(args.references, args.layouts)
    keys = sorted(refs)
    if dense:
        episodes, _, run = load_dense(args.dense_features, refs, args.dense_variant)
        input_summary = args.dense_features / "summary.json"
    else:
        episodes, run = load_episodes(args.features, refs, "head-state")
        input_summary = args.features / "summary.json"
    if run["weights_sha256"] != sha(args.weights):
        raise ValueError("Real checkpoint differs from development source")
    args.output.mkdir(parents=True, exist_ok=False)
    fit_notes = {}
    if args.family in ("binary-head", "separate-heads", "dense-head", "dense-separate"):
        if dense:
            fitted = [fit_hard(episodes, refs, keys, channel, {}, {}, []) for channel in range(len(CHANNELS))]
        else:
            fitted = [fit(episodes, keys, channel) for channel in range(len(CHANNELS))]
        np.savez(args.output / "binary-heads.npz", **{f"{name}_{part}": value
                 for name, head in zip(CHANNELS, fitted) for part, value in zip(("coef", "bias"), head[:2])})
        fit_notes["binary"] = {name: head[2] for name, head in zip(CHANNELS, fitted)}
    if args.family in ("state-head", "dense-state"):
        coef, bias, counts = fit_states(episodes, refs, keys)
        np.savez(args.output / "state-head.npz", coef=coef, bias=bias)
        fit_notes["four_states"] = {"labeled_episodes_per_class": counts}
    if args.family in ("separate-heads", "temporal-head", "dense-separate"):
        temporal, _ = load_rows(input_summary.parent, refs, False, dense=dense)
        head, fit_notes["temporal"] = optimize(temporal, keys, [], "cpu", 14, 5)
        torch.save(head.state_dict(), args.output / "temporal-head.pt")
    if args.terminal_archive:
        archives, archive_path = args.terminal_archive
        archive_refs = read_reference(archive_path, args.layouts)
        if set(refs) & set(archive_refs):
            raise ValueError("Do not duplicate annotated episodes as archive supervision")
        archive_run = json.loads((archives / "summary.json").read_text())
        if archive_run["weights_sha256"] != run["weights_sha256"] or {row["id"] for row in archive_run["files"]} != archive_refs.keys():
            raise ValueError("Terminal archive features differ from the approved alignment")
        fit_notes["terminal"] = fit_terminal(input_summary.parent, refs, archives, archive_refs, args.output / "terminal-head.npz", dense=dense)
        fit_notes["terminal"]["dense_human_full_head"] = dense
        fit_notes["terminal"]["archive_input_sha256"] = sha(archive_path)
        fit_notes["terminal"]["archive_embeddings_sha256"] = sha(archives / "summary.json")
    candidates = {path.name: sha(path) for path in sorted(args.output.iterdir()) if path.suffix in (".npz", ".pt")}
    upstream = tree_digest(args.model_code)
    config = {"schema": "tower_race3_frozen_vision/v1", "family": args.family, "dense_variant": args.dense_variant,
              "loss_persist": args.loss_persist, "loss_persist_max_gap_steps": 17 if "temporal-head.pt" in candidates else 12,
              "source_train_sha256": sha(args.references), "source_layout_whitelist_sha256": sha(args.layouts),
              "source_feature_run_sha256": sha(input_summary), "selection_report_sha256": sha(args.selection_report),
              "model_weights_sha256": run["weights_sha256"], "model_code_sha256": upstream, "frozen_head_sha256": candidates,
              "encoder_stride_steps": run["stride_steps"], "temporal_stride_steps": GRID if "temporal-head.pt" in candidates else None,
              "fit_notes": fit_notes, "fits_on": len(refs), "baseline_job": run["job"],
              "model": "DINOv2 ViT-L/14", "timebase": "packet-causal 25Hz, score service measured at inference"}
    (args.output / "frozen.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    supports = ("freeze_dino.py", "stage_inference.py", "predict_frozen.py", "run_frozen.sh", "extract_dino.py", "extract_dense_head.py",
                "stage.py", "train_dino.py", "train_dense_head.py", "refine_head.py", "temporal_support.py", "evaluate_streams.py",
                "multistate.py", "train_terminal.py", "audit_packet_inputs.py", "../causal_frames.py", "../../../race2/metrics.py")
    with (args.output / "source-sha256.txt").open("x", encoding="utf-8") as file:
        for source in supports:
            file.write(f"{sha(TRACK / source)}  {source}\n")
    print(f"Frozen {args.family}, {len(keys)} annotated train videos; config SHA-256 {sha(args.output / 'frozen.json')}")


if __name__ == "__main__":
    main()

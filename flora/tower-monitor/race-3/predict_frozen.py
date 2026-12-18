#!/usr/bin/env python3
"""Read frozen heads on packet-causal embeddings from neutral, RGB-only replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.special import expit

from evaluate_streams import persistent
from multistate import score as state_score
from stage import sha
from temporal_support import Temporal, dense_series, predict as temporal_prediction
from train_dense_head import dense_features, score_episode
from train_dino import CHANNELS, Episode, features_of, predict, validate
from train_terminal import score as terminal_score


def read_heads(root, config):
    results = {}
    for name, digest in config["frozen_head_sha256"].items():
        path = root / name
        if Path(name).name != name or sha(path) != digest:
            raise ValueError(f"Frozen readout changed {name}")
        if name == "temporal-head.pt":
            network = Temporal(2048)
            network.load_state_dict(torch.load(path, weights_only=True))
            results["temporal"] = network.eval()
        else:
            with np.load(path, allow_pickle=False) as values:
                if name == "binary-heads.npz":
                    results["binary"] = [(values[f"{channel}_coef"], values[f"{channel}_bias"], {}) for channel in CHANNELS]
                else:
                    results[name.removesuffix("-head.npz")] = (values["coef"], values["bias"])
    return results


def score(path, key, config, fitted, end):
    with np.load(path, allow_pickle=False) as data:
        obs, req, pkt = (data[name] for name in ("observed", "requests", "packets"))
        if int(data["steps"]) != end or not np.all((obs <= pkt) & (pkt < req)):
            raise ValueError(f"Wrong neutral duration or packet budget for {key}")
        dense = config["family"].startswith("dense-")
        if dense:
            features = dense_features(data, config["dense_variant"])
            terminal_features = dense_features(data, "full-head") if "terminal" in fitted else None
            service_ms, available = data["latencies_ms"][:, 1], data["available"]
            if "temporal" in fitted:
                temporal_obs, temporal_ready, temporal_features = dense_series(data)
        else:
            features = features_of(data["features"].astype(np.float32), obs, "head-state")
            terminal_features = features
            service_ms = data["latencies_ms"][:, 2]
            available = req + service_ms.astype(np.float64) * .025
    episode = Episode(key, obs, req, service_ms, features, np.empty((len(obs), 0)))
    scores, costs = {"id": key}, {}
    if "binary" in fitted:
        if dense:
            scores, costs["binary_readout_ms"] = score_episode(episode, available, fitted["binary"])
        else:
            scores, costs["binary_readout_ms"] = predict(episode, fitted["binary"])
    if "state" in fitted:
        scores, costs["state_readout_ms"] = state_score(episode, available, (*fitted["state"], None))
    if "temporal" in fitted:
        if not dense:
            choose = req % config["temporal_stride_steps"] == 0
            temporal_obs, temporal_ready, temporal_features = obs[choose], available[choose], features[choose]
        series = {"obs": temporal_obs, "ready": temporal_ready, "feature": temporal_features}
        stream, costs["temporal_readout_ms"] = temporal_prediction(fitted["temporal"], key, series, "cpu")
        scores["loss_points"] = stream["loss_points"]
        scores.setdefault("threat_points", stream["threat_points"])
    if "terminal" in fitted:
        started = perf_counter_ns()
        scores.update(terminal_score((obs, available, terminal_features), *fitted["terminal"]))
        costs["terminal_total_cpu_ms"] = (perf_counter_ns() - started) / 1_000_000
    if config["loss_persist"] > 1:
        scores["loss_points"] = persistent(scores["loss_points"], config["loss_persist"], config["loss_persist_max_gap_steps"])
    return scores, costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.candidate / "frozen.json").read_text())
    if config["schema"] != "tower_race3_frozen_vision/v1":
        raise ValueError("Unexpected candidate schema")
    staged = json.loads(args.mapping.read_text())
    run = json.loads((args.features / "summary.json").read_text())
    if (staged["manifest_sha256"] != run["input_manifest_sha256"] or config["encoder_stride_steps"] != run["stride_steps"]
            or config["model_weights_sha256"] != run["weights_sha256"] or not run["packet_causal"]):
        raise ValueError("Replay features differ from the frozen neutral inputs")
    media = staged["mapping"]
    files = {record["id"]: record for record in run["files"]}
    if len(files) != len(run["files"]) or media.keys() != files.keys():
        raise ValueError("Incomplete neutral inference inventory")
    heads = read_heads(args.candidate, config)
    args.output.mkdir(parents=True, exist_ok=False)
    predictions, ablation, timings, references = {}, {}, [], {}
    for key, neutral in media.items():
        path = args.features / f"{key}.npz"
        if sha(path) != files[key]["sha256"]:
            raise ValueError(f"Encoded RGB changed before readout: {key}")
        official, steps = neutral["id"], neutral["steps"]
        prediction, elapsed = score(path, official, config, heads, steps)
        predictions[official] = prediction
        ablation[official] = {"id": official, "threat_points": [], "loss_points": prediction["loss_points"]}
        references[official] = {"steps": steps}
        timings.append({"id": official, **elapsed})
    validate(references, predictions)
    validate(references, ablation)
    for name, data in (("predictions.jsonl", predictions), ("loss-only-predictions.jsonl", ablation)):
        with (args.output / name).open("x", encoding="utf-8") as handle:
            for _, row in sorted(data.items()):
                handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    with (args.output / "readout-timings.jsonl").open("x", encoding="utf-8") as handle:
        for row in timings:
            handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    report = {"episodes": len(predictions), "candidate_sha256": sha(args.candidate / "frozen.json"), "feature_job": run["job"],
              "feature_run_sha256": sha(args.features / "summary.json"), "neutral_input_sha256": staged["input_sha256"],
              "candidate_streams": {channel: sum(len(p.get(f"{channel}_points", [])) for p in predictions.values())
                                    for channel in (*CHANNELS, "terminal")},
              "output_sha256": {path.name: sha(path) for path in sorted(args.output.glob("*.jsonl"))}}
    (args.output / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{len(predictions)} neutral episodes validated against duration, with schema and paired loss-only ablation")


if __name__ == "__main__":
    main()

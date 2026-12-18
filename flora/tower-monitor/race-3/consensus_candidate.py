#!/usr/bin/env python3
"""Freeze and replay the four independently calibrated DINOv2 heads."""
from __future__ import annotations

import argparse
import heapq
import json
from collections import deque
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold

from calibration_ensemble import log_odds, risks
from freeze_dino import tree_digest
from ohem_threat import fit as fit_mined
from refine_head import fit as fit_start
from stage import sha
from temporal_support import GRID, HISTORY, Temporal, load_rows, optimize
from train_dense_head import dense_features, load
from train_dino import CHANNELS, calibrate, read_reference, validate

TRACK = Path(__file__).resolve().parent
SCHEMA = "tower_race3_consensus_vision/v1"
MEMBERS = 4
FPS = 25
MAX_GAP = 17
SOURCE_FILES = (
    "consensus_candidate.py", "run_consensus.sh", "calibration_ensemble.py", "ohem_threat.py", "freeze_dino.py",
    "stage_inference.py", "extract_dense_head.py", "extract_dino.py", "audit_packet_inputs.py", "stage.py",
    "train_dino.py", "train_dense_head.py", "refine_head.py", "temporal_support.py", "evaluate_streams.py",
    "multistate.py", "train_terminal.py", "../causal_frames.py", "../../../race2/metrics.py",
)


def write_summary(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def freeze(args):
    references = read_reference(args.references, args.layouts)
    episodes, arrival, run = load(args.features, references, "crop-motion")
    time_features, _ = load_rows(args.features, references, False, dense=True)
    if run["weights_sha256"] != sha(args.weights):
        raise ValueError("The training features and real DINOv2 checkpoint differ")
    selection = json.loads(args.selection_report.read_text())
    if (selection["references_sha256"] != sha(args.references) or selection["layout_sha256"] != sha(args.layouts)
            or selection["source_feature_sha256"] != sha(args.features / "summary.json")):
        raise ValueError("The candidate selection does not match the allowed development features and labels")
    ids = np.asarray(sorted(references))
    groups = np.asarray([100 * references[key]["selector"] + references[key]["layout"] for key in ids])
    strata = ["timed" if references[key]["loss_window"] else references[key]["target"] for key in ids]
    partition = StratifiedGroupKFold(n_splits=MEMBERS, shuffle=True, random_state=43041)
    args.output.mkdir(parents=True, exist_ok=False)
    training_notes = []
    for member, (fit_ids, cal_ids) in enumerate(partition.split(ids, strata, groups)):
        training, calibration = ids[fit_ids].tolist(), ids[cal_ids].tolist()
        if set(groups[fit_ids]) & set(groups[cal_ids]):
            raise ValueError("A calibration layout also appeared in this member's fit")
        original = fit_start(episodes, references, training, 0, {}, {}, [])
        head = fit_mined(episodes, references, training, original)
        loss, notes = optimize(time_features, training, [], "cpu", 14, member)
        predictions = {key: risks(episodes[key], arrival[key], head, time_features[key], loss) for key in calibration}
        cuts = calibrate({key: references[key] for key in calibration}, predictions, budget=.10)
        if any(cuts[channel]["threshold"] is None for channel in CHANNELS):
            raise ValueError("Every member needs independently observed calibration negatives")
        linear, temporal = f"member-{member}-threat.npz", f"member-{member}-loss.pt"
        np.savez(args.output / linear, coef=head[0], bias=head[1])
        torch.save(loss.state_dict(), args.output / temporal)
        training_notes.append({"member": member, "training": training, "calibration": calibration, "cutoffs": cuts,
                               "fitted_threat": head[2], "fitted_loss": notes, "heads": {name: sha(args.output / name) for name in (linear, temporal)}})
        print(f"Frozen member {member + 1}/{MEMBERS}, {len(training)} fit and {len(calibration)} calibration videos", flush=True)
    config = {"schema": SCHEMA, "model": "DINOv2 ViT-L/14", "model_weights_sha256": sha(args.weights),
              "model_code_sha256": tree_digest(args.model_code), "encoder_stride_steps": run["stride_steps"],
              "threat_features": "crop-motion", "loss_features": "full-head", "loss_stride_steps": GRID,
              "loss_persist": 2, "loss_max_gap_steps": MAX_GAP, "dispatch_cutoff_strict_gt": .5,
              "readout": "minimum of four threshold-relative log odds, mapped back through the sigmoid",
              "reference_sha256": sha(args.references), "layout_sha256": sha(args.layouts),
              "selection_report_sha256": sha(args.selection_report), "training_feature_sha256": sha(args.features / "summary.json"),
              "members": training_notes}
    write_summary(args.output / "frozen.json", config)
    with (args.output / "source-sha256.txt").open("x", encoding="utf-8") as handle:
        for relative in SOURCE_FILES:
            handle.write(f"{sha(TRACK / relative)}  {relative}\n")
    print(f"Four-vote frozen SHA-256 {sha(args.output / 'frozen.json')}")


def load_members(candidate, config):
    members = []
    for index, record in enumerate(config["members"]):
        linear, temporal = f"member-{index}-threat.npz", f"member-{index}-loss.pt"
        for name in (linear, temporal):
            if sha(candidate / name) != record["heads"][name]:
                raise ValueError(f"The saved readout changed: {name}")
        with np.load(candidate / linear, allow_pickle=False) as model:
            coef, bias = model["coef"], model["bias"]
        network = Temporal(2048)
        network.load_state_dict(torch.load(candidate / temporal, map_location="cpu", weights_only=True))
        cutoff = {channel: float(log_odds(record["cutoffs"][channel]["threshold"])) for channel in CHANNELS}
        members.append((coef, bias, network.eval(), cutoff))
    if len(members) != MEMBERS:
        raise ValueError("The four independently calibrated readouts are required")
    return members


def loss_jobs(request, available, end):
    ticks = np.arange(GRID, end + 1, GRID)
    indices = np.searchsorted(request, ticks, side="right") - 1
    selected = (indices >= 0) & (indices > np.r_[-1, indices[:-1]]) if len(indices) else np.zeros(0, dtype=bool)
    return ((max(float(tick), float(available[i])), 1, int(i)) for tick, i in zip(ticks[selected], indices[selected], strict=True))


def score_episode(data, key, members, expected_end):
    req, obs, pkt, available = (data[name] for name in ("requests", "observed", "packets", "available"))
    if (int(data["steps"]) != expected_end or not np.all((obs <= pkt) & (pkt < req) & (req <= available))
            or np.any(np.diff(obs) <= 0) or np.any(np.diff(available) <= 0)):
        raise ValueError(f"Unexpected neutral observations in {key}")
    encoded = data["features"]
    threats = ((float(ready), 0, i) for i, ready in enumerate(available))
    jobs = heapq.merge(threats, loss_jobs(req, available, expected_end))
    previous_finish = 0.0
    history = deque(maxlen=HISTORY)
    recent_loss = deque(maxlen=2)
    loss_obs = None
    output = {"id": key, "threat_points": [], "loss_points": []}
    receipt = {"id": key, "votes": []}
    with torch.inference_mode():
        for input_ready, task, index in jobs:
            cpu_ready = max(previous_finish, input_ready)
            start = perf_counter_ns()
            o = int(obs[index])
            channel = CHANNELS[task]
            if channel == "threat":
                lags = np.maximum(0, np.searchsorted(obs, [o - 25, o - 10], side="right") - 1)
                chosen = np.unique(np.r_[lags, index])
                vector = dense_features({"features": encoded[chosen], "observed": obs[chosen]}, "crop-motion")[-1]
            else:
                state = dense_features({"features": encoded[index:index + 1], "observed": obs[index:index + 1]}, "full-head")[0]
                history.append(state)
                vector = torch.from_numpy(np.asarray(history, dtype=np.float32) * 16.0)[None]
            probabilities, clocks = [], []
            for coefficient, bias, network, _ in members:
                probability = (float(expit(vector @ coefficient + bias)) if channel == "threat"
                               else float(network(vector)[0, -1].softmax(-1)[3]))
                finish = perf_counter_ns()
                probabilities.append(probability)
                clocks.append(cpu_ready + (finish - start) * FPS / 1_000_000_000)
            measured_batch = np.asarray(probabilities)
            if channel == "loss":
                if loss_obs is not None and not 0 < o - loss_obs <= MAX_GAP:
                    recent_loss.clear()
                recent_loss.append(measured_batch)
                loss_obs = o
                measured_batch = np.min(recent_loss, axis=0) if len(recent_loss) == 2 else None
            consensus = None if measured_batch is None else float(expit(np.min(
                log_odds(measured_batch) - [member[3][channel] for member in members])))
            finish = perf_counter_ns()
            previous_finish = cpu_ready + (finish - start) * FPS / 1_000_000_000
            if consensus is not None:
                output[f"{channel}_points"].append([o, previous_finish, consensus])
            receipt["votes"].append({"channel": channel, "observed": o, "embedding_ready": input_ready,
                                     "readout_started": cpu_ready, "individual_raw_scores": probabilities,
                                     "individual_available": clocks, "consensus_available": previous_finish,
                                     "consensus_probability": consensus})
    return output, receipt


def predict(args):
    candidate = args.candidate
    config = json.loads((candidate / "frozen.json").read_text())
    mapping = json.loads(args.mapping.read_text())
    run = json.loads((args.features / "summary.json").read_text())
    if (config["schema"] != SCHEMA or config["encoder_stride_steps"] != run["stride_steps"]
            or config["model_weights_sha256"] != run["weights_sha256"]
            or mapping["manifest_sha256"] != run["input_manifest_sha256"] or not run["packet_causal"]):
        raise ValueError("This visual input does not satisfy the sealed causal array schema")
    media = mapping["mapping"]
    files = {row["id"]: row for row in run["files"]}
    if files.keys() != media.keys() or len(files) != len(run["files"]):
        raise ValueError("Inputs have duplicate or missing neutral IDs")
    members = load_members(candidate, config)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {}
    point_totals = {channel: 0 for channel in CHANNELS}
    with ((args.output / "predictions.jsonl").open("x", encoding="utf-8") as both,
          (args.output / "loss-only-predictions.jsonl").open("x", encoding="utf-8") as ablated,
          (args.output / "vote-clocks.jsonl").open("x", encoding="utf-8") as timing):
        for key, record in media.items():
            neutral, end = record["id"], record["steps"]
            path = args.features / f"{key}.npz"
            if sha(path) != files[key]["sha256"]:
                raise ValueError(f"Encoded observations changed for {neutral}")
            with np.load(path, allow_pickle=False) as data:
                scores, receipt = score_episode(data, neutral, members, end)
            validate({neutral: {"steps": end}}, {neutral: scores})
            for file, row in ((both, scores), (ablated, {**scores, "threat_points": []}), (timing, receipt)):
                file.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            rows[neutral] = end
            for channel in CHANNELS:
                point_totals[channel] += len(scores[f"{channel}_points"])
    write_summary(args.output / "receipt.json", {"episodes": len(rows), "candidate_sha256": sha(candidate / "frozen.json"),
                  "model_weights_sha256": config["model_weights_sha256"], "candidate_streams": point_totals,
                  "feature_run_sha256": sha(args.features / "summary.json"), "feature_job": run["job"],
                  "neutral_input_sha256": mapping["input_sha256"],
                  "output_sha256": {path.name: sha(path) for path in sorted(args.output.glob("*.jsonl"))}})
    print(f"{len(rows)} agreed causal replays validated with each vote timestamp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    fit = commands.add_parser("freeze")
    for name in ("references", "layouts", "features", "selection_report", "output"):
        fit.add_argument(name, type=Path)
    fit.add_argument("--weights", type=Path, required=True)
    fit.add_argument("--model-code", type=Path, required=True)
    fit.set_defaults(handler=freeze)
    replay = commands.add_parser("predict")
    for name in ("candidate", "mapping", "features", "output"):
        replay.add_argument(name, type=Path)
    replay.set_defaults(handler=predict)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.handler(args)


if __name__ == "__main__":
    main()

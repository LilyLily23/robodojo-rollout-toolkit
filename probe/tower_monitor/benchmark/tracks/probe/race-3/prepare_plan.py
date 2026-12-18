#!/usr/bin/env python3
"""Freeze authorized simulator canary cells and train-only adaptive thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np

from opportunities import (HERE, REFERENCES, TRAIN, WHITE_LIST, action_proposal, allowlist, open_inputs,
                           partition, read_jsonl, registered_inputs, require, sha256_file, write_json)
from capture_data import checked_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--id", action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    require(HERE in a.output.resolve().parents, "Output must stay in probe race-3")
    allowed = allowlist(WHITE_LIST)
    manifest = {key: r for key, r in registered_inputs(TRAIN, allowed).items() if r["signals"]["policy_hidden"]}
    targets = read_jsonl(REFERENCES)
    require(all(r["split"] == "train" and (r["selector"], r["layout"]) in allowed for r in targets.values()),
            "Reference scope changed")
    episodes = open_inputs(manifest, TRAIN.parent)
    by_id = {ep.id: ep for ep in episodes}
    require(len(set(a.id)) == len(a.id) and set(a.id) <= by_id.keys(), "Expected unique authorized same-RPC episode IDs")
    requested = [by_id[key] for key in a.id]
    excluded = partition(episodes) | {ep.layout_key for ep in requested}
    fit = [ep for ep in episodes if ep.layout_key not in excluded]
    movement = [action_proposal(chunk)[0] for ep in fit for chunk in ep.chunks]
    tracking = []
    for ep in fit:
        path = checked_file(ep.capture.folder, ep.capture.receipt, "traj.npz")
        with np.load(path, allow_pickle=False) as source:
            delta = np.column_stack([source[f"state_{side}_arm_joint_state"] - source[f"action_{side}_arm_joint_state"]
                                     for side in ("left", "right")])
        tracking.extend(np.linalg.norm(delta, axis=1))
    plan = {"schema": "tower-race3-canary-plan/v1", "layout_splits_sha256": sha256_file(WHITE_LIST),
            "iteration_inputs_sha256": sha256_file(TRAIN), "iteration_references_sha256": sha256_file(REFERENCES),
            "motion_cutoff": float(np.quantile(movement, .75)), "tracking_cutoff": float(np.quantile(tracking, .95)),
            "motion_quantile": .75, "tracking_quantile": .95, "both_gates_min_executed": 12,
            "fit_layouts": sorted({ep.layout_key for ep in fit}), "fit_episodes": len(fit),
            "cells": [{"id": ep.id, "round": ep.round, "selector": ep.selector, "layout": ep.layout,
                       "split": ep.split, "policy_seed": ep.capture.audit["policy_seed"],
                       "steps": ep.steps, "verdict": ep.capture.receipt["verdict"],
                       "reference": {name: targets[ep.id][name] for name in ("target", "risk_confirmed_by_step",
                            "threat_window", "loss_window", "loss_step_bounds", "window", "terminal_failure")},
                       "source": str(ep.capture.folder), "source_traj_sha256": ep.capture.receipt["files"]["traj.npz"]["sha256"]}
                      for ep in requested]}
    write_json(a.output, plan)
    print(f"prepared {len(requested)} development canaries from {len(fit)} disjoint gate-fit trajectories")
    print(f"motion cutoff {plan['motion_cutoff']:.6g}, tracking cutoff {plan['tracking_cutoff']:.6g}")


if __name__ == "__main__":
    main()

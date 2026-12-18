#!/usr/bin/env python3
"""Audit saved real control branches and separate observation time from RPC latency."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from live_driver import DRIVER_SHA, HERE, STRATEGIES, command_matrix, demand
from race3_rpc import BENCHMARK
from contract import pair_digest, sha256_file

sys.path.insert(0, str(BENCHMARK / "race3"))
from recovery import assess_capture


def latency(rows, field):
    values = [r[field] for r in rows]
    return np.percentile(values, [0, 50, 95, 100]).tolist() if values else None


def decode_branch(root, mode, selector, layout, expected_seed):
    folder = root / mode / "build_tower" / f"selector{selector}" / f"layout{layout}"
    marker = folder / "live-audit.json"
    if not marker.is_file():
        return None
    audit = json.loads(marker.read_text())
    demand(audit["identity"]["policy_seed"] == expected_seed and audit["identity"]["selector"] == selector and
           audit["identity"]["layout"] == layout and audit["mode"] == mode and audit["stock_sha256"] == DRIVER_SHA,
           f"{mode}: branch identity mismatch")
    for relative, expected in audit["files"].items():
        demand(sha256_file(folder / relative) == expected, f"{mode}: branch file {relative} differs")
    rows = audit["query_summaries"]
    with np.load(folder / "variable-whitebox.npz", allow_pickle=False) as signal:
        hiddens, chunks = signal["hidden"], signal["chunk"]
        demand(signal["query_step"].tolist() == [r["observed_at"] for r in rows] and
               signal["rpc_id"].tolist() == [r["rpc_id"] for r in rows], f"{mode}: query clock or UUID differs")
    for row, chunk, hidden in zip(rows, chunks, hiddens, strict=True):
        demand(row["observed_at"] == row["available_at"] == row["query"]["query_step"] and
               pair_digest(row["query"], chunk, hidden) == row["pair_sha256"], f"{mode}: invalid pair or clock")
    drive = [i for i, r in enumerate(rows) if r["query"]["stream"] == "drive"]
    shadow = [r for r in rows if r["query"]["stream"] == "shadow"]
    demand(all(r["executed_count"] == 0 and r["action_discarded"] for r in shadow), f"{mode}: shadow branch sent actions")
    clocks = [rows[i]["observed_at"] for i in drive]
    steps = audit["steps"]
    counts = [rows[i]["executed_count"] for i in drive]
    demand(counts == np.diff(clocks + [steps]).tolist(), f"{mode}: driven prefix clocks disagree")
    with np.load(folder / "traj.npz", allow_pickle=False) as traj:
        commands = command_matrix(traj)
        arms = np.column_stack([traj[f"state_{side}_arm_joint_state"] for side in ("left", "right")])
    expect = np.concatenate([chunks[i][:length] for i, length in zip(drive, counts, strict=True)])
    demand(np.array_equal(expect, commands), f"{mode}: mode's decoded commanded trajectory is unpaired")
    with np.load(folder / "objstate.npz", allow_pickle=False) as state:
        position, quat = state["rigid_pos"], state["rigid_quat"]
    metrics = {"folder": str(folder), "mode": mode, "steps": steps, "terminated": audit["episode_end"],
               "verdict": audit["real_verdict"]["verdict"], "drive_q": clocks, "drive_prefix_lengths": counts,
               "shadow_q": [r["observed_at"] for r in shadow], "trigger_counts": audit["trigger_counts"],
               "joint_discontinuity_p95": audit["replan_motion_norm_p95"],
               "rpc_ms_min_p50_p95_max": latency(rows, "client_ready_ms"),
               "rpc_wall_total_ms": sum(r["client_ready_ms"] for r in rows),
               "shadow_ms_min_p50_p95_max": latency(shadow, "client_ready_ms"),
               "server_ms_min_p50_p95_max": latency(rows, "server_model_ms"),
               "cold_rpc_ms": rows[0]["client_ready_ms"], "stock_capture_provenance": audit["policy"],
               "loss_and_restoration": assess_capture(folder, steps, audit["real_verdict"]["verdict"] == "fail"),
               "audit_sha256": sha256_file(marker)}
    return metrics, commands, arms, position, quat, hiddens[drive], rows


def positions(left, right, through):
    if through < 1:
        return None
    l_quat, r_quat = left[4][:through], right[4][:through]
    dot = np.sum(l_quat * r_quat, axis=-1) / (np.linalg.norm(l_quat, axis=-1) * np.linalg.norm(r_quat, axis=-1))
    return {"rigid_pos_max_mm": float(1000*np.linalg.norm(left[3][:through]-right[3][:through], axis=-1).max()),
            "rigid_angle_max_deg": float(np.rad2deg(2*np.arccos(np.clip(np.abs(dot), 0, 1))).max()),
            "measured_arm_max_rad": float(np.abs(left[2][:through]-right[2][:through]).max())}


def paired(left, right):
    length = min(len(left[1]), len(right[1]))
    demand(length > 0, "Pair contains an empty branch")
    absolute = np.abs(left[1][:length]-right[1][:length])
    exact = np.flatnonzero(np.any(absolute != 0, axis=1))
    significant = np.flatnonzero(np.any(absolute > 1e-6, axis=1))
    common_prefix = int(significant[0]) if len(significant) else length
    unchanged = left[0]["drive_q"] == right[0]["drive_q"]
    hidden_consistency = None
    if unchanged:
        a, b = left[5], right[5]
        cosine = np.sum(a*b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        hidden_consistency = {"exact": bool(np.array_equal(a,b)), "max_abs": float(np.max(np.abs(a-b))),
                              "cosine_min": float(cosine.min())}
    e = int(significant[0]+1) if len(significant) else None
    which = Counter(ref["loss_and_restoration"]["impact"] for ref in (left[0], right[0]))
    return {"first_unequal_command_step": int(exact[0]+1) if len(exact) else None,
            "first_command_difference_above_1e-6": e, "common_command_prefix_steps": common_prefix,
            "steps_checked": length, "equal_command_clock": unchanged, "hidden_consistency": hidden_consistency,
            "command_difference_at_first_significant": None if e is None else absolute[e-1].tolist(),
            "prefix_state_deltas": positions(left, right, common_prefix), "whole_state_deltas": positions(left, right, length),
            "terminal_same": left[0]["verdict"] == right[0]["verdict"], "impact_type_counts": dict(which)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--cell", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    demand(HERE in a.output.resolve().parents, "Output must stay in race-3")
    plan = json.loads(a.plan.read_text())
    cell = plan["cells"][a.cell]
    data = {}
    for mode in STRATEGIES:
        found = decode_branch(a.results, mode, cell["selector"], cell["layout"], cell["policy_seed"])
        if found is not None:
            data[mode] = found
    demand(data, "No auditable live branches")
    compare = {mode: paired(data["q50"], data[mode]) for mode in data if mode != "q50"} if "q50" in data else {}
    result = {"schema": "tower-race3-live-branch-audit/v1", "plan_sha256": sha256_file(a.plan), "cell": cell,
              "uncalibrated_reference": "Simulation loss and restoration proxies, under actually executed action prefixes",
              "branches": {mode: values[0] for mode, values in data.items()}, "comparison_to_q50": compare}
    with a.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    for mode, values in data.items():
        m = values[0]
        print(mode, "steps", m["steps"], "verdict", m["verdict"], "loss", m["loss_and_restoration"]["impact"],
              "drive/shadow", len(m["drive_q"]), len(m["shadow_q"]), "first changed", compare.get(mode,{}).get("first_command_difference_above_1e-6"))


if __name__ == "__main__":
    main()

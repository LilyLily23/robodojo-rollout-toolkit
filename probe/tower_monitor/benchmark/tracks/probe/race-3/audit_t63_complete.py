"""Measure full-horizon support on the three independently audited job-32513 branches."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_anchor import actual_state, command_matrix, sha256_file, support_scan
from opportunities import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    receipt = args.run / "strict-pair-audit.json"
    report = json.loads(receipt.read_text(encoding="utf-8"))
    arms = report["branches"]
    expected = {"archive-replay": None, "archive-replan": 578, "archive-code": 601}
    if set(arms) != set(expected):
        raise ValueError("All three matched T-63 branches are required")
    paths = {mode: args.run / mode / "build_tower/selector0/layout11" for mode in expected}
    archives = {}
    outcomes = {}
    for mode, branch in arms.items():
        folder = paths[mode]
        if (sha256_file(folder / "live-audit.json") != branch["file_sha256"] or branch["steps"] != 1050
                or branch["final_reward"] != 0 or branch["verdict"] != "fail"):
            raise ValueError(f"Unexpected terminal in {mode}")
        audit = json.loads((folder / "live-audit.json").read_text(encoding="utf-8"))
        if any(sha256_file(folder / name) != audit["files"][name] for name in ("traj.npz", "objstate.npz")):
            raise ValueError(f"Actions or states were changed in {mode}")
        state = actual_state(folder, branch["steps"])
        with np.load(folder / "traj.npz", allow_pickle=False) as data:
            commands = command_matrix(data)
        archives[mode] = (state, commands)
        outcomes[mode] = {"actual_E": (branch["first_changed"] or {}).get("E"), "first_change": branch["first_changed"],
                          "full_support": support_scan(state[0], 577, branch["steps"], [0, 5, 6, 7]),
                          "stock_terminal": {key: branch[key] for key in ("steps", "environment_ended", "final_reward", "verdict")}}
    base_state, base_commands = archives["archive-replay"]
    for mode, first in expected.items():
        state, commands = archives[mode]
        diff = np.flatnonzero(np.any(base_commands != commands, axis=1))
        e = int(diff[0] + 1) if len(diff) else None
        prefix = 1050 if e is None else e - 1
        if (e != first or e != outcomes[mode]["actual_E"]
                or not all(np.array_equal(a[:prefix], b[:prefix]) for a, b in zip(base_state[0], state[0], strict=True))
                or not all(np.array_equal(base_state[1][key][:prefix], state[1][key][:prefix]) for key in base_state[1])):
            raise ValueError(f"Actual command or exact pose prefix differs in {mode}")
        outcomes[mode]["identical_command_and_state_prefix"] = prefix
    write_json(args.out, {"schema": "tower_race3_t63_actual_full_support/v1", "stock_audit_sha256": sha256_file(receipt),
                         "same_backend": "job 32513", "protected_members": [0, 5, 6, 7], "results": outcomes})


if __name__ == "__main__":
    main()

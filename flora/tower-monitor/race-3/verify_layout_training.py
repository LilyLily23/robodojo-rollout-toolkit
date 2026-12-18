#!/usr/bin/env python3
"""Audit that human and archive training IDs do not enter held or calibration layouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stage import sha
from train_dino import read_reference


def groups(data, ids):
    return {(data[key]["selector"], data[key]["layout"]) for key in ids}


def validate_run(path, humans, archives):
    run = json.loads(path.read_text())
    folds = run["folds"]
    all_held = set()
    receipt = []
    for number, fold in enumerate(folds):
        held = {key for key in fold.get("held_ids", fold.get("held", fold.get("held_human", [])))}
        labeled_cal = fold.get("calibration_ids", fold.get("calibration", []))
        forbidden_hold = groups(humans, held)
        forbidden_cal = groups(humans, labeled_cal) if "calibration_groups" not in fold else set(map(tuple, fold["calibration_groups"]))
        wanted = forbidden_hold | forbidden_cal
        fitted = []
        for key in ("training_ids", "training", "human_train", "archive_train", "archive_training_ids"):
            if key in fold and isinstance(fold[key], list):
                fitted.extend(fold[key])
        if not fitted or not held or not forbidden_cal or all_held & held or forbidden_hold & forbidden_cal:
            raise ValueError(f"Invalid fold {number} in {path}")
        all_held.update(held)
        fitted_groups = groups({**humans, **archives}, fitted)
        if wanted & fitted_groups:
            raise ValueError(f"Training/held or training/calibration layout overlap in {path}")
        receipt.append({"fold": number, "held_human": len(held), "held_layouts": len(forbidden_hold),
                        "calibration_layouts": len(forbidden_cal), "fit_human": sum(key in humans for key in fitted),
                        "fit_archive": sum(key in archives for key in fitted), "fit_layouts": len(fitted_groups)})
    if all_held != humans.keys():
        raise ValueError(f"Incomplete human all-fold prediction coverage in {path}")
    return {"file": str(path), "sha256": sha(path), "folds": receipt, "all_human_held_once": len(all_held)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("human", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    humans, archives = (read_reference(path, args.layouts) for path in (args.human, args.archive))
    if humans.keys() & archives.keys():
        raise ValueError("Duplicated archive inputs")
    result = {"human_sha256": sha(args.human), "archive_sha256": sha(args.archive), "layouts_sha256": sha(args.layouts),
              "runs": [validate_run(path, humans, archives) for path in args.runs]}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Calibrate a frozen late-fusion controller and save its deployable manifest."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from policy import Replay, Rule, read_scores, thresholds, weak_group_bound
from prepare import write_json


def release(base, extension, cache, out):
    recipe = json.loads((extension / "frozen_extension.json").read_text())
    selected = str(recipe["best_controller_recipe"])
    fusion = recipe["recipes"][selected]
    models = []
    for name, weight in zip(fusion["sources"], fusion["weights"], strict=True):
        root = extension if name == recipe["best_transfer"] else base
        file = root / f"{name}.pt"
        models.append({"name": name, "weight": weight, "file": str(file.relative_to(out)),
                       "sha256": sha256(file.read_bytes()).hexdigest()})
    iteration = json.loads((base / "assignment.json").read_text())
    manifest = json.loads((cache / "manifest.json").read_text())
    identities = {row["id"]: row for row in manifest["episodes"]}
    for split in ("validation", "calibration"):
        if not iteration[split]:
            raise ValueError(f"Missing {split} assignment")
    def load_kind(kind):
        source = extension / f"{kind}-blend-{selected}.jsonl.gz"
        rows = read_scores(source)
        for row in rows:
            row.update({key: identities[row["id"]][key] for key in ("selector", "layout", "prior_blind")})
        return rows
    calibration, validation = map(load_kind, ("cal", "val"))
    calibration_replay = Replay(calibration)
    validation_groups = {"all": validation, "confirmed": [r for r in validation if r["status"] == "labeled"],
                         "prior_blind": [r for r in validation if r["prior_blind"]]}
    validation_groups.update({task: [r for r in validation if r["task"] == task]
                              for task in sorted({r["task"] for r in validation})})
    reports = {}
    for mode in ("strict", "flexible"):
        config = Rule(**recipe["internal_controller"][selected][mode]["config"])
        risk, _ = calibration_replay.signal(config.trigger)
        cutoff, n, alerts = thresholds(calibration, risk, config.budget)
        profiles = {}
        for key, rows in validation_groups.items():
            replay = Replay(rows)
            profiles[key] = replay.apply(replay.cuts(config, cutoff), detail=key == "all")
        reports[mode] = {"params": asdict(config), "cutoff": cutoff, "calibration_episodes": n,
                         "calibration_off_event_episodes": alerts,
                         "layout_level_calibration": weak_group_bound(calibration, risk, cutoff),
                         "validation_q50_replay": profiles}
    write_json(out / "release.json", {"schema": "rd-steering-release-v2", "recipe_key": selected, "models": models,
                                     "annotation_sha256": manifest["annotation_sha256"], "assignment": iteration,
                                     "rule_selected_using": "80% internal out-of-fold scores only",
                                     "validation_is_extension_reuse": True, "policies": reports,
                                     "rounds": [3, 4]})
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = release(args.base.resolve(), args.extension.resolve(), args.cache.resolve(), args.out.resolve())
    for key, result in report.items():
        counts = result["validation_q50_replay"]["all"]
        print(f"{key} {result['params']} first-cut early {counts['first_cut_early_enough']}/{counts['events']}")

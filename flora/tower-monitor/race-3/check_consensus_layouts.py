#!/usr/bin/env python3
"""Prove the four-vote development comparison and final fit isolate whole layouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stage import sha
from train_dino import read_reference


def layout_groups(records, identifiers):
    return {(records[key]["selector"], records[key]["layout"]) for key in identifiers}


def examine(refs, risks, held):
    train, cal, held = (set(ids) for ids in (risks["training"], risks["calibration"], held))
    if train | cal | held != refs.keys():
        raise ValueError("This head omitted eligible observations or took a different corpus")
    groups = [layout_groups(refs, collection) for collection in (train, cal, held)]
    if any(groups[i] & groups[j] for i in range(len(groups)) for j in range(i + 1, len(groups))):
        raise ValueError("Training, calibration and held layouts overlap")
    return {"fit_episodes": len(train), "calibration_episodes": len(cal), "held_episodes": len(held),
            "fit_layouts": len(groups[0]), "calibration_layouts": len(groups[1]), "held_layouts": len(groups[2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "layouts", "development", "frozen"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    refs = read_reference(args.reference, args.layouts)
    report = json.loads(args.development.read_text())
    config = json.loads(args.frozen.read_text())
    if ({report["references_sha256"], config["reference_sha256"]} != {sha(args.reference)}
            or {report["layout_sha256"], config["layout_sha256"]} != {sha(args.layouts)}):
        raise ValueError("Candidates use a different approved training source")
    observed, notes, partition = set(), [], set()
    for fold in report["folds"]:
        held = set(fold["held"])
        if observed & held or len(fold["members"]) != 4:
            raise ValueError("Each development episode must be held out once with exactly four member fits")
        observed |= held
        union = set()
        for member in fold["members"]:
            cal = set(member["calibration"])
            if union & cal:
                raise ValueError("Independent calibration layouts repeat in the same development fold")
            union |= cal
            notes.append(examine(refs, member, held))
        if union != refs.keys() - held:
            raise ValueError("Rotating calibration folds did not exhaust eligible non-held records")
    if observed != refs.keys():
        raise ValueError("Incomplete evaluation corpus in development")
    final = []
    for member in config["members"]:
        final.append(examine(refs, member, []))
        cal = set(member["calibration"])
        if partition & cal:
            raise ValueError("An episode contributes to multiple final calibrators")
        partition |= cal
    if partition != refs.keys():
        raise ValueError("Final calibration spectrum is incomplete")
    print(json.dumps({"development_source_sha256": sha(args.development), "frozen_candidate_sha256": sha(args.frozen),
                      "all_development_held_once": len(observed), "development_member_checks": notes,
                      "final_fit_calibration_checks": final}, indent=2))


if __name__ == "__main__":
    main()

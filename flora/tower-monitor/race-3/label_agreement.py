#!/usr/bin/env python3
"""Measure same-source agreement between manual visual events and the approved archive proxy."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from flora_e import observation_class
from stage import sha
from train_dino import read_reference


def identity(row):
    return tuple(row[name] for name in ("round", "selector", "layout"))


def median_or_none(items):
    return median(items) if items else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manual", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("layouts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manual = read_reference(args.manual, args.layouts)
    archive = read_reference(args.archive, args.layouts)
    proxies = {identity(row): row for row in archive.values()}
    if len(proxies) != len(archive):
        raise ValueError("Expected one independently measured archive proxy per capture")
    records, table = [], {}
    disagreement_before_loss = []
    for row in manual.values():
        identity_key = identity(row)
        if identity_key[0] <= 2:
            continue
        projection = proxies[identity_key]
        if row["steps"] != projection["steps"] or row["terminal_failure"] is not projection["terminal_failure"]:
            raise ValueError(f"Manual annotations and archival acceptance share no valid trajectory {row['id']}")
        condition = observation_class(row)
        table.setdefault(condition, Counter())[projection["impact"]] += 1
        if row["loss_window"] and projection["target"] == "positive":
            disagreement_before_loss.append(projection["loss_step"] - row["loss_step_bounds"][0])
        records.append({"id": row["id"], "identity": identity_key, "proxy_id": projection["id"],
                        "manual_target": row["target"], "manual_class": condition,
                        "manual_threat_window": row["threat_window"], "manual_loss_bounds": row["loss_step_bounds"],
                        "proxy_target": projection["target"], "proxy_impact": projection["impact"],
                        "proxy_event": projection["consequential"], "task_failed": row["terminal_failure"],
                        "manual_near_miss_count": sum(item["disposition"] == "near_miss" for item in row["label_risks"]),
                        "manual_recovered_risk_count": sum(item["disposition"] == "recovered_disturbance" for item in row["label_risks"])})
    known = [item for item in records if item["manual_target"] in ("negative", "positive") and item["proxy_target"] in ("negative", "positive")]
    result = {"matched_episodes": len(records), "manual_by_proxy": table,
              "covered_adjudicated_targets": len(known), "agree_targets": sum(row["manual_target"] == row["proxy_target"] for row in known),
              "both_timed_positive": len(disagreement_before_loss),
              "median_proxy_minus_visual_lower_loss_step": median_or_none(disagreement_before_loss),
              "absolute_loss_start_error_median_steps": median_or_none([abs(v) for v in disagreement_before_loss]),
              "manual_sha256": sha(args.manual), "archive_sha256": sha(args.archive), "layout_sha256": sha(args.layouts),
              "matched_cases": records}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "matched_cases"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

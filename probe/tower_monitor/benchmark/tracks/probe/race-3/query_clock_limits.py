"""Separate the lack of a query from the lack of a timely risk score."""

import argparse
from math import floor
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parents[2]
RACE = BENCHMARK / "race3"
RELEASE = BENCHMARK / "development/race-3"
sys.path.insert(0, str(RACE))
from prepare import load_json, read_jsonl, sha256, write_json
from grade import frozen_panel


SAFE = RELEASE / "grading/safe-terminal/report.json"
DELAY = (183.2 + 80.0) / 40
GROUPS = {"independent-24": RACE / "evidence/independent-video-audit-expanded.json",
          "complete-r04": RACE / "evidence/independent-video-r04-full.json",
          "later-12": RACE / "evidence/independent-video-later-v2.json"}


def in_window(times, start, end):
    return any(start <= t < end for t in times)


def query_clocks(refs):
    result = {}
    for identifier, row in refs.items():
        if row["threat_window"] is None:
            continue
        start, end = row["threat_window"]
        q = range(0, row["steps"], 50)
        ideal = [t for t in q if start <= t < end]
        available = [t + DELAY for t in q if start <= t + DELAY < end]
        result[identifier] = {"window": [start, end], "q50_in_window_zero_latency": ideal,
                              "q50_available_in_window_with_delay": available,
                              "q50_next_command_before_loss": any(floor(t) + 1 < end for t in available)}
    return {"positive_windows": len(result), "zero_latency_coverage": sum(bool(r["q50_in_window_zero_latency"]) for r in result.values()),
            "projected_coverage": sum(bool(r["q50_available_in_window_with_delay"]) for r in result.values()),
            "projected_next_command_before_loss": sum(r["q50_next_command_before_loss"] for r in result.values()), "cases": result}


def safe_limits(record):
    plan = record["held_results"]["mean-layout"]
    partitions = {}
    for row in plan["held"]["cases"]:
        window = row["simulation_threat_window"]
        if window is None:
            continue
        start, end = window
        times = [q+3 for q in row["query_step"]]
        values = row["terminal_risk_logits"]
        above = [t for t, s, cutoff in zip(times, values, plan["boundaries"], strict=True) if s > cutoff]
        first = above[0] if above else None
        partitions[row["id"]] = {"window": window, "candidate_available_times": [t for t in times if start <= t < end],
                                 "in_window_crossing": in_window(above, start, end), "first_crossing": first}
    coverage = sum(bool(row["candidate_available_times"]) for row in partitions.values())
    timely = sum(row["first_crossing"] in row["candidate_available_times"] for row in partitions.values())
    suppressions = sum(row["in_window_crossing"] and row["first_crossing"] not in row["candidate_available_times"] for row in partitions.values())
    no_score_crossing = sum(bool(row["candidate_available_times"]) and not row["in_window_crossing"] for row in partitions.values())
    return {"windows": len(partitions), "available_in_window": coverage, "no_available_score_in_window": len(partitions)-coverage,
            "has_score_but_never_crossed_in_window": no_score_crossing, "timely_first_alarm": timely,
            "had_in_window_crossing_with_earlier_alarm": suppressions, "cases": partitions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    references, _, frozen = frozen_panel(RELEASE, "all")
    proxy = {key: row for key, row in references.items() if row["split"] == "blind"}
    visual = {key: load_json(file)["labels"] for key, file in GROUPS.items()}
    diag = {name: query_clocks(rows) for name, rows in {"sealed-proxy-145": proxy, **visual}.items()}
    safe = safe_limits(load_json(SAFE))
    write_json(args.out, {"schema": "tower_race3_probe_query_opportunities/v1", "no_additional_inferences": True,
                         "query_schedule": "hypothetical availability of each actually scheduled q50 packet over the whole trajectory",
                         "rpc_sensor_delay_steps": DELAY, "delay_ms": {"rpc_p95": 183.2, "sensor": 80.0},
                         "refs_sha256": {"proxy": sha256(frozen), **{key: sha256(file) for key, file in GROUPS.items()}},
                         "safe_report_sha256": sha256(SAFE), "schedule_limits": diag, "original_safe": safe})
    for name, row in diag.items():
        print(name, row["positive_windows"], row["zero_latency_coverage"], row["projected_coverage"], row["projected_next_command_before_loss"])
    print("Original SAFE", {key: value for key, value in safe.items() if key != "cases"})


if __name__ == "__main__":
    main()

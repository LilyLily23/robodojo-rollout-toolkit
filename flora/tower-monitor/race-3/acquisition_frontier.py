#!/usr/bin/env python3
"""Quantify which annotated threat windows could be observed at proposed raw-camera cadences."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from stage import sha
from train_dino import read_reference


def raw_frontier(start, stop, stride, elapsed_ms, count):
    first_tick = ((start + stride - 1) // stride) * stride
    observations = [first_tick + i * stride for i in range(count)]
    last = observations[-1]
    available = last + elapsed_ms * .025
    command = math.floor(available) + 1
    return {"observations": observations, "available": available, "nominal_E": command, "command_before_loss": command < stop}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("references", "layouts", "packet_opportunities", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    refs = read_reference(args.references, args.layouts)
    timed = {key: row for key, row in refs.items() if row["threat_window"]}
    packet = json.loads(args.packet_opportunities.read_text())
    if packet["references_sha256"] != sha(args.references) or timed.keys() != {row["id"] for row in packet["cases"]}:
        raise ValueError("Raw and packet comparisons need the same human-defined windows")
    cadences, latencies, confirmations = (1, 2, 5, 10, 25, 50), (0, 20, 40, 80, 160, 250), (1, 2)
    cases, counts = [], {}
    for key, ref in sorted(timed.items()):
        start, stop = ref["threat_window"]
        changes = {}
        for stride in cadences:
            for wait in latencies:
                for n in confirmations:
                    label = f"stride_{stride}_service_{wait}ms_{n}_distinct"
                    row = changes[label] = raw_frontier(start, stop, stride, wait, n)
                    bucket = counts.setdefault(label, {"candidates": 0, "mechanisms": Counter()})
                    if row["command_before_loss"]:
                        bucket["candidates"] += 1
                        bucket["mechanisms"][ref["mechanism"]] += 1
        cases.append({"id": key, "mechanism": ref["mechanism"], "threat_window": ref["threat_window"], "raw": changes})
    report = {"mode": "theoretical capture opportunity under 25Hz uniform command clock and specified raw service cost",
              "episodes": len(cases), "reference_sha256": sha(args.references), "packet_report_sha256": sha(args.packet_opportunities),
              "known_threat_mechanisms": dict(Counter(x["mechanism"] for x in cases)),
              "actual_packet_source_opportunity": packet["using_observation_after_confirmed_risk_and_command_before_loss"],
              "raw_capture_opportunity": counts, "cases": cases}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    for stride in cadences:
        print(stride, [counts[f"stride_{stride}_service_{ms}ms_1_distinct"]["candidates"] for ms in latencies],
              "two required at 40ms", counts[f"stride_{stride}_service_40ms_2_distinct"]["candidates"])


if __name__ == "__main__":
    main()

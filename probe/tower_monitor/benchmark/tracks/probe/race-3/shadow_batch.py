#!/usr/bin/env python3
"""Replay already frozen OOF gate requests on genuine archived observations."""

import argparse
import json
from math import ceil
from pathlib import Path
from types import SimpleNamespace

from offline_shadow import prepare, infer
from opportunities import BENCHMARK, HERE, REFERENCES, TRAIN, WHITE_LIST, allowlist, read_jsonl, registered_inputs, require, sha256_file, write_json

GATES = BENCHMARK / "race3" / "evidence" / "query-opportunities-dev.json"
PREGRASP = BENCHMARK / "tracks" / "monitor" / "race-3" / "stage12-pregrasp" / "queries.jsonl"
PREP = "shadow-batch-prepared.json"


def roster(case_inputs, refs, schedule):
    return [(key, queries) for key, queries in sorted(schedule.items())
            if key in case_inputs and refs[key]["policy_query_steps"] and queries]


def plan(args):
    require(HERE in args.output.resolve().parents, "Batch outputs must stay in race-3")
    allowed = allowlist(WHITE_LIST)
    known = registered_inputs(TRAIN, allowed)
    refs = read_jsonl(REFERENCES)
    gate = json.loads(GATES.read_text())
    require(refs.keys() == known.keys() and gate["references_sha256"] == sha256_file(REFERENCES)
            and all(refs[key]["split"] == "train" and (refs[key]["selector"], refs[key]["layout"]) in allowed for key in refs),
            "Invalid train-only gate inputs")
    chosen = gate["methods"]["monitor_margin0_budget3"]["per_episode_additional_observation_steps"]
    gate_cases = roster(known, refs, chosen)
    pregrasp = {}
    if args.suite == "pregrasp":
        for key, row in read_jsonl(PREGRASP).items():
            require(key in known,"Pregrasp scheduling input exceeds approved development layouts")
            for event in row["observations"]["packet"]["query_events"]:
                require(event["actual_E"] is None and event["observed_at"]<=event["available_at"],"Unexpected control or future packet")
                q=ceil(event["available_at"])
                by_step=pregrasp.setdefault(key,{})
                if q not in by_step or by_step[q]["next_closing_command"]>event["next_closing_command"]:
                    by_step[q]=event
        chosen={key:sorted(q for q in cases if q%50 and q<refs[key]["steps"]) for key,cases in pregrasp.items() if key in refs}
        gate_cases=roster(known,refs,chosen)
    elif args.suite == "pilot":
        cases = {"T-10D7429C": [494], "T-A0E5544E": [490, 491], "T-537EBB74": [488, 491], "T-13097705": [488]}
        require(all(key in chosen and (set(chosen[key]) & set(steps)) for key, steps in cases.items()), "Pilot gate moved")
        gate_cases = list(cases.items())
    elif args.suite == "cuda-confirm":
        cases = {"T-10D7429C": [494, 499, 501, 510], "T-A0E5544E": [490, 491, 495, 499, 510],
                 "T-537EBB74": [485, 488, 490, 491, 495, 496, 499, 510], "T-13097705": [488, 491, 495, 499, 510]}
        require(all(key in chosen and (set(chosen[key]) & set(steps)) for key, steps in cases.items()), "Pilot gate moved")
        gate_cases = list(cases.items())
    args.output.mkdir()
    plans = {}
    for key, requested in gate_cases:
        row = refs[key]
        q50 = row["policy_query_steps"]
        require(known[key]["signals"]["policy_hidden"] is True and q50 is not None, f"{key}: missing actual RPC control")
        steps = set(requested)
        for q in requested:
            require(q not in q50 and 0 < q < row["steps"], f"{key}: guessed or already sampled shadow query")
            previous = max((x for x in q50 if 0 < x < q), default=None)
            following = min((x for x in q50 if x > q), default=None)
            steps.update(x for x in (previous, following) if x is not None)
        folder = args.output / key
        prepare(SimpleNamespace(id=key, steps=sorted(steps), output_dir=folder))
        prepared = folder / "prepared.json"
        plans[key] = {"prepared": str(prepared), "prepared_sha256": sha256_file(prepared), "selector": row["selector"],
                      "layout": row["layout"], "round": row["round"], "true_gate_steps": chosen[key],
                      "requested_steps": requested, "selected_anchors": sorted(steps - set(requested)),
                      "threat_window": row["threat_window"], "loss_window": row["loss_window"], "target": row["target"]}
        if args.suite=="pregrasp":
            plans[key]["frozen_packets_by_observation"]=pregrasp[key]
    source_gate=PREGRASP if args.suite=="pregrasp" else GATES
    descriptions={"all-gate":"all requests from central OOF frozen code gate, plus nearest q50 parity anchors",
                  "pregrasp":"real off-grid inputs after the frozen pregrasp packet, paired by the stock noise of the active plan"}
    write_json(args.output / PREP, {"schema": "tower-race3-prepared-shadow-batch/v1", "suite": args.suite,
        "input_sha256": {str(p): sha256_file(p) for p in (TRAIN, REFERENCES, WHITE_LIST, source_gate, Path(__file__))},
        "ordered_cases": plans, "schedule_type": descriptions.get(args.suite,
        "case-selected pilot with additional test anchors"), "planned_shadow_calls": sum(len(x) for _, x in gate_cases)})
    print(f"{args.suite}: {len(plans)} authorized episodes, {sum(len(x) for _,x in gate_cases)} real extra observations")


def run(args):
    source = args.root / PREP
    ledger = json.loads(source.read_text())
    require(ledger["schema"] == "tower-race3-prepared-shadow-batch/v1", "Unknown batch schema")
    for key, record in ledger["ordered_cases"].items():
        prepared = args.root / key / "prepared.json"
        require(sha256_file(prepared) == record["prepared_sha256"], "Prepared archive observation changed")
        result = prepared.parent / "inference.json"
        if result.exists():
            previous = json.loads(result.read_text())
            require(previous["prepared_sha256"] == record["prepared_sha256"], "Previous inference does not match input")
            continue
        infer(SimpleNamespace(prepared=prepared, port=args.port, stock_noise=ledger['suite']=='pregrasp'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser("prepare")
    prepare_cmd.add_argument("--suite", choices=("all-gate", "pilot", "cuda-confirm", "pregrasp"), required=True)
    prepare_cmd.add_argument("--output", type=Path, required=True)
    prepare_cmd.set_defaults(fn=plan)
    infer_cmd = commands.add_parser("infer")
    infer_cmd.add_argument("--root", type=Path, required=True)
    infer_cmd.add_argument("--port", type=int, required=True)
    infer_cmd.set_defaults(fn=run)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

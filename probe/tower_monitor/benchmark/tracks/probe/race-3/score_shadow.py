#!/usr/bin/env python3
"""Score actual shadow RPCs with withheld-layout readouts and measured timing scenarios."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from fit_shadow_probe import case_summary
from opportunities import BENCHMARK, HERE, REFERENCES, TRAIN, WHITE_LIST, allowlist, open_inputs, read_jsonl, registered_inputs, require, sha256_file, write_json
from readout import scorer
from race3_rpc import pair_digest
from shadow_batch import PREP

sys.path.insert(0, str(BENCHMARK / "race2"))
from metrics import score_case, validate


SCENARIOS = ("incumbent-q50", "shadow-blocking", "shadow-unpaused", "shadow-unpaused-plus-80ms", "shadow-before-next-drive")


def score_order(readouts, ep, hidden, chunk, q):
    previous = int(np.searchsorted(ep.query, q, side="left")) - 1
    left = (None, None) if previous < 0 else (ep.hidden[previous], ep.chunks[previous])
    return tuple(model(hidden, chunk, *left) for model in readouts)


def measure_anchors(values):
    return {name: np.percentile([item[name] for item in values],[0,50,95,100]).tolist() for name in
            ("hidden_cosine", "hidden_rmse", "action_mae", "action_max_abs") } if values else {}


def load_batch(root):
    plan = json.loads((root / PREP).read_text())
    require(plan["schema"] == "tower-race3-prepared-shadow-batch/v1", "Unexpected shadow batch")
    data = {}
    anchors = []
    for episode, item in plan["ordered_cases"].items():
        obs_file = root / episode / "prepared.json"
        path = root / episode / "inference.json"
        require(sha256_file(obs_file) == item["prepared_sha256"], "Prepared item changed after scheduling")
        if not path.is_file():
            continue
        ledger = json.loads(path.read_text())
        require(ledger["prepared_sha256"] == item["prepared_sha256"], "RPC batch used different observations")
        arr = root / episode / "reconstructed-shadow.npz"
        require(sha256_file(arr) == ledger["output_sha256"], "Shadow NPZ digest disagrees")
        with np.load(arr, allow_pickle=False) as signals:
            chunks, hidden = signals["chunks"], signals["hidden"]
            require(signals["query_step"].tolist() == [r["observed_at"] for r in ledger["rpc"]], "Recorded true step is missing")
        selected = []
        for rpc, h, c in zip(ledger["rpc"], hidden, chunks, strict=True):
            require(pair_digest(rpc["query"], c, h) == rpc["pair_sha256"] and rpc["action_discarded"], "Invalid observed shadow record")
            if "parity" in rpc:
                anchors.append(rpc["parity"] | {"id": episode, "observed_at": rpc["observed_at"]})
            else:
                selected.append((rpc, h, c))
        data[episode] = selected
    return plan, data, anchors


def latest_available(q, service_ms, scenario):
    if scenario == "shadow-blocking":
        return float(q)
    if scenario == "shadow-unpaused-plus-80ms":
        service_ms += 80
    return q + service_ms / 40.


def infer_points(cases, batch, fits, episodes, route, only_gate):
    outputs={name: {} for name in SCENARIOS}
    query_receipts = []
    for fold in fits["folds"]:
        path = Path(fold["models"][route]["path"])
        require(sha256_file(path) == fold["models"][route]["sha256"], f"Frozen readout changed: {path}")
        card = json.loads(path.read_text())
        heads = [scorer(card[name]) for name in ("threat", "loss")]
        cuts = card["calibration"]
        for key in fold["test_ids"]:
            ep = episodes[key]
            ref = cases[key]
            base = {"id": key, "threat_points": [], "loss_points": []}
            for q, h, c in zip(ep.query.tolist(), ep.hidden, ep.chunks, strict=True):
                warn, loss = score_order(heads, ep, h, c, q)
                base["threat_points"].append([q,q,warn]); base["loss_points"].append([q,q,loss])
            extra = []
            for rpc, h, c in batch.get(key, []):
                q = rpc["observed_at"]
                if only_gate and q not in only_gate[key]:
                    continue
                require(q not in ep.query and q < ep.steps, f"Off-grid request is outside actual trajectory: {key}")
                started = perf_counter_ns()
                threat, loss = score_order(heads, ep, h, c, q)
                cpu = (perf_counter_ns() - started) / 1000.
                next_q = min((int(i) for i in ep.query if i > q), default=None)
                service_ms = rpc["client_ready_ms"] + cpu / 1000.
                timing = {scenario: latest_available(q, service_ms, scenario) for scenario in SCENARIOS if scenario != "incumbent-q50"}
                drop = next_q is not None and timing["shadow-before-next-drive"] >= next_q
                if drop:
                    timing["shadow-before-next-drive"] = None
                extra.append((q, timings(timing), threat, loss))
                query_receipts.append({"id":key,"rpc_id":rpc["rpc_id"],"observed_at": q,"service_ms":service_ms,"client_rpc_ms":rpc["client_rpc_ms"],
                                      "probe_compute_us":cpu,"next_stock_query":next_q,"timing":timing,
                                      "threat_score":threat,"loss_score":loss,"threat_calibration_threshold":cuts["threat"]["threshold"],
                                      "loss_calibration_threshold":cuts["loss"]["threshold"],"rng_index":rpc["rng_index"],
                                      "fold":fold["fold"], "threat_window":ref["threat_window"], "loss_window":ref["loss_window"], "target":ref["target"]})
            for scenario, results in outputs.items():
                new = {"id": key, "threat_points": base["threat_points"].copy(), "loss_points": base["loss_points"].copy()}
                for q, release, threat, loss in extra:
                    time = release.get(scenario)
                    if scenario != "incumbent-q50" and time is not None:
                        new["threat_points"].append([q,time,threat]); new["loss_points"].append([q,time,loss])
                for stream in ("threat_points","loss_points"):
                    new[stream].sort(key=lambda pt: (pt[1], pt[0]))
                results[key] = (new, score_case(ref,new,cuts))
    return outputs, query_receipts


def timings(d):
    return {name: ready for name, ready in d.items()}


def total(refs, outputs, same_cases):
    results = {}
    for name, pairs in outputs.items():
        predictions = {k: p[0] for k,p in pairs.items()}
        validate(refs, predictions)
        output = {k:p[1] for k,p in pairs.items()}
        result = {"same_rpc_all": case_summary(refs,output), "cases": output}
        selected = {k: v for k,v in refs.items() if k in same_cases}
        if selected:
            result["batch_subset"] = case_summary(selected, output)
        results[name] = result
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--probe-report", type=Path, required=True)
    p.add_argument("--routes", nargs="+", required=True)
    p.add_argument("--only-gate", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    require(HERE in a.output.resolve().parents, "Output must stay in race-3")
    whitelist = allowlist(WHITE_LIST)
    sources = {key: row for key,row in registered_inputs(TRAIN, whitelist).items() if row["signals"]["policy_hidden"]}
    cases = {key:row for key,row in read_jsonl(REFERENCES).items() if key in sources}
    require(all(row["split"]=="train" and (row["selector"],row["layout"]) in whitelist for row in cases.values()), "Invalid probe scope")
    episodes = {ep.id: ep for ep in open_inputs(sources,TRAIN.parent)}
    plan, batch, anchors = load_batch(a.bundle)
    models = json.loads(a.probe_report.read_text())
    gate = {k:v["true_gate_steps"] for k,v in plan["ordered_cases"].items()} if a.only_gate else None
    records = {}
    for route in a.routes:
        predictions, extra = infer_points(cases, batch, models, episodes, route, gate)
        all_metrics = total(cases, predictions, set(batch))
        records[route] = {"metrics":all_metrics,"shadow_queries":extra}
        for name, obj in all_metrics.items():
            rec = obj['same_rpc_all']
            print(route,name, "threat", rec['threat']['recall'], "loss",rec['loss']['recall'], "joint",rec['joint_false_alarm'])
    service = [row[0]["client_ready_ms"] for values in batch.values() for row in values]
    write_json(a.output, {"schema":"tower-race3-shadow-timing-comparison/v1", "data_kind":"recorded pixels and telemetry, real RPC, discarded commands",
           "schedule_type":plan["schedule_type"],"scoring_modes":SCENARIOS,"wallclock_note":"unpaused projections use measured RPC + probe compute only, with explicit 80 ms stress; drop scenario excludes returns after next planned drive query; no measured concurrency",
           "completed_batches":sorted(batch),"planned_episodes":len(plan['ordered_cases']),"shadow_rpc_ms_min_p50_p95_max":np.percentile(service,[0,50,95,100]).tolist() if service else None,
           "parity_summary":measure_anchors(anchors),"parity_rows":anchors,"routes":records,
           "inputs_sha256":{str(path):sha256_file(path) for path in (REFERENCES,TRAIN,WHITE_LIST,a.bundle/PREP,a.probe_report,Path(__file__))}})


if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""Score frame-paired live shadow observations using pre-existing held-layout probes."""

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from audit_anchor import actual_state, compare, qclock, stamped
from opportunities import BENCHMARK, HERE, REFERENCES, TRAIN, WHITE_LIST, allowlist, open_inputs, read_jsonl, registered_inputs, require, sha256_file, write_json
from readout import scorer
from score_shadow import score_order

sys.path.insert(0, str(BENCHMARK / "race2"))
from metrics import score_case


def point(row, q, threat, loss, wall_ms):
    return [q, q + wall_ms / 40., threat], [q, q + wall_ms / 40., loss]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--probe-report", type=Path, required=True)
    p.add_argument("--routes", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    require(a.output.resolve().is_relative_to(HERE), "Audit stays within race-3")
    source = registered_inputs(TRAIN, allowlist(WHITE_LIST))
    row = source[a.id]
    target = read_jsonl(REFERENCES)[a.id]
    ep, = open_inputs({a.id:row},TRAIN.parent)
    audit_path = a.folder / "live-audit.json"
    capture = json.loads(audit_path.read_text())
    require(capture["mode"]=="archive-replay" and capture["first_changed_command_step"] is None and capture["steps"]==ep.steps and
            capture["source_acceptance"]["sha256"]==sha256_file(ep.capture.folder/"acceptance.json"), "Expected a command-anchored complete replay")
    stamped(a.folder,capture["files"])
    check = compare(actual_state(a.folder,ep.steps),actual_state(ep.capture.folder,ep.steps),ep.steps)
    require(check["strict_state_match"],"The original reviewed window requires a state-matched replay")
    queries,chunks,hiddens,executed_clock = qclock(a.folder,capture)
    report = json.loads(a.probe_report.read_text())
    fold, = [f for f in report["folds"] if a.id in f["test_ids"]]
    routes = {}
    for name in a.routes:
        item = fold["models"][name]
        path=Path(item["path"])
        require(sha256_file(path)==item["sha256"],"OOF readout changed")
        head=json.loads(path.read_text())
        models=[scorer(head[k]) for k in ("threat","loss")]
        scenarios={mode:{"id":a.id,"threat_points":[],"loss_points":[]} for mode in
                   ("original-q50","paused-shadow","unpaused-25hz","unpaused-25hz-plus-80ms","unpaused-from-command-finish")}
        for q, hidden, chunk in zip(ep.query.tolist(),ep.hidden,ep.chunks,strict=True):
            threat,loss=score_order(models,ep,hidden,chunk,q)
            for stream in scenarios.values():
                stream["threat_points"].append([q,q,threat])
                stream["loss_points"].append([q,q,loss])
        shadow=[]
        for reply,hidden,chunk in zip(queries,hiddens,chunks,strict=True):
            if reply["query"]["stream"] not in ("shadow","shadow-stock-noise"):
                continue
            q=reply["observed_at"]
            started=perf_counter_ns()
            threat,loss=score_order(models,ep,hidden,chunk,q)
            readout_ms=(perf_counter_ns()-started)/1e6
            to_arrive=reply["client_ready_ms"]+readout_ms
            sensor_robot_ms=float(reply["send_monotonic_ns"]-executed_clock[q-1,2])/1e6
            full_ms=to_arrive+sensor_robot_ms
            projections={"paused-shadow":0.0,"unpaused-25hz":to_arrive,"unpaused-25hz-plus-80ms":to_arrive+80,
                         "unpaused-from-command-finish":full_ms}
            demand=target["threat_window"]
            shadow.append({"q":q,"rpc_id":reply["rpc_id"],"rpc_ready_ms":reply["client_ready_ms"],"probe_ms":readout_ms,
                "sensor_and_robot_ms_after_command":sensor_robot_ms,"full_command_return_to_probe_ms":full_ms,
                "after_command_to_next_actual_send_ms":float(executed_clock[q,1]-executed_clock[q-1,2])/1e6,
                "threat_score":threat,"loss_score":loss,"crossed_threat_threshold":threat>=head["calibration"]["threat"]["threshold"],
                "crossed_loss_threshold":loss>=head["calibration"]["loss"]["threshold"],"returns":{mode:q+ms/40 for mode,ms in projections.items()},
                "projected_first_command_steps":{mode:math.ceil(q+ms/40)+1 for mode,ms in projections.items()},
                "strict_archive_reference_steps":demand,"raw_camera_state_sha256":reply["encoded_observation_sha256"]})
            for mode,ms in projections.items():
                t,l=point(reply,q,threat,loss,ms)
                scenarios[mode]["threat_points"].append(t)
                scenarios[mode]["loss_points"].append(l)
        for pred in scenarios.values():
            for ch in ("threat_points","loss_points"):
                pred[ch].sort(key=lambda x:(x[1],x[0]))
        measures={mode:score_case(target,pred,head["calibration"]) for mode,pred in scenarios.items()}
        routes[name]={"score_cases":measures,"points":shadow,"frozen_model_sha256":item["sha256"],"thresholds":head["calibration"]}
        print(name,[(mode,r["threat"]["outcome"],r["loss"]["outcome"]) for mode,r in measures.items()])
    write_json(a.output,{"schema":"tower-race3-shadow-live-readout/v1","id":a.id,"state_match":check,"fold":fold["fold"],
                         "held_out_from_readout_fitting":True,"source_audit_sha256":sha256_file(audit_path),"reference":target,
                         "timing_model":"paused uses actual issued-step clock; projected 25 Hz clocks use either observed client+probe latency, plus 80 ms, or the measured delay from the previous command finishing including sensor capture", 
                         "inference_action_ever_applied":False,"routes":routes})


if __name__=="__main__":
    main()

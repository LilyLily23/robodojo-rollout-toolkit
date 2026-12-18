#!/usr/bin/env python3
"""Check an archive replay and its early-replan branch against accepted physical and RPC evidence."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from audit_live import assess_capture
from race3_rpc import BENCHMARK
from live_driver import ANCHORED, DRIVER_SHA, HERE, command_matrix, demand
from contract import pair_digest, sha256_file


sys.path.insert(0, str(BENCHMARK / "race3" / "pairs"))
from accepted_scan import LIMITS, read_state, state_deltas, support_scan, tower_state


def stamped(folder, hashes):
    for name, digest in hashes.items():
        path = (folder / name).resolve(strict=True)
        demand(path.is_relative_to(folder.resolve()) and sha256_file(path) == digest, f"Saved evidence does not match {name}")


def actual_state(folder, steps):
    return read_state(folder / "objstate.npz", steps)


def qclock(folder, receipt):
    queries = receipt["query_summaries"]
    actions = np.asarray(receipt["clock"], dtype=np.int64)
    steps = receipt["steps"]
    demand(actions.shape == (steps,3) and np.array_equal(actions[:,0], np.arange(1,steps+1))
           and np.all(actions[:,1] <= actions[:,2]) and np.all(actions[:-1,2] <= actions[1:,1]), "Bad simulator command clock")
    with (folder/"control-frames.csv").open(newline="") as handle:
        frames = list(csv.DictReader(handle))
    demand(len(frames) >= steps+1 and [int(x["control_step"]) for x in frames if x["capture"]!="query_repeat"] ==
           list(range(steps+1)), "Declared robot camera frame timeline disagrees with commands")
    with np.load(folder/"variable-whitebox.npz", allow_pickle=False) as data:
        query = data["query_step"]
        chunks,hiddens=data["chunk"],data["hidden"]
        demand(query.tolist() == [row["observed_at"] for row in queries] and data["rpc_id"].tolist() == [row["rpc_id"] for row in queries]
               and np.all(np.diff(query)>0), "Missing, repeated or re-ordered RPC")
    for rpc, chunk, hidden in zip(queries,chunks,hiddens,strict=True):
        q = rpc["observed_at"]
        frame = frames[rpc["media_frame_index"]]
        demand(rpc["available_at"] == q == rpc["query"]["query_step"] and int(frame["control_step"]) == q
               and frame["capture"] == rpc["media_frame_capture"], f"Wrong source observation for {rpc['rpc_id']}")
        demand(pair_digest(rpc["query"],chunk,hidden) == rpc["pair_sha256"] and
               actions[q-1,2] <= rpc["send_monotonic_ns"] <= rpc["receive_monotonic_ns"] <= rpc["validated_monotonic_ns"] <= actions[q,1],
               "Live request, receipt and next sent command disagree")
        demand(len(rpc["noise_sha256"]) == 64 and len(rpc["query_key_uint32"]) == 2 and
               len(rpc["encoded_observation_sha256"]) == 64, "Missing raw observation or sampling provenance")
    return queries, chunks, hiddens, actions


def representation_parity(source, queries, chunks, hiddens):
    from opportunities import TRAIN, WHITE_LIST, allowlist, open_inputs, registered_inputs

    registry = registered_inputs(TRAIN, allowlist(WHITE_LIST))
    exact = {key: row for key, row in registry.items() if (TRAIN.parent / row["episode_dir"]).resolve() == source.resolve()}
    cap, = open_inputs(exact, TRAIN.parent)
    observed = []
    positions = {int(q): i for i,q in enumerate(cap.query)}
    for item, chunk, hidden in zip(queries,chunks,hiddens,strict=True):
        if item["query"]["stream"] != "rebuild":
            continue
        q = item["observed_at"]
        index = positions[q]
        original = cap.hidden[index]
        cos = float(original@hidden / np.linalg.norm(original) / np.linalg.norm(hidden))
        observed.append({"q":q,"hidden_cosine":cos,"action_mae":float(np.abs(chunk-cap.chunks[index]).mean()),
                         "action_delta_max":float(np.abs(chunk-cap.chunks[index]).max()),"query_key":item["query_key_uint32"],
                         "noise_sha256":item["noise_sha256"],"encoded_observation_sha256":item["encoded_observation_sha256"],
                         "warm_server_model_ms":item["server_model_ms"]})
    return observed


def compare(new, old, q):
    if q < 1:
        return None
    deltas = state_deltas(new, old, q)
    exceeded = [key for key, value in deltas.items() if value > LIMITS[key]]
    return {"through":q,"deltas":deltas,"accepted_limits":LIMITS,"exceeded":exceeded,"strict_state_match":not exceeded}


def support_cut(cell, prefix, shared_steps):
    selected=cell.get("support_measure_through",max(550,prefix+50))
    return min(shared_steps,max(prefix+1,selected))


def audit_archive(root, cell):
    source = Path(cell["source"])
    source_receipt = source/"acceptance.json"
    expected = json.loads(source_receipt.read_text())
    role = {key:val["sha256"] for key,val in expected["files"].items() if key in ("traj.npz","objstate.npz","episode.json")}
    stamped(source,role)
    demand(role["traj.npz"] == cell["source_traj_sha256"], "Source command plan mismatch")
    data = {}
    measured_states, actual_commands = {}, {}
    with np.load(source/"traj.npz", allow_pickle=False) as array:
        original = command_matrix(array)
    stock_state = actual_state(source,cell["steps"])
    for mode in ANCHORED:
        folder = root/mode/"build_tower"/f"selector{cell['selector']}"/f"layout{cell['layout']}"
        marker = folder/"live-audit.json"
        if not marker.is_file():
            continue
        cohort = json.loads(marker.read_text())
        steps = cohort["steps"]
        budget=cohort["budget"]
        limit = 1050 if mode != "archive-replay" and cell["verdict"] == "pass" else len(original)
        demand(cohort["mode"] == mode and cohort["schema"] == "tower-race3-archived-prefix/v1" and
               cohort["stock_sha256"] == DRIVER_SHA and cohort["source_acceptance"]["sha256"] == sha256_file(source_receipt)
               and cohort.get("source_commands_budget",budget) == len(original) and len(original) <= budget <= limit
               and steps <= budget and cohort["identity"]["policy_seed"] == cell["policy_seed"], "Pair differs from locked source identity")
        stamped(folder,cohort["files"])
        with np.load(folder/"traj.npz",allow_pickle=False) as arr:
            commands=command_matrix(arr)
        measured=actual_state(folder,steps)
        shared=min(steps,len(original))
        difference=np.flatnonzero(np.max(np.abs(commands[:shared]-original[:shared]),axis=1)>0)
        e=int(difference[0]+1) if len(difference) else None
        demand(e==cohort["first_changed_command_step"], "First actual command divergence differs")
        queries, chunks, hiddens, clocks = qclock(folder,cohort)
        spans=cohort["segments"]
        for span in spans:
            link=span["active_rpc"]
            lo,hi=span["begin"],span["begin"]+span["executed"]
            if link is not None:
                demand(queries[link]["observed_at"] == lo and queries[link]["executed_count"] == hi-lo and
                       np.array_equal(commands[lo:hi],chunks[link][:hi-lo]), "Actual replanned span differs from policy output")
            else:
                demand(np.array_equal(commands[lo:hi],original[lo:hi]), "Replay continued with a different command")
        demand(all(r.get("action_discarded") and r["executed_count"] == 0 for r in queries
                   if r["query"]["stream"] in ("rebuild","shadow","shadow-stock-noise")), "Discarded request modified issued actions")
        verdict=cohort["real_verdict"]["verdict"]
        prior=steps if e is None else e-1
        first_rpc=next((r for r in queries if r["observed_at"]<=prior<r["observed_at"]+r["executed_count"]),None)
        demand(not e or first_rpc is not None,"First changed command has no matching sampled plan")
        first_changing=None if not e else {"E":e, "observed_at":first_rpc["observed_at"],"request_id":first_rpc["rpc_id"],
             "first_actual_minus_archive":(commands[e-1]-original[e-1]).tolist(),"wall_ms_from_previous_command":(clocks[e-1,1]-clocks[e-2,2])/1e6,
             "wall_ms_rpc_to_send":(clocks[e-1,1]-first_rpc["receive_monotonic_ns"])/1e6,"rpc_ms":first_rpc["client_rpc_ms"],
             "first_new_plan_prefix_commands":first_rpc["executed_count"],"index_within_new_plan":prior-first_rpc["observed_at"],
              "plan_noise_sha256":first_rpc["noise_sha256"],"plan_observation_sha256":first_rpc["encoded_observation_sha256"]}
        shadow=[r for r in queries if r["query"]["stream"] in ("shadow","shadow-stock-noise")]
        raw_deltas = np.linalg.norm(np.diff(commands[:,:12],axis=0),axis=1)
        switch_jump = None if e is None else float(raw_deltas[e-2])
        active = tower_state(*(value[:prior] for value in stock_state[0]))[0][-1]
        protected = np.flatnonzero(active).tolist()
        end = support_cut(cell,prior,min(steps,cell["steps"]))
        paired_structure = {"measured_through":end, "archived":support_scan(stock_state[0],prior,end,protected),
                            "candidate":support_scan(measured[0],prior,end,protected)} if e else None
        measured_states[mode],actual_commands[mode]=measured,commands
        data[mode] = {"steps":steps,"verdict":verdict,"run_budget":cohort["budget"],
                      "environment_ended":cohort["episode_end"],"final_reward":cohort["real_verdict"]["reward"],
                      "comparison_to_source_prefix":compare(measured,stock_state,prior),
                      "command_prefix_equal_through":prior, "shared_observed_structure":paired_structure,
                      "joint_switch_delta_l2":switch_jump,"joint_changes_l2_p95":float(np.percentile(raw_deltas,95)),
                      "rpc_wall_total_ms":sum(q["client_ready_ms"] for q in queries),"code_gate":cohort.get("code_gate"),
                      "switch_reason":cohort.get("switch_reason"),
                      "first_changed":first_changing,"rebuild_queries":representation_parity(source,queries,chunks,hiddens),
                      "shadow_queries":shadow,"drive":len([r for r in queries if r["executed_count"]>0]),
                      "loss_and_restoration":assess_capture(folder,steps,verdict=="fail"),"file":str(marker),"file_sha256":sha256_file(marker)}
        print(mode, steps, verdict, 'E',e, 'eps-prefix', data[mode]['comparison_to_source_prefix'], flush=True)
    demand(data, "No completed archive branches")
    pairs = {}
    baseline = "archive-q50" if "archive-q50" in data else "archive-replay"
    if baseline in data:
        for mode, branch in data.items():
            if mode == baseline:
                continue
            a,b = actual_commands[baseline],actual_commands[mode]
            common = min(len(a),len(b))
            changed = np.flatnonzero(np.any(a[:common]!=b[:common],axis=1))
            prefix = int(changed[0]) if len(changed) else common
            match=compare(measured_states[mode],measured_states[baseline],prefix)
            paired_support=None
            if match and match["strict_state_match"] and prefix<common:
                reference=measured_states[baseline][0]
                candidate=measured_states[mode][0]
                protected=np.flatnonzero(tower_state(*(value[:prefix] for value in reference))[0][-1]).tolist()
                last=support_cut(cell,prefix,common)
                paired_support={"through":last,"protected_blocks":protected,
                        "baseline":support_scan(reference,prefix,last,protected),
                        "candidate":support_scan(candidate,prefix,last,protected)}
            pairs[mode] = {"baseline":baseline,"first_command_difference":prefix+1 if len(changed) else None,
                           "equal_through":prefix,"state_prefix":match,"same_cut_support":paired_support}
    return data,pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--cell",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    demand(a.output.resolve().is_relative_to(HERE), "Audit must stay in probe race-3")
    cell=json.loads(a.plan.read_text())["cells"][a.cell]
    data,pairs=audit_archive(a.root,cell)
    out={"schema":"tower-race3-anchored-audit/v1","basis":"same archived commands until first changed actual command",
         "development_cell":cell,"plan_sha256":sha256_file(a.plan),"branches":data,"live_pairs":pairs}
    with a.output.open("x") as handle:
        json.dump(out,handle,indent=2,allow_nan=False)
        handle.write("\n")


if __name__=="__main__":
    main()

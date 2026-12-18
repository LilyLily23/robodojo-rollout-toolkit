#!/usr/bin/env python3
"""Evaluate frozen positive-only models on strictly reproduced raw simulator observations."""

import argparse
import json
from pathlib import Path

import numpy as np

from arx_kinematics import WristPositions, entropy_profile
from failure_baselines import PREPARED, causal_sum, llmd_full_score, read_results, rnd_networks, rnd_score
from opportunities import HERE, REFERENCES, read_jsonl, require, sha256_file, write_json


def load_readouts(report):
    import torch

    torch.set_num_threads(2)
    card=Path(report["model_meta"]["model_card"])
    require(card.resolve().is_relative_to(HERE) and sha256_file(card)==report["model_meta"]["model_sha256"],
            "Changed frozen numerical readout")
    with np.load(card,allow_pickle=False) as model:
        lmd={key:model[f"llmd_{key}"] for key in ("center","basis","variance")}
        mean,scale=model["rnd_input_mean"],model["rnd_input_scale"]
        target,pred=rnd_networks(len(mean))
        for label, net in (("rnd_random_target",target),("rnd_predictor",pred)):
            net.load_state_dict({key:torch.from_numpy(model[f"{label}_{key.replace('.','_')}"]) for key in net.state_dict()})
    return lmd,(target,pred,mean,scale,[])


def paired_points(key, rows, raw, raw_ledger, compressed, comp_ledger, lmd, rnd, widths, k):
    raw_q=raw["query_step"].tolist()
    comp_q=compressed["query_step"].tolist()
    a_raw=raw_ledger["replies"]
    a_comp=comp_ledger["replies"]
    _,lmd_raw,_=llmd_full_score(lmd,raw["tokens"])
    _,lmd_comp,_=llmd_full_score(lmd,compressed["tokens"])
    rnd_raw=rnd_score(rnd,raw["observation"])
    rnd_comp=rnd_score(rnd,compressed["observation"])
    fk=WristPositions()
    points=[]
    for i,q in enumerate(raw_q):
        tag=f"q{q:04d}"
        result={"q":q,"llmd_raw":float(lmd_raw[i]),"rnd_raw":float(rnd_raw[i]),"raw_rpc_id":a_raw[i]["rpc_id"],
                "raw_k24_rpc_ms":a_raw[i]["client_wall_ms"],"raw_tokens_server_ms":a_raw[i]["computed_tokens_ms"]}
        if tag in raw:
            result["ace_raw"] = float(entropy_profile(fk(raw[tag][:k]),widths).mean())
        if q in comp_q:
            j=comp_q.index(q)
            result.update(llmd_compressed=float(lmd_comp[j]),rnd_compressed=float(rnd_comp[j]),
                          compressed_rpc_id=a_comp[j]["rpc_id"],same_encoded_observation=a_raw[i]["observation_sha256"]==a_comp[j]["observation_sha256"])
            if tag in compressed and tag in raw:
                same_noise=a_raw[i]["action_draw_noise_sha256"][:k]==a_comp[j]["action_draw_noise_sha256"][:k]
                require(same_noise, f"Paired ACE requires the same explicit priors at step {q}")
                result["ace_compressed"] = float(entropy_profile(fk(compressed[tag][:k]),widths).mean())
        points.append(result)
    return points


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--phase",type=Path,required=True)
    p.add_argument("--phase-score",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),"Output must stay in the probe track")
    raw_plan=json.loads((a.raw/PREPARED).read_text())
    phase_plan=json.loads((a.phase/PREPARED).read_text())
    phase=json.loads(a.phase_score.read_text())
    require(phase["prepare_sha256"]==sha256_file(a.phase/PREPARED),"Model was calibrated on a different held cohort")
    lmd, rnd=load_readouts(phase)
    raw_data=read_results(a.raw,raw_plan)
    compressed=read_results(a.phase,phase_plan)
    widths=np.asarray(phase["ace_meta"]["calibration_xyz_cell_width_m"],dtype=float)
    band=phase["ace_meta"]["fusion"]
    lmd_cut=phase["outputs"]["llmd"]["calibration"]["cutoff"]
    refs=read_jsonl(REFERENCES)
    results={}
    for key,(row,raw,ledger,hashes) in raw_data.items():
        comp,other,other_ledger,other_hashes=compressed[key]
        layouts=phase["fit_cal_test_layouts"]
        label=[row["selector"],row["layout"]]
        require(comp["role"]=="test" and row["role"]=="test" and label not in layouts["fit"] and label not in layouts["calibration"],
                "Raw stress test was used in fitting or calibration")
        require(ledger["policy"]["stock"]["backend"]==other_ledger["policy"]["stock"]["backend"],"Match devices for the frozen readout")
        points=paired_points(key,row,raw,ledger,other,other_ledger,lmd,rnd,widths,12)
        common=[row for row in points if "ace_compressed" in row]
        for condition in ("raw","compressed"):
            embedding=causal_sum({key:[(r["q"],r[f"rnd_{condition}"]) for r in common]},2)[key]
            entropy=causal_sum({key:[(r["q"],r[f"ace_{condition}"]) for r in common]},2)[key]
            for record,(q,rnd_),(q2,ace_) in zip(common,embedding,entropy,strict=True):
                require(q==q2==record["q"],"Joint score clocks differ")
                record[f"fiper_{condition}"]=min(rnd_/band["rnd_oe_max_cutoff"],ace_/band["ace_max_cutoff"])
                record[f"llmd_{condition}_fire"]=record[f"llmd_{condition}"]>lmd_cut
        print(key,"raw queries",len(points),"sharing actual independent noises",len(common),flush=True)
        results[key]={"points":points,"common_k12_observation_count":len(common),"reviewed_window":refs[key]["threat_window"],
                      "raw_receipt":hashes,"compressed_receipt":other_hashes}
    write_json(a.output,{"schema":"tower-race3-fixed-prior-raw-transport/v1","phase_score_sha256":sha256_file(a.phase_score),
        "common_clock_note":"common K12 frames and noise arrays evaluated against one fit/calibration set; raw receipt measures K24 complete RPC",
        "llmd_cutoff":lmd_cut,"fiper_joint_cutoff":1.0,"cases":results})


if __name__=="__main__":
    main()
